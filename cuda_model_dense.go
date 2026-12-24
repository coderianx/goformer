package goformer

import (
	"errors"
	"fmt"
	"math"
	"unsafe"
)

type cudaDenseLayer struct {
	inputNorm    cudaVector
	postAttnNorm cudaVector
	attnOutNorm  cudaVector
	ffnOutNorm   cudaVector

	qW, kW, vW, oW cudaMatrix
	qB, kB, vB     cudaVector
	qNorm, kNorm   cudaVector

	gateW, upW, downW cudaMatrix

	isMoE          bool
	routerW        cudaMatrix
	routerBiasHost []float32
	experts        []cudaMoeExpert

	attnGateW cudaMatrix

	noRope    bool
	isSliding bool
	window    int
}

type cudaMoeExpert struct {
	gateW, upW, downW cudaMatrix
}

type cudaDenseModel struct {
	ctx  *cudaContext
	pool *cudaPool

	embed  cudaMatrix
	lmHead cudaMatrix
	norm   cudaVector
	layers []cudaDenseLayer

	cfg                          *modelConfig
	hidden, inter, vocab, maxPos int
	headDim, numHeads, numKV     int
	qDim, kvDim, ropeDim         int
	scratchInter                 int

	ropeInv           []float64
	ropeAttnScale     float32
	ropeInvLong       []float64
	ropeAttnScaleLong float32
	ropeSwitchAtPos   int
	normEps           float32
	attnScale         float32
	qkNorm            bool
	act               string
	finalSoftcap      float32
	embedScale        float32

	olmo2              bool
	residualMultiplier float32
	logitsScaling      float32

	moe          bool
	moeRouting   string
	numExperts   int
	topK         int
	moeInter     int
	normTopKProb bool

	loops             int
	physLayers        int
	skipLoopFinalNorm bool
	qkNormFullWidth   bool
	centeredNorms     bool
	postNormEps       float32
	attnOutNorm       bool
	ffnOutNorm        bool
	embedNorm         bool
	logitsMultiplier  float32
}

func estimateDenseWeightBytes(m *denseModel) int64 {
	bytes := int64(m.vocab)*int64(m.hidden)*2 + int64(len(m.norm))*4
	if m.lmHead != nil {
		bytes += int64(m.vocab) * int64(m.hidden) * 2
	}
	mat := func(t *tensor) int64 {
		if t.dtype.quantized() {
			return int64(t.dtype.rowBytes(t.shape[1])) * int64(t.shape[0])
		}
		return int64(t.shape[0]) * int64(t.shape[1]) * 2
	}
	vec := func(n int) int64 { return int64(n) * 4 }
	phys := m.physLayers
	if phys <= 0 || phys > len(m.layers) {
		phys = len(m.layers)
	}
	for i := 0; i < phys; i++ {
		l := &m.layers[i]
		bytes += vec(m.hidden) * 2
		bytes += mat(l.qW) + mat(l.kW) + mat(l.vW) + mat(l.oW)
		if l.isMoE {
			bytes += mat(l.routerW)
			for j := range l.experts {
				bytes += mat(l.experts[j].gateW) + mat(l.experts[j].upW) + mat(l.experts[j].downW)
			}
		} else {
			bytes += mat(l.gateW) + mat(l.upW) + mat(l.downW)
		}
		if l.attnGateW != nil {
			bytes += mat(l.attnGateW)
		}
		bytes += vec(len(l.qB)) + vec(len(l.kB)) + vec(len(l.vB))
		bytes += vec(len(l.qNorm)) + vec(len(l.kNorm))
		bytes += vec(len(l.attnOutNorm)) + vec(len(l.ffnOutNorm))
	}
	return bytes
}

func newCUDADenseModel(m *denseModel, ctx *cudaContext) (*cudaDenseModel, error) {
	cm := &cudaDenseModel{
		ctx:                ctx,
		cfg:                m.cfg,
		hidden:             m.hidden,
		inter:              m.inter,
		vocab:              m.vocab,
		maxPos:             m.maxPos,
		headDim:            m.headDim,
		numHeads:           m.numHeads,
		numKV:              m.numKV,
		qDim:               m.qDim,
		kvDim:              m.kvDim,
		ropeDim:            m.ropeDim,
		scratchInter:       m.scratchInter,
		ropeInv:            m.ropeInv,
		ropeAttnScale:      m.ropeAttnScale,
		ropeInvLong:        m.ropeInvLong,
		ropeAttnScaleLong:  m.ropeAttnScaleLong,
		ropeSwitchAtPos:    m.ropeSwitchAtPos,
		normEps:            m.normEps,
		attnScale:          m.attnScale,
		qkNorm:             m.qkNorm,
		act:                m.act,
		finalSoftcap:       m.finalSoftcap,
		embedScale:         m.embedScale,
		olmo2:              m.olmo2,
		residualMultiplier: m.residualMultiplier,
		logitsScaling:      m.logitsScaling,
		moe:                m.moe,
		moeRouting:         m.moeRouting,
		numExperts:         m.numExperts,
		topK:               m.topK,
		moeInter:           m.moeInter,
		normTopKProb:       m.normTopKProb,
		loops:              m.loops,
		physLayers:         m.physLayers,
		skipLoopFinalNorm:  m.skipLoopFinalNorm,
		qkNormFullWidth:    m.qkNormFullWidth,
		centeredNorms:      m.centeredNorms,
		postNormEps:        m.postNormEps,
		attnOutNorm:        m.attnOutNorm,
		ffnOutNorm:         m.ffnOutNorm,
		embedNorm:          m.embedNorm,
		logitsMultiplier:   m.logitsMultiplier,
	}
	pool := newCUDAPool(ctx)
	cm.pool = pool
	needed := estimateDenseWeightBytes(m)
	err := ctx.withCtx(func() error {
		free, total, err := ctx.memInfo()
		if err != nil {
			return err
		}
		if needed > free {
			return fmt.Errorf("model weights need %.1f MiB of GPU memory but cuda:%d has %.1f MiB free (%.1f MiB total)",
				float64(needed)/(1<<20), ctx.info.ID, float64(free)/(1<<20), float64(total)/(1<<20))
		}
		upM := func(t *tensor, rows, cols int) (cudaMatrix, error) {
			return uploadCUDAMatrix(ctx, pool, t, rows, cols)
		}
		upV := func(v []float32) (cudaVector, error) {
			return uploadCUDAVector(ctx, pool, v)
		}
		if cm.embed, err = upM(m.embed, m.vocab, m.hidden); err != nil {
			return err
		}
		if m.lmHead != nil {
			if cm.lmHead, err = upM(m.lmHead, m.vocab, m.hidden); err != nil {
				return err
			}
		} else {
			cm.lmHead = cm.embed
		}
		if cm.norm, err = upV(m.norm); err != nil {
			return err
		}
		phys := m.physLayers
		if phys <= 0 || phys > len(m.layers) {
			phys = len(m.layers)
		}
		cm.layers = make([]cudaDenseLayer, len(m.layers))
		for i := 0; i < phys; i++ {
			l := &m.layers[i]
			cl := &cm.layers[i]
			if cl.inputNorm, err = upV(l.inputNorm); err != nil {
				return err
			}
			if cl.postAttnNorm, err = upV(l.postAttnNorm); err != nil {
				return err
			}
			if cl.qW, err = upM(l.qW, m.qDim, m.hidden); err != nil {
				return err
			}
			if cl.kW, err = upM(l.kW, m.kvDim, m.hidden); err != nil {
				return err
			}
			if cl.vW, err = upM(l.vW, m.kvDim, m.hidden); err != nil {
				return err
			}
			if cl.oW, err = upM(l.oW, m.hidden, m.qDim); err != nil {
				return err
			}
			if cl.qB, err = upV(l.qB); err != nil {
				return err
			}
			if cl.kB, err = upV(l.kB); err != nil {
				return err
			}
			if cl.vB, err = upV(l.vB); err != nil {
				return err
			}
			if cl.qNorm, err = upV(l.qNorm); err != nil {
				return err
			}
			if cl.kNorm, err = upV(l.kNorm); err != nil {
				return err
			}
			if cl.attnOutNorm, err = upV(l.attnOutNorm); err != nil {
				return err
			}
			if cl.ffnOutNorm, err = upV(l.ffnOutNorm); err != nil {
				return err
			}
			if l.isMoE {
				cl.isMoE = true
				cl.routerBiasHost = append([]float32(nil), l.routerBias...)
				if cl.routerW, err = upM(l.routerW, m.numExperts, m.hidden); err != nil {
					return err
				}
				cl.experts = make([]cudaMoeExpert, len(l.experts))
				for e := range l.experts {
					ex := &l.experts[e]
					ce := &cl.experts[e]
					if ce.gateW, err = upM(ex.gateW, m.moeInter, m.hidden); err != nil {
						return err
					}
					if ce.upW, err = upM(ex.upW, m.moeInter, m.hidden); err != nil {
						return err
					}
					if ce.downW, err = upM(ex.downW, m.hidden, m.moeInter); err != nil {
						return err
					}
				}
			} else {
				if cl.gateW, err = upM(l.gateW, m.inter, m.hidden); err != nil {
					return err
				}
				if cl.upW, err = upM(l.upW, m.inter, m.hidden); err != nil {
					return err
				}
				if cl.downW, err = upM(l.downW, m.hidden, m.inter); err != nil {
					return err
				}
			}
			if l.attnGateW != nil {
				if cl.attnGateW, err = upM(l.attnGateW, m.qDim, m.hidden); err != nil {
					return err
				}
			}
			cl.noRope = l.noRope
			cl.isSliding = l.isSliding
			cl.window = l.window
		}
		for i := phys; i < len(cm.layers); i++ {
			cm.layers[i] = cm.layers[i%phys]
		}
		return nil
	})
	if err != nil {
		_ = ctx.withCtx(func() error { return pool.close() })
		return nil, err
	}
	return cm, nil
}

func (m *cudaDenseModel) vocabSize() int   { return m.vocab }
func (m *cudaDenseModel) maxPosition() int { return m.maxPos }

func (m *cudaDenseModel) newRunState(cacheLen int) (generationState, error) {
	return newCUDARunState(m.ctx, cudaStateDims{
		hidden: m.hidden, inter: m.scratchInter, qDim: m.qDim, kvDim: m.kvDim,
		vocab: m.vocab, layers: len(m.layers), ropeHalf: m.ropeDim / 2,
		cacheLimit: cacheLen,
		numExperts: m.numExperts, moeInter: m.moeInter, topK: m.topK,
	})
}

func (m *cudaDenseModel) ropeForSeqLen(seqLen int) ([]float64, float32) {
	if m.ropeInvLong != nil && m.ropeSwitchAtPos > 0 && seqLen > m.ropeSwitchAtPos {
		return m.ropeInvLong, m.ropeAttnScaleLong
	}
	return m.ropeInv, m.ropeAttnScale
}

func (m *cudaDenseModel) ropeSwitchAt() int { return m.ropeSwitchAtPos }

func (m *cudaDenseModel) forwardToken(tokenID, pos int, st generationState) error {
	s, ok := st.(*cudaRunState)
	if !ok {
		return errors.New("goformer: invalid CUDA generation state")
	}
	if s.closed {
		return errors.New("goformer: generation state is closed")
	}
	inv, scale := m.ropeForSeqLen(pos + 1)
	return m.ctx.withCtx(func() error {
		return m.forwardChunk([]int{tokenID}, pos, s, inv, scale)
	})
}

func (m *cudaDenseModel) forwardTokens(tokens []int, startPos int, st generationState) error {
	s, ok := st.(*cudaRunState)
	if !ok {
		return errors.New("goformer: invalid CUDA generation state")
	}
	if s.closed {
		return errors.New("goformer: generation state is closed")
	}
	if len(tokens) == 0 {
		return nil
	}
	inv, scale := m.ropeForSeqLen(startPos + len(tokens))
	return m.ctx.withCtx(func() error {
		for off := 0; off < len(tokens); off += cudaPrefillChunk {
			end := off + cudaPrefillChunk
			if end > len(tokens) {
				end = len(tokens)
			}
			if err := m.forwardChunk(tokens[off:end], startPos+off, s, inv, scale); err != nil {
				return err
			}
		}
		return nil
	})
}

// forwardChunk runs one forward pass for len(tokens) (1..cudaPrefillChunk)
// tokens. Must be called inside withCtx.
func (m *cudaDenseModel) forwardChunk(tokens []int, startPos int, s *cudaRunState, inv []float64, ropeScale float32) error {
	C := len(tokens)
	if C < 1 || C > cudaPrefillChunk {
		return fmt.Errorf("cuda: invalid prefill chunk size %d", C)
	}
	if err := s.ensureKV(startPos + C - 1); err != nil {
		return err
	}
	if m.embed.dtype.quantized() {
		if err := s.embedQuant(m.embed, tokens, s.x, m.hidden, C, m.embedScale); err != nil {
			return err
		}
	} else if C == 1 {
		if err := s.embed1d(m.embed, tokens[0], s.x, m.hidden, m.embedScale); err != nil {
			return err
		}
	} else {
		if err := s.uploadTokenIDs(tokens); err != nil {
			return err
		}
		if err := s.embedDM(m.embed, s.x, m.hidden, C, m.embedScale); err != nil {
			return err
		}
	}
	if m.embedNorm {
		if err := s.rmsnorm(s.x, cudaVector{}, s.x, m.hidden, C, m.normEps, false); err != nil {
			return err
		}
	}
	if err := s.prepareRope(inv, ropeScale, startPos, C, s.cosDev, s.sinDev, s.cosCPU, s.sinCPU); err != nil {
		return err
	}

	hC := m.hidden * C
	interC := m.inter * C
	for li := range m.layers {
		l := &m.layers[li]
		if m.loops > 1 && !m.skipLoopFinalNorm && li > 0 && li%m.physLayers == 0 {
			if err := s.rmsnorm(s.x, m.norm, s.x, m.hidden, C, m.normEps, false); err != nil {
				return err
			}
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		if m.olmo2 {
			// OLMo 2: full-width Q/K RMSNorm, post-attention/FFN norms.
			if err := s.linear(l.qW, s.x, cudaVector{}, s.q, C); err != nil {
				return err
			}
			if err := s.rmsnorm(s.q, l.qNorm, s.q, m.qDim, C, m.normEps, false); err != nil {
				return err
			}
			if !l.noRope {
				if err := s.rope(s.q, s.cosDev, s.sinDev, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
					return err
				}
			}
			if err := s.linear(l.kW, s.x, cudaVector{}, s.kTmp, C); err != nil {
				return err
			}
			if err := s.rmsnorm(s.kTmp, l.kNorm, s.kTmp, m.kvDim, C, m.normEps, false); err != nil {
				return err
			}
			if !l.noRope {
				if err := s.rope(s.kTmp, s.cosDev, s.sinDev, m.numKV, m.headDim, m.ropeDim, C); err != nil {
					return err
				}
			}
			if err := s.linear(l.vW, s.x, cudaVector{}, s.vTmp, C); err != nil {
				return err
			}
			if err := s.appendKV(s.kCache[li], s.kTmp, startPos, C, m.kvDim); err != nil {
				return err
			}
			if err := s.appendKV(s.vCache[li], s.vTmp, startPos, C, m.kvDim); err != nil {
				return err
			}
			if err := s.attention(s.q, s.kCache[li], s.vCache[li], s.attn, m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, 0); err != nil {
				return err
			}
			if err := s.linear(l.oW, s.attn, cudaVector{}, s.xn, C); err != nil {
				return err
			}
			if err := s.rmsnorm(s.xn, l.attnOutNorm, s.xn, m.hidden, C, m.normEps, false); err != nil {
				return err
			}
			if err := s.addInplace(s.x, s.xn, hC); err != nil {
				return err
			}
			if err := s.linear(l.gateW, s.x, cudaVector{}, s.gate, C); err != nil {
				return err
			}
			if err := s.linear(l.upW, s.x, cudaVector{}, s.up, C); err != nil {
				return err
			}
			switch m.act {
			case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
				if err := s.gelu(s.gate, interC); err != nil {
					return err
				}
			default:
				if err := s.silu(s.gate, interC); err != nil {
					return err
				}
			}
			if err := s.mul(s.gate, s.up, interC); err != nil {
				return err
			}
			if err := s.linear(l.downW, s.gate, cudaVector{}, s.xn, C); err != nil {
				return err
			}
			if err := s.rmsnorm(s.xn, l.ffnOutNorm, s.xn, m.hidden, C, m.normEps, false); err != nil {
				return err
			}
			if err := s.addInplace(s.x, s.xn, hC); err != nil {
				return err
			}
			continue
		}
		if err := s.rmsnorm(s.x, l.inputNorm, s.xn, m.hidden, C, m.normEps, m.centeredNorms); err != nil {
			return err
		}
		if err := s.linear(l.qW, s.xn, l.qB, s.q, C); err != nil {
			return err
		}
		if m.qkNorm {
			if m.qkNormFullWidth {
				if err := s.rmsnorm(s.q, l.qNorm, s.q, m.qDim, C, m.normEps, false); err != nil {
					return err
				}
			} else if err := s.rmsnormHeads(s.q, l.qNorm, m.numHeads, m.headDim, C, m.normEps, false); err != nil {
				return err
			}
		}
		if !l.noRope {
			if err := s.rope(s.q, s.cosDev, s.sinDev, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
				return err
			}
		}

		if err := s.linear(l.kW, s.xn, l.kB, s.kTmp, C); err != nil {
			return err
		}
		if m.qkNorm {
			if m.qkNormFullWidth {
				if err := s.rmsnorm(s.kTmp, l.kNorm, s.kTmp, m.kvDim, C, m.normEps, false); err != nil {
					return err
				}
			} else if err := s.rmsnormHeads(s.kTmp, l.kNorm, m.numKV, m.headDim, C, m.normEps, false); err != nil {
				return err
			}
		}
		if !l.noRope {
			if err := s.rope(s.kTmp, s.cosDev, s.sinDev, m.numKV, m.headDim, m.ropeDim, C); err != nil {
				return err
			}
		}
		if err := s.appendKV(s.kCache[li], s.kTmp, startPos, C, m.kvDim); err != nil {
			return err
		}
		if err := s.linear(l.vW, s.xn, l.vB, s.vTmp, C); err != nil {
			return err
		}
		if err := s.appendKV(s.vCache[li], s.vTmp, startPos, C, m.kvDim); err != nil {
			return err
		}

		if err := s.attention(s.q, s.kCache[li], s.vCache[li], s.attn, m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, 0); err != nil {
			return err
		}
		if l.attnGateW.ptr != 0 {
			if err := s.linear(l.attnGateW, s.xn, cudaVector{}, s.q, C); err != nil {
				return err
			}
			if err := s.sigmoid(s.q, m.qDim*C); err != nil {
				return err
			}
			if err := s.mul(s.attn, s.q, m.qDim*C); err != nil {
				return err
			}
		}
		if err := s.linear(l.oW, s.attn, cudaVector{}, s.xn, C); err != nil {
			return err
		}
		if m.attnOutNorm {
			if err := s.rmsnorm(s.xn, l.attnOutNorm, s.xn, m.hidden, C, m.postNormEps, m.centeredNorms); err != nil {
				return err
			}
		}
		if err := s.addScaledInplace(s.x, s.xn, m.residualMultiplier, hC); err != nil {
			return err
		}

		if err := s.rmsnorm(s.x, l.postAttnNorm, s.xn, m.hidden, C, m.normEps, m.centeredNorms); err != nil {
			return err
		}
		if l.isMoE {
			if err := m.moeForward(s, l, s.xn, C, &s.moe); err != nil {
				return err
			}
			if err := s.addScaledInplace(s.x, s.moe.moeOut, m.residualMultiplier, hC); err != nil {
				return err
			}
			continue
		}
		if err := s.linear(l.gateW, s.xn, cudaVector{}, s.gate, C); err != nil {
			return err
		}
		if err := s.linear(l.upW, s.xn, cudaVector{}, s.up, C); err != nil {
			return err
		}
		switch m.act {
		case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
			if err := s.gelu(s.gate, interC); err != nil {
				return err
			}
		default:
			if err := s.silu(s.gate, interC); err != nil {
				return err
			}
		}
		if err := s.mul(s.gate, s.up, interC); err != nil {
			return err
		}
		if err := s.linear(l.downW, s.gate, cudaVector{}, s.xn, C); err != nil {
			return err
		}
		if m.ffnOutNorm {
			if err := s.rmsnorm(s.xn, l.ffnOutNorm, s.xn, m.hidden, C, m.postNormEps, m.centeredNorms); err != nil {
				return err
			}
		}
		if err := s.addScaledInplace(s.x, s.xn, m.residualMultiplier, hC); err != nil {
			return err
		}
	}
	if err := s.rmsnorm(s.x, m.norm, s.x, m.hidden, C, m.normEps, false); err != nil {
		return err
	}
	if C == 1 {
		s.hiddenPtr = s.x
	} else {
		if err := s.extractLast(s.x, s.lastHidden, m.hidden, C); err != nil {
			return err
		}
		s.hiddenPtr = s.lastHidden
	}
	return nil
}

func (m *cudaDenseModel) logits(st generationState, out []float32) error {
	s, ok := st.(*cudaRunState)
	if !ok {
		return errors.New("goformer: invalid CUDA generation state")
	}
	if len(out) < m.vocab {
		return fmt.Errorf("goformer: logits output has %d elements, need %d", len(out), m.vocab)
	}
	return m.ctx.withCtx(func() error {
		if s.closed || s.hiddenPtr == 0 {
			return errors.New("goformer: logits requested before processing any tokens")
		}
		if err := s.linear(m.lmHead, s.hiddenPtr, cudaVector{}, s.logitsDev, 1); err != nil {
			return err
		}
		if r := m.ctx.lib.cuStreamSynchronize(s.stream); r != 0 {
			return m.ctx.lib.err("cuStreamSynchronize", r)
		}
		if err := m.ctx.copyDtoH(unsafe.Pointer(&out[0]), s.logitsDev, m.vocab*4); err != nil {
			return err
		}
		if m.logitsScaling != 0 && m.logitsScaling != 1 {
			scaleInPlace(out[:m.vocab], 1/m.logitsScaling)
		}
		if m.logitsMultiplier != 0 && m.logitsMultiplier != 1 {
			scaleInPlace(out[:m.vocab], m.logitsMultiplier)
		}
		if m.finalSoftcap > 0 {
			cap := m.finalSoftcap
			for i := 0; i < m.vocab; i++ {
				out[i] = cap * float32(math.Tanh(float64(out[i]/cap)))
			}
		}
		return nil
	})
}

func (m *cudaDenseModel) close() error {
	if m == nil {
		return nil
	}
	var firstErr error
	if m.pool != nil {
		_ = m.ctx.withCtx(func() error {
			firstErr = m.pool.close()
			return nil
		})
		m.pool = nil
	}
	if m.ctx != nil {
		if err := m.ctx.close(); err != nil && firstErr == nil {
			firstErr = err
		}
		m.ctx = nil
	}
	return firstErr
}

func (m *cudaDenseModel) densePagedInv(item, pos int, longRope []bool) ([]float64, float32) {
	if m.ropeInvLong == nil || m.ropeSwitchAtPos <= 0 {
		return m.ropeInv, m.ropeAttnScale
	}
	long := pos+1 > m.ropeSwitchAtPos
	if item < len(longRope) {
		long = longRope[item]
	}
	if long {
		return m.ropeInvLong, m.ropeAttnScaleLong
	}
	return m.ropeInv, m.ropeAttnScale
}

func (m *cudaDenseModel) newPagedCache(pageSize, numBlocks, maxBatch int) (pagedKVCache, error) {
	return newCUDAPagedCache(m.ctx, pageSize, numBlocks, maxBatch, m.maxPos, m.hidden, m.scratchInter, m.qDim, m.kvDim, len(m.layers), m.vocab, m.ropeDim/2, false, m.numExperts, m.moeInter, m.topK)
}

func (m *cudaDenseModel) pagedPrefillChunk() int { return cudaPrefillChunk }

func (m *cudaDenseModel) forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32, logitItems []int, logitDst [][]float32, longRope []bool) error {
	p, ok := cache.(*cudaPagedKV)
	if !ok {
		return fmt.Errorf("goformer: invalid paged KV cache type %T for CUDA dense model", cache)
	}
	if p.closed {
		return errors.New("goformer: paged KV cache is closed")
	}
	C := len(tokens)
	if C == 0 {
		return nil
	}
	if C > p.maxBatch || len(positions) != C || len(pageTables) != C {
		return fmt.Errorf("goformer: invalid paged batch (tokens=%d positions=%d tables=%d maxBatch=%d)", C, len(positions), len(pageTables), p.maxBatch)
	}
	if len(logitItems) != len(logitDst) {
		return fmt.Errorf("goformer: logitItems (%d) and logit destinations (%d) length mismatch", len(logitItems), len(logitDst))
	}
	for i := 0; i < C; i++ {
		if tokens[i] < 0 || tokens[i] >= m.vocab {
			return fmt.Errorf("goformer: token id %d out of range", tokens[i])
		}
		if positions[i] < 0 || positions[i] >= m.maxPos {
			return fmt.Errorf("goformer: position %d out of range", positions[i])
		}
	}
	for k, item := range logitItems {
		if item < 0 || item >= C {
			return fmt.Errorf("goformer: logit item %d out of batch range [0,%d)", item, C)
		}
		if len(logitDst[k]) < m.vocab {
			return fmt.Errorf("goformer: logits destination has %d elements, need %d", len(logitDst[k]), m.vocab)
		}
	}
	return p.ctx.withCtx(func() error {
		if err := p.uploadBatch(tokens, positions, pageTables, logitItems); err != nil {
			return err
		}
		if err := p.embed(m.embed, p.x, m.hidden, C, m.embedScale); err != nil {
			return err
		}
		ex := &cudaRunState{ctx: p.ctx, stream: p.stream}
		if m.embedNorm {
			if err := ex.rmsnorm(p.x, cudaVector{}, p.x, m.hidden, C, m.normEps, false); err != nil {
				return err
			}
		}
		if err := p.prepareRopeDense(m, C, longRope); err != nil {
			return err
		}
		hC := m.hidden * C
		interC := m.inter * C
		for li := range m.layers {
			l := &m.layers[li]
			if m.loops > 1 && !m.skipLoopFinalNorm && li > 0 && li%m.physLayers == 0 {
				if err := ex.rmsnorm(p.x, m.norm, p.x, m.hidden, C, m.normEps, false); err != nil {
					return err
				}
			}
			window := 0
			if l.isSliding {
				window = l.window
			}
			if m.olmo2 {
				if err := ex.linear(l.qW, p.x, cudaVector{}, p.q, C); err != nil {
					return err
				}
				if err := ex.rmsnorm(p.q, l.qNorm, p.q, m.qDim, C, m.normEps, false); err != nil {
					return err
				}
				if !l.noRope {
					if err := ex.rope(p.q, p.cosDev, p.sinDev, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
						return err
					}
				}
				if err := ex.linear(l.kW, p.x, cudaVector{}, p.kTmp, C); err != nil {
					return err
				}
				if err := ex.rmsnorm(p.kTmp, l.kNorm, p.kTmp, m.kvDim, C, m.normEps, false); err != nil {
					return err
				}
				if !l.noRope {
					if err := ex.rope(p.kTmp, p.cosDev, p.sinDev, m.numKV, m.headDim, m.ropeDim, C); err != nil {
						return err
					}
				}
				if err := ex.linear(l.vW, p.x, cudaVector{}, p.vTmp, C); err != nil {
					return err
				}
				if err := p.appendKV(li, false, C); err != nil {
					return err
				}
				if err := p.appendKV(li, true, C); err != nil {
					return err
				}
				if err := p.pagedAttention(li, p.q, p.attn, m.numHeads, m.numKV, m.headDim, C, window, m.attnScale, 0); err != nil {
					return err
				}
				if err := ex.linear(l.oW, p.attn, cudaVector{}, p.xn, C); err != nil {
					return err
				}
				if err := ex.rmsnorm(p.xn, l.attnOutNorm, p.xn, m.hidden, C, m.normEps, false); err != nil {
					return err
				}
				if err := ex.addInplace(p.x, p.xn, hC); err != nil {
					return err
				}
				if err := ex.linear(l.gateW, p.x, cudaVector{}, p.gate, C); err != nil {
					return err
				}
				if err := ex.linear(l.upW, p.x, cudaVector{}, p.up, C); err != nil {
					return err
				}
				switch m.act {
				case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
					if err := ex.gelu(p.gate, interC); err != nil {
						return err
					}
				default:
					if err := ex.silu(p.gate, interC); err != nil {
						return err
					}
				}
				if err := ex.mul(p.gate, p.up, interC); err != nil {
					return err
				}
				if err := ex.linear(l.downW, p.gate, cudaVector{}, p.xn, C); err != nil {
					return err
				}
				if err := ex.rmsnorm(p.xn, l.ffnOutNorm, p.xn, m.hidden, C, m.normEps, false); err != nil {
					return err
				}
				if err := ex.addInplace(p.x, p.xn, hC); err != nil {
					return err
				}
				continue
			}
			if err := ex.rmsnorm(p.x, l.inputNorm, p.xn, m.hidden, C, m.normEps, m.centeredNorms); err != nil {
				return err
			}
			if err := ex.linear(l.qW, p.xn, l.qB, p.q, C); err != nil {
				return err
			}
			if m.qkNorm {
				if m.qkNormFullWidth {
					if err := ex.rmsnorm(p.q, l.qNorm, p.q, m.qDim, C, m.normEps, false); err != nil {
						return err
					}
				} else if err := ex.rmsnormHeads(p.q, l.qNorm, m.numHeads, m.headDim, C, m.normEps, false); err != nil {
					return err
				}
			}
			if !l.noRope {
				if err := ex.rope(p.q, p.cosDev, p.sinDev, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
					return err
				}
			}
			if err := ex.linear(l.kW, p.xn, l.kB, p.kTmp, C); err != nil {
				return err
			}
			if m.qkNorm {
				if m.qkNormFullWidth {
					if err := ex.rmsnorm(p.kTmp, l.kNorm, p.kTmp, m.kvDim, C, m.normEps, false); err != nil {
						return err
					}
				} else if err := ex.rmsnormHeads(p.kTmp, l.kNorm, m.numKV, m.headDim, C, m.normEps, false); err != nil {
					return err
				}
			}
			if !l.noRope {
				if err := ex.rope(p.kTmp, p.cosDev, p.sinDev, m.numKV, m.headDim, m.ropeDim, C); err != nil {
					return err
				}
			}
			if err := ex.linear(l.vW, p.xn, l.vB, p.vTmp, C); err != nil {
				return err
			}
			if err := p.appendKV(li, false, C); err != nil {
				return err
			}
			if err := p.appendKV(li, true, C); err != nil {
				return err
			}
			if err := p.pagedAttention(li, p.q, p.attn, m.numHeads, m.numKV, m.headDim, C, window, m.attnScale, 0); err != nil {
				return err
			}
			if l.attnGateW.ptr != 0 {
				if err := ex.linear(l.attnGateW, p.xn, cudaVector{}, p.q, C); err != nil {
					return err
				}
				if err := ex.sigmoid(p.q, m.qDim*C); err != nil {
					return err
				}
				if err := ex.mul(p.attn, p.q, m.qDim*C); err != nil {
					return err
				}
			}
			if err := ex.linear(l.oW, p.attn, cudaVector{}, p.xn, C); err != nil {
				return err
			}
			if m.attnOutNorm {
				if err := ex.rmsnorm(p.xn, l.attnOutNorm, p.xn, m.hidden, C, m.postNormEps, m.centeredNorms); err != nil {
					return err
				}
			}
			if err := ex.addScaledInplace(p.x, p.xn, m.residualMultiplier, hC); err != nil {
				return err
			}
			if err := ex.rmsnorm(p.x, l.postAttnNorm, p.xn, m.hidden, C, m.normEps, m.centeredNorms); err != nil {
				return err
			}
			if l.isMoE {
				if err := m.moeForward(ex, l, p.xn, C, &p.moe); err != nil {
					return err
				}
				if err := ex.addScaledInplace(p.x, p.moe.moeOut, m.residualMultiplier, hC); err != nil {
					return err
				}
				continue
			}
			if err := ex.linear(l.gateW, p.xn, cudaVector{}, p.gate, C); err != nil {
				return err
			}
			if err := ex.linear(l.upW, p.xn, cudaVector{}, p.up, C); err != nil {
				return err
			}
			switch m.act {
			case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
				if err := ex.gelu(p.gate, interC); err != nil {
					return err
				}
			default:
				if err := ex.silu(p.gate, interC); err != nil {
					return err
				}
			}
			if err := ex.mul(p.gate, p.up, interC); err != nil {
				return err
			}
			if err := ex.linear(l.downW, p.gate, cudaVector{}, p.xn, C); err != nil {
				return err
			}
			if m.ffnOutNorm {
				if err := ex.rmsnorm(p.xn, l.ffnOutNorm, p.xn, m.hidden, C, m.postNormEps, m.centeredNorms); err != nil {
					return err
				}
			}
			if err := ex.addScaledInplace(p.x, p.xn, m.residualMultiplier, hC); err != nil {
				return err
			}
		}
		if err := ex.rmsnorm(p.x, m.norm, p.x, m.hidden, C, m.normEps, false); err != nil {
			return err
		}
		if len(logitDst) == 0 {
			return nil
		}
		K := len(logitDst)
		if err := p.ctx.launch(p.stream, "k_gather_cols",
			cudaGrid1D(m.hidden*K, 256), 1, 1, 256, 1, 1,
			p.x, p.selDev, p.gatherBuf, m.hidden, C, K); err != nil {
			return err
		}
		if err := ex.linear(m.lmHead, p.gatherBuf, cudaVector{}, p.logitsDev, K); err != nil {
			return err
		}
		if r := p.ctx.lib.cuStreamSynchronize(p.stream); r != 0 {
			return p.ctx.lib.err("cuStreamSynchronize", r)
		}
		if err := p.ctx.copyDtoH(unsafe.Pointer(&p.logitsHost[0]), p.logitsDev, K*m.vocab*4); err != nil {
			return err
		}
		for k := 0; k < K; k++ {
			dst := logitDst[k][:m.vocab]
			for j := 0; j < m.vocab; j++ {
				dst[j] = p.logitsHost[j*K+k]
			}
			if m.logitsScaling != 0 && m.logitsScaling != 1 {
				scaleInPlace(dst, 1/m.logitsScaling)
			}
			if m.logitsMultiplier != 0 && m.logitsMultiplier != 1 {
				scaleInPlace(dst, m.logitsMultiplier)
			}
			if m.finalSoftcap > 0 {
				cp := m.finalSoftcap
				for j := range dst {
					dst[j] = cp * float32(math.Tanh(float64(dst[j]/cp)))
				}
			}
		}
		return nil
	})
}
