package goformer

import (
	"errors"
	"fmt"
	"math"
	"unsafe"
)

type cudaGemmaLayer struct {
	inputNorm    cudaVector
	postAttnNorm cudaVector
	preFFNorm    cudaVector
	postFFNorm   cudaVector

	qW, kW, vW, oW    cudaMatrix
	qNorm, kNorm      cudaVector
	gateW, upW, downW cudaMatrix

	isSliding    bool
	useLocalRope bool
	window       int
}

type cudaGemmaModel struct {
	ctx  *cudaContext
	pool *cudaPool

	embed  cudaMatrix
	lmHead cudaMatrix
	norm   cudaVector
	layers []cudaGemmaLayer

	cfg                          *modelConfig
	hidden, inter, vocab, maxPos int
	headDim, numHeads, numKV     int
	qDim, kvDim, ropeDim         int

	globalInv       []float64
	globalRopeScale float32
	localInv        []float64
	localRopeScale  float32

	normEps      float32
	attnScale    float32
	attnSoftcap  float32
	finalSoftcap float32
	embedScale   float32
	isGemma3     bool
	normAddOne   bool
	act          string
}

func estimateGemmaWeightBytes(m *gemmaModel) int64 {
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
	for i := range m.layers {
		l := &m.layers[i]
		bytes += vec(m.hidden) * 4
		bytes += mat(l.qW) + mat(l.kW) + mat(l.vW) + mat(l.oW)
		bytes += mat(l.gateW) + mat(l.upW) + mat(l.downW)
		bytes += vec(len(l.qNorm)) + vec(len(l.kNorm))
	}
	return bytes
}

func newCUDAGemmaModel(m *gemmaModel, ctx *cudaContext) (*cudaGemmaModel, error) {
	cm := &cudaGemmaModel{
		ctx:             ctx,
		cfg:             m.cfg,
		hidden:          m.hidden,
		inter:           m.inter,
		vocab:           m.vocab,
		maxPos:          m.maxPos,
		headDim:         m.headDim,
		numHeads:        m.numHeads,
		numKV:           m.numKV,
		qDim:            m.qDim,
		kvDim:           m.kvDim,
		ropeDim:         m.ropeDim,
		globalInv:       m.globalInv,
		globalRopeScale: m.globalRopeScale,
		localInv:        m.localInv,
		localRopeScale:  m.localRopeScale,
		normEps:         m.normEps,
		attnScale:       m.attnScale,
		attnSoftcap:     m.attnSoftcap,
		finalSoftcap:    m.finalSoftcap,
		embedScale:      m.embedScale,
		isGemma3:        m.isGemma3,
		normAddOne:      m.normAddOne,
		act:             m.act,
	}
	pool := newCUDAPool(ctx)
	cm.pool = pool
	needed := estimateGemmaWeightBytes(m)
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
		cm.layers = make([]cudaGemmaLayer, len(m.layers))
		for i := range m.layers {
			l := &m.layers[i]
			cl := &cm.layers[i]
			if cl.inputNorm, err = upV(l.inputNorm); err != nil {
				return err
			}
			if cl.postAttnNorm, err = upV(l.postAttnNorm); err != nil {
				return err
			}
			if cl.preFFNorm, err = upV(l.preFFNorm); err != nil {
				return err
			}
			if cl.postFFNorm, err = upV(l.postFFNorm); err != nil {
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
			if cl.qNorm, err = upV(l.qNorm); err != nil {
				return err
			}
			if cl.kNorm, err = upV(l.kNorm); err != nil {
				return err
			}
			if cl.gateW, err = upM(l.gateW, m.inter, m.hidden); err != nil {
				return err
			}
			if cl.upW, err = upM(l.upW, m.inter, m.hidden); err != nil {
				return err
			}
			if cl.downW, err = upM(l.downW, m.hidden, m.inter); err != nil {
				return err
			}
			cl.isSliding = l.isSliding
			cl.useLocalRope = l.useLocalRope
			cl.window = l.window
		}
		return nil
	})
	if err != nil {
		_ = ctx.withCtx(func() error { return pool.close() })
		return nil, err
	}
	return cm, nil
}

func (m *cudaGemmaModel) vocabSize() int   { return m.vocab }
func (m *cudaGemmaModel) maxPosition() int { return m.maxPos }

func (m *cudaGemmaModel) newRunState(cacheLen int) (generationState, error) {
	return newCUDARunState(m.ctx, cudaStateDims{
		hidden: m.hidden, inter: m.inter, qDim: m.qDim, kvDim: m.kvDim,
		vocab: m.vocab, layers: len(m.layers), ropeHalf: m.ropeDim / 2,
		hasLocalRope: m.isGemma3, cacheLimit: cacheLen,
	})
}

func (m *cudaGemmaModel) forwardToken(tokenID, pos int, st generationState) error {
	s, ok := st.(*cudaRunState)
	if !ok {
		return errors.New("goformer: invalid CUDA generation state")
	}
	if s.closed {
		return errors.New("goformer: generation state is closed")
	}
	return m.ctx.withCtx(func() error {
		return m.forwardChunk([]int{tokenID}, pos, s)
	})
}

func (m *cudaGemmaModel) forwardTokens(tokens []int, startPos int, st generationState) error {
	s, ok := st.(*cudaRunState)
	if !ok {
		return errors.New("goformer: invalid CUDA generation state")
	}
	if s.closed {
		return errors.New("goformer: generation state is closed")
	}
	return m.ctx.withCtx(func() error {
		for off := 0; off < len(tokens); off += cudaPrefillChunk {
			end := off + cudaPrefillChunk
			if end > len(tokens) {
				end = len(tokens)
			}
			if err := m.forwardChunk(tokens[off:end], startPos+off, s); err != nil {
				return err
			}
		}
		return nil
	})
}

// forwardChunk runs one forward pass for len(tokens) (1..cudaPrefillChunk)
// tokens. Must be called inside withCtx.
func (m *cudaGemmaModel) forwardChunk(tokens []int, startPos int, s *cudaRunState) error {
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
	if err := s.prepareRope(m.globalInv, m.globalRopeScale, startPos, C, s.cosDev, s.sinDev, s.cosCPU, s.sinCPU); err != nil {
		return err
	}
	if m.isGemma3 {
		if err := s.prepareRope(m.localInv, m.localRopeScale, startPos, C, s.cosLocalDev, s.sinLocalDev, s.cosLocalCPU, s.sinLocalCPU); err != nil {
			return err
		}
	}

	hC := m.hidden * C
	interC := m.inter * C
	for li := range m.layers {
		l := &m.layers[li]
		cos, sin := s.cosDev, s.sinDev
		if l.useLocalRope {
			cos, sin = s.cosLocalDev, s.sinLocalDev
		}

		// Attention block.
		if err := s.copyBuf(s.residual, s.x, hC); err != nil {
			return err
		}
		if err := s.rmsnorm(s.x, l.inputNorm, s.xn, m.hidden, C, m.normEps, m.normAddOne); err != nil {
			return err
		}
		if err := s.linear(l.qW, s.xn, cudaVector{}, s.q, C); err != nil {
			return err
		}
		if m.isGemma3 {
			if err := s.rmsnormHeads(s.q, l.qNorm, m.numHeads, m.headDim, C, m.normEps, m.normAddOne); err != nil {
				return err
			}
		}
		if err := s.rope(s.q, cos, sin, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
			return err
		}

		if C == 1 {
			kptr := s.kCache[li] + uintptr(startPos*m.kvDim)*4
			if err := s.linear(l.kW, s.xn, cudaVector{}, kptr, 1); err != nil {
				return err
			}
			if m.isGemma3 {
				if err := s.rmsnormHeads(kptr, l.kNorm, m.numKV, m.headDim, 1, m.normEps, m.normAddOne); err != nil {
					return err
				}
			}
			if err := s.rope(kptr, cos, sin, m.numKV, m.headDim, m.ropeDim, 1); err != nil {
				return err
			}
			vptr := s.vCache[li] + uintptr(startPos*m.kvDim)*4
			if err := s.linear(l.vW, s.xn, cudaVector{}, vptr, 1); err != nil {
				return err
			}
		} else {
			if err := s.linear(l.kW, s.xn, cudaVector{}, s.kTmp, C); err != nil {
				return err
			}
			if m.isGemma3 {
				if err := s.rmsnormHeads(s.kTmp, l.kNorm, m.numKV, m.headDim, C, m.normEps, m.normAddOne); err != nil {
					return err
				}
			}
			if err := s.rope(s.kTmp, cos, sin, m.numKV, m.headDim, m.ropeDim, C); err != nil {
				return err
			}
			if err := s.appendKV(s.kCache[li], s.kTmp, startPos, C, m.kvDim); err != nil {
				return err
			}
			if err := s.linear(l.vW, s.xn, cudaVector{}, s.vTmp, C); err != nil {
				return err
			}
			if err := s.appendKV(s.vCache[li], s.vTmp, startPos, C, m.kvDim); err != nil {
				return err
			}
		}

		window := 0
		if l.isSliding {
			window = l.window
		}
		if err := s.attention(s.q, s.kCache[li], s.vCache[li], s.attn, m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, m.attnSoftcap); err != nil {
			return err
		}
		if err := s.linear(l.oW, s.attn, cudaVector{}, s.tmp, C); err != nil {
			return err
		}
		if err := s.rmsnorm(s.tmp, l.postAttnNorm, s.tmp, m.hidden, C, m.normEps, m.normAddOne); err != nil {
			return err
		}
		if err := s.add(s.residual, s.tmp, s.x, hC); err != nil {
			return err
		}

		// MLP block.
		if err := s.copyBuf(s.residual, s.x, hC); err != nil {
			return err
		}
		if err := s.rmsnorm(s.x, l.preFFNorm, s.xn, m.hidden, C, m.normEps, m.normAddOne); err != nil {
			return err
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
		if err := s.linear(l.downW, s.gate, cudaVector{}, s.tmp, C); err != nil {
			return err
		}
		if err := s.rmsnorm(s.tmp, l.postFFNorm, s.tmp, m.hidden, C, m.normEps, m.normAddOne); err != nil {
			return err
		}
		if err := s.add(s.residual, s.tmp, s.x, hC); err != nil {
			return err
		}
	}
	if err := s.rmsnorm(s.x, m.norm, s.x, m.hidden, C, m.normEps, m.normAddOne); err != nil {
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

func (m *cudaGemmaModel) logits(st generationState, out []float32) error {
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
		if m.finalSoftcap > 0 {
			cap := m.finalSoftcap
			for i := 0; i < m.vocab; i++ {
				out[i] = cap * float32(math.Tanh(float64(out[i]/cap)))
			}
		}
		return nil
	})
}

func (m *cudaGemmaModel) close() error {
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

func (m *cudaGemmaModel) newPagedCache(pageSize, numBlocks, maxBatch int) (pagedKVCache, error) {
	return newCUDAPagedCache(m.ctx, pageSize, numBlocks, maxBatch, m.maxPos, m.hidden, m.inter, m.qDim, m.kvDim, len(m.layers), m.vocab, m.ropeDim/2, m.isGemma3, 0, 0, 0)
}

func (m *cudaGemmaModel) pagedPrefillChunk() int { return cudaPrefillChunk }

func (m *cudaGemmaModel) forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32, logitItems []int, logitDst [][]float32, longRope []bool) error {
	p, ok := cache.(*cudaPagedKV)
	if !ok {
		return fmt.Errorf("goformer: invalid paged KV cache type %T for CUDA Gemma model", cache)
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
		if err := p.prepareRopeGemma(m, C); err != nil {
			return err
		}
		ex := &cudaRunState{ctx: p.ctx, stream: p.stream}
		hC := m.hidden * C
		interC := m.inter * C
		for li := range m.layers {
			l := &m.layers[li]
			cos, sin := p.cosDev, p.sinDev
			if l.useLocalRope {
				cos, sin = p.cosLocalDev, p.sinLocalDev
			}
			if err := ex.copyBuf(p.residual, p.x, hC); err != nil {
				return err
			}
			if err := ex.rmsnorm(p.x, l.inputNorm, p.xn, m.hidden, C, m.normEps, m.normAddOne); err != nil {
				return err
			}
			if err := ex.linear(l.qW, p.xn, cudaVector{}, p.q, C); err != nil {
				return err
			}
			if m.isGemma3 {
				if err := ex.rmsnormHeads(p.q, l.qNorm, m.numHeads, m.headDim, C, m.normEps, m.normAddOne); err != nil {
					return err
				}
			}
			if err := ex.rope(p.q, cos, sin, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
				return err
			}
			if err := ex.linear(l.kW, p.xn, cudaVector{}, p.kTmp, C); err != nil {
				return err
			}
			if m.isGemma3 {
				if err := ex.rmsnormHeads(p.kTmp, l.kNorm, m.numKV, m.headDim, C, m.normEps, m.normAddOne); err != nil {
					return err
				}
			}
			if err := ex.rope(p.kTmp, cos, sin, m.numKV, m.headDim, m.ropeDim, C); err != nil {
				return err
			}
			if err := ex.linear(l.vW, p.xn, cudaVector{}, p.vTmp, C); err != nil {
				return err
			}
			if err := p.appendKV(li, false, C); err != nil {
				return err
			}
			if err := p.appendKV(li, true, C); err != nil {
				return err
			}
			window := 0
			if l.isSliding {
				window = l.window
			}
			if err := p.pagedAttention(li, p.q, p.attn, m.numHeads, m.numKV, m.headDim, C, window, m.attnScale, m.attnSoftcap); err != nil {
				return err
			}
			if err := ex.linear(l.oW, p.attn, cudaVector{}, p.tmp, C); err != nil {
				return err
			}
			if err := ex.rmsnorm(p.tmp, l.postAttnNorm, p.tmp, m.hidden, C, m.normEps, m.normAddOne); err != nil {
				return err
			}
			if err := ex.add(p.residual, p.tmp, p.x, hC); err != nil {
				return err
			}
			if err := ex.copyBuf(p.residual, p.x, hC); err != nil {
				return err
			}
			if err := ex.rmsnorm(p.x, l.preFFNorm, p.xn, m.hidden, C, m.normEps, m.normAddOne); err != nil {
				return err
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
			if err := ex.linear(l.downW, p.gate, cudaVector{}, p.tmp, C); err != nil {
				return err
			}
			if err := ex.rmsnorm(p.tmp, l.postFFNorm, p.tmp, m.hidden, C, m.normEps, m.normAddOne); err != nil {
				return err
			}
			if err := ex.add(p.residual, p.tmp, p.x, hC); err != nil {
				return err
			}
		}
		if err := ex.rmsnorm(p.x, m.norm, p.x, m.hidden, C, m.normEps, m.normAddOne); err != nil {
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
