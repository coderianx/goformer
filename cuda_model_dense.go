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

	qW, kW, vW, oW cudaMatrix
	qB, kB, vB     cudaVector
	qNorm, kNorm   cudaVector

	gateW, upW, downW cudaMatrix

	isSliding bool
	window    int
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
	for i := range m.layers {
		l := &m.layers[i]
		bytes += vec(m.hidden) * 2
		bytes += mat(l.qW) + mat(l.kW) + mat(l.vW) + mat(l.oW)
		bytes += mat(l.gateW) + mat(l.upW) + mat(l.downW)
		bytes += vec(len(l.qB)) + vec(len(l.kB)) + vec(len(l.vB))
		bytes += vec(len(l.qNorm)) + vec(len(l.kNorm))
	}
	return bytes
}

func newCUDADenseModel(m *denseModel, ctx *cudaContext) (*cudaDenseModel, error) {
	cm := &cudaDenseModel{
		ctx:               ctx,
		cfg:               m.cfg,
		hidden:            m.hidden,
		inter:             m.inter,
		vocab:             m.vocab,
		maxPos:            m.maxPos,
		headDim:           m.headDim,
		numHeads:          m.numHeads,
		numKV:             m.numKV,
		qDim:              m.qDim,
		kvDim:             m.kvDim,
		ropeDim:           m.ropeDim,
		ropeInv:           m.ropeInv,
		ropeAttnScale:     m.ropeAttnScale,
		ropeInvLong:       m.ropeInvLong,
		ropeAttnScaleLong: m.ropeAttnScaleLong,
		ropeSwitchAtPos:   m.ropeSwitchAtPos,
		normEps:           m.normEps,
		attnScale:         m.attnScale,
		qkNorm:            m.qkNorm,
		act:               m.act,
		finalSoftcap:      m.finalSoftcap,
		embedScale:        m.embedScale,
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
		cm.layers = make([]cudaDenseLayer, len(m.layers))
		for i := range m.layers {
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

func (m *cudaDenseModel) vocabSize() int   { return m.vocab }
func (m *cudaDenseModel) maxPosition() int { return m.maxPos }

func (m *cudaDenseModel) newRunState(cacheLen int) (generationState, error) {
	return newCUDARunState(m.ctx, cudaStateDims{
		hidden: m.hidden, inter: m.inter, qDim: m.qDim, kvDim: m.kvDim,
		vocab: m.vocab, layers: len(m.layers), ropeHalf: m.ropeDim / 2,
		cacheLimit: cacheLen,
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
	if err := s.prepareRope(inv, ropeScale, startPos, C, s.cosDev, s.sinDev, s.cosCPU, s.sinCPU); err != nil {
		return err
	}

	hC := m.hidden * C
	interC := m.inter * C
	for li := range m.layers {
		l := &m.layers[li]
		if err := s.rmsnorm(s.x, l.inputNorm, s.xn, m.hidden, C, m.normEps, false); err != nil {
			return err
		}
		if err := s.linear(l.qW, s.xn, l.qB, s.q, C); err != nil {
			return err
		}
		if m.qkNorm {
			if err := s.rmsnormHeads(s.q, l.qNorm, m.numHeads, m.headDim, C, m.normEps, false); err != nil {
				return err
			}
		}
		if err := s.rope(s.q, s.cosDev, s.sinDev, m.numHeads, m.headDim, m.ropeDim, C); err != nil {
			return err
		}

		if C == 1 {
			kptr := s.kCache[li] + uintptr(startPos*m.kvDim)*4
			if err := s.linear(l.kW, s.xn, l.kB, kptr, 1); err != nil {
				return err
			}
			if m.qkNorm {
				if err := s.rmsnormHeads(kptr, l.kNorm, m.numKV, m.headDim, 1, m.normEps, false); err != nil {
					return err
				}
			}
			if err := s.rope(kptr, s.cosDev, s.sinDev, m.numKV, m.headDim, m.ropeDim, 1); err != nil {
				return err
			}
			vptr := s.vCache[li] + uintptr(startPos*m.kvDim)*4
			if err := s.linear(l.vW, s.xn, l.vB, vptr, 1); err != nil {
				return err
			}
		} else {
			if err := s.linear(l.kW, s.xn, l.kB, s.kTmp, C); err != nil {
				return err
			}
			if m.qkNorm {
				if err := s.rmsnormHeads(s.kTmp, l.kNorm, m.numKV, m.headDim, C, m.normEps, false); err != nil {
					return err
				}
			}
			if err := s.rope(s.kTmp, s.cosDev, s.sinDev, m.numKV, m.headDim, m.ropeDim, C); err != nil {
				return err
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
		}

		window := 0
		if l.isSliding {
			window = l.window
		}
		if err := s.attention(s.q, s.kCache[li], s.vCache[li], s.attn, m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, 0); err != nil {
			return err
		}
		if err := s.linear(l.oW, s.attn, cudaVector{}, s.xn, C); err != nil {
			return err
		}
		if err := s.addInplace(s.x, s.xn, hC); err != nil {
			return err
		}

		if err := s.rmsnorm(s.x, l.postAttnNorm, s.xn, m.hidden, C, m.normEps, false); err != nil {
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
		if err := s.linear(l.downW, s.gate, cudaVector{}, s.xn, C); err != nil {
			return err
		}
		if err := s.addInplace(s.x, s.xn, hC); err != nil {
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
