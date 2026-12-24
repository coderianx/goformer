package goformer

import (
	"fmt"
	"math"
)

// pagedKVCache is a device-specific paged KV cache owned by an Engine.
type pagedKVCache interface {
	close() error
}

// pagedModel is implemented by dense/Gemma model backends that can run
// continuous-batching steps against a paged KV cache. newPagedCache's third
// argument is the maximum number of tokens processed in one forward call
// (max concurrent sequences, or the prefill chunk size if larger).
// tokens/positions and pageTables have one entry per token in the batch;
// logitItems/logitDst select which batch items need logits written
// (len(logitItems) may be 0 for prefill chunks that are not final chunks).
// longRope optionally overrides LongRoPE short/long selection per batch item.
type pagedModel interface {
	newPagedCache(pageSize, numBlocks, maxBatch int) (pagedKVCache, error)
	forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32, logitItems []int, logitDst [][]float32, longRope []bool) error
	pagedPrefillChunk() int
}

type cpuPagedCache struct {
	pageSize   int
	numPages   int
	kvDim      int
	layers     int
	maxBatch   int
	maxPos     int
	kPages     [][]float32 // per layer: [numPages * pageSize * kvDim]
	vPages     [][]float32
	x, xn, tmp []float32
	residual   []float32
	q, attn    []float32
	gate, up   []float32
	kTmp, vTmp []float32
	scores     []float32
	moe        moeCPUScratch
}

func newCPUPagedCache(pageSize, numBlocks, maxBatch, maxPos, hidden, inter, qDim, kvDim, layers int) (*cpuPagedCache, error) {
	if pageSize <= 0 || numBlocks <= 0 || maxBatch <= 0 || maxPos <= 0 {
		return nil, fmt.Errorf("goformer: invalid paged KV cache configuration (pageSize=%d blocks=%d maxBatch=%d maxPos=%d)", pageSize, numBlocks, maxBatch, maxPos)
	}
	pageElems := int64(numBlocks) * int64(pageSize) * int64(kvDim)
	if pageElems <= 0 || pageElems > int64(math.MaxInt/4) || int64(layers)*pageElems*2 > int64(math.MaxInt/4) {
		return nil, fmt.Errorf("goformer: paged KV cache is too large (%d blocks x %d tokens x %d kv dims x %d layers)", numBlocks, pageSize, kvDim, layers)
	}
	c := &cpuPagedCache{
		pageSize: pageSize,
		numPages: numBlocks,
		kvDim:    kvDim,
		layers:   layers,
		maxBatch: maxBatch,
		maxPos:   maxPos,
		kPages:   make([][]float32, layers),
		vPages:   make([][]float32, layers),
		x:        make([]float32, hidden*maxBatch),
		xn:       make([]float32, hidden*maxBatch),
		tmp:      make([]float32, hidden*maxBatch),
		residual: make([]float32, hidden*maxBatch),
		q:        make([]float32, qDim*maxBatch),
		attn:     make([]float32, qDim*maxBatch),
		gate:     make([]float32, inter*maxBatch),
		up:       make([]float32, inter*maxBatch),
		kTmp:     make([]float32, kvDim*maxBatch),
		vTmp:     make([]float32, kvDim*maxBatch),
		scores:   make([]float32, maxPos+1),
	}
	for i := 0; i < layers; i++ {
		c.kPages[i] = make([]float32, int(pageElems))
		c.vPages[i] = make([]float32, int(pageElems))
	}
	return c, nil
}

func (c *cpuPagedCache) close() error {
	if c == nil {
		return nil
	}
	c.kPages = nil
	c.vPages = nil
	return nil
}

// cpuPagedAppendKV writes one token's K and V rows into the paged cache.
func cpuPagedAppendKV(c *cpuPagedCache, layer int, pageTable []int32, pos int, kRow, vRow []float32) error {
	blockIdx := pos / c.pageSize
	if blockIdx < 0 || blockIdx >= len(pageTable) {
		return fmt.Errorf("goformer: KV page table too short for position %d", pos)
	}
	phys := int(pageTable[blockIdx])
	if phys < 0 || phys >= c.numPages {
		return fmt.Errorf("goformer: invalid physical KV page %d", phys)
	}
	slot := pos % c.pageSize
	off := (phys*c.pageSize + slot) * c.kvDim
	copy(c.kPages[layer][off:off+c.kvDim], kRow[:c.kvDim])
	copy(c.vPages[layer][off:off+c.kvDim], vRow[:c.kvDim])
	return nil
}

// cpuPagedAttention computes paged causal attention for C query items, each
// with its own position and KV page table. q/out are token-major [C][qRow].
func cpuPagedAttention(q, out []float32, c *cpuPagedCache, layer int, pageTables [][]int32, positions []int, C, numHeads, numKVHeads, headDim, qDim int, window int, scale, softcap float32, scores []float32) error {
	group := numHeads / numKVHeads
	for ci := 0; ci < C; ci++ {
		pos := positions[ci]
		if pos < 0 || pos > c.maxPos {
			return fmt.Errorf("goformer: position %d out of range", pos)
		}
		start := 0
		if window > 0 && pos-window+1 > 0 {
			start = pos - window + 1
		}
		n := pos - start + 1
		if n > len(scores) {
			return fmt.Errorf("goformer: attention scratch too small (%d < %d)", len(scores), n)
		}
		pt := pageTables[ci]
		qTok := q[ci*qDim : (ci+1)*qDim]
		outTok := out[ci*qDim : (ci+1)*qDim]
		for h := 0; h < numHeads; h++ {
			kvh := h / group
			qHead := qTok[h*headDim : (h+1)*headDim]
			sc := scores[:n]
			for j := 0; j < n; j++ {
				kp := start + j
				blockIdx := kp / c.pageSize
				if blockIdx < 0 || blockIdx >= len(pt) {
					return fmt.Errorf("goformer: KV page table too short for position %d", kp)
				}
				phys := int(pt[blockIdx])
				if phys < 0 || phys >= c.numPages {
					return fmt.Errorf("goformer: invalid physical KV page %d", phys)
				}
				slot := kp % c.pageSize
				off := (phys*c.pageSize+slot)*c.kvDim + kvh*headDim
				s := dotF32(qHead, c.kPages[layer][off:off+headDim]) * scale
				if softcap > 0 {
					s = softcap * float32(math.Tanh(float64(s/softcap)))
				}
				sc[j] = s
			}
			softmaxInPlace(sc)
			outHead := outTok[h*headDim : (h+1)*headDim]
			for d := range outHead {
				outHead[d] = 0
			}
			for j := 0; j < n; j++ {
				prob := sc[j]
				if prob == 0 {
					continue
				}
				kp := start + j
				blockIdx := kp / c.pageSize
				phys := int(pt[blockIdx])
				slot := kp % c.pageSize
				off := (phys*c.pageSize+slot)*c.kvDim + kvh*headDim
				vRow := c.vPages[layer][off : off+headDim]
				for d := 0; d < headDim; d++ {
					outHead[d] += prob * vRow[d]
				}
			}
		}
	}
	return nil
}

// densePagedInv selects the RoPE tables for one batch item.
func (m *denseModel) densePagedInv(item int, pos int, longRope []bool) ([]float64, float32) {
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

func (m *denseModel) newPagedCache(pageSize, numBlocks, maxBatch int) (pagedKVCache, error) {
	c, err := newCPUPagedCache(pageSize, numBlocks, maxBatch, m.maxPos, m.hidden, m.scratchInter, m.qDim, m.kvDim, len(m.layers))
	if err != nil {
		return nil, err
	}
	if m.moe {
		c.moe.init(maxBatch, m.numExperts, m.topK, m.moeInter, m.hidden)
	}
	return c, nil
}

func (m *denseModel) pagedPrefillChunk() int { return cpuPrefillChunk }

func writeDenseLogit(dst []float32, m *denseModel, hidden []float32) {
	dst = dst[:m.vocab]
	if m.lmHead != nil {
		m.lmHead.matvec(hidden, dst)
	} else {
		m.embed.matvec(hidden, dst)
	}
	if m.logitsScaling != 0 && m.logitsScaling != 1 {
		scaleInPlace(dst, 1/m.logitsScaling)
	}
	if m.logitsMultiplier != 0 && m.logitsMultiplier != 1 {
		scaleInPlace(dst, m.logitsMultiplier)
	}
	if m.finalSoftcap > 0 {
		cap := m.finalSoftcap
		for i := range dst {
			dst[i] = cap * float32(math.Tanh(float64(dst[i]/cap)))
		}
	}
}

func (m *denseModel) forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32, logitItems []int, logitDst [][]float32, longRope []bool) error {
	c, ok := cache.(*cpuPagedCache)
	if !ok {
		return fmt.Errorf("goformer: invalid paged KV cache type %T for CPU dense model", cache)
	}
	C := len(tokens)
	if C == 0 {
		return nil
	}
	if C > c.maxBatch || len(positions) != C || len(pageTables) != C {
		return fmt.Errorf("goformer: invalid paged batch (tokens=%d positions=%d tables=%d maxBatch=%d)", C, len(positions), len(pageTables), c.maxBatch)
	}
	for i := 0; i < C; i++ {
		if tokens[i] < 0 || tokens[i] >= m.vocab {
			return fmt.Errorf("goformer: token id %d out of range", tokens[i])
		}
		if positions[i] < 0 || positions[i] >= m.maxPos {
			return fmt.Errorf("goformer: position %d out of range", positions[i])
		}
	}
	hC := m.hidden * C
	qC := m.qDim * C
	kvC := m.kvDim * C
	interC := m.inter * C
	for ti := 0; ti < C; ti++ {
		m.embed.copyRowTo(tokens[ti], c.x[ti*m.hidden:(ti+1)*m.hidden], m.embedScale)
	}
	if m.embedNorm {
		for ti := 0; ti < C; ti++ {
			x := c.x[ti*m.hidden : (ti+1)*m.hidden]
			rmsNorm(x, nil, x, m.normEps, false)
		}
	}
	for li := range m.layers {
		l := &m.layers[li]
		if m.loops > 1 && !m.skipLoopFinalNorm && li > 0 && li%m.physLayers == 0 {
			rmsNormRows(c.x[:hC], m.norm, c.x[:hC], C, m.hidden, m.normEps, false)
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		if m.olmo2 {
			matmulCPU(l.qW, c.x[:hC], nil, c.q[:qC], m.qDim, m.hidden, C)
			rmsNormRows(c.q[:qC], l.qNorm, c.q[:qC], C, m.qDim, m.normEps, false)
			matmulCPU(l.kW, c.x[:hC], nil, c.kTmp[:kvC], m.kvDim, m.hidden, C)
			rmsNormRows(c.kTmp[:kvC], l.kNorm, c.kTmp[:kvC], C, m.kvDim, m.normEps, false)
			matmulCPU(l.vW, c.x[:hC], nil, c.vTmp[:kvC], m.kvDim, m.hidden, C)
		} else {
			rmsNormRows(c.x[:hC], l.inputNorm, c.xn[:hC], C, m.hidden, m.normEps, m.centeredNorms)
			matmulCPU(l.qW, c.xn[:hC], l.qB, c.q[:qC], m.qDim, m.hidden, C)
			if m.qkNorm {
				if m.qkNormFullWidth {
					rmsNormRows(c.q[:qC], l.qNorm, c.q[:qC], C, m.qDim, m.normEps, false)
				} else {
					rmsNormHeadsRows(c.q[:qC], l.qNorm, m.numHeads, m.headDim, C, m.normEps, false)
				}
			}
			matmulCPU(l.kW, c.xn[:hC], l.kB, c.kTmp[:kvC], m.kvDim, m.hidden, C)
			if m.qkNorm {
				if m.qkNormFullWidth {
					rmsNormRows(c.kTmp[:kvC], l.kNorm, c.kTmp[:kvC], C, m.kvDim, m.normEps, false)
				} else {
					rmsNormHeadsRows(c.kTmp[:kvC], l.kNorm, m.numKV, m.headDim, C, m.normEps, false)
				}
			}
			matmulCPU(l.vW, c.xn[:hC], l.vB, c.vTmp[:kvC], m.kvDim, m.hidden, C)
		}
		if !l.noRope {
			for item := 0; item < C; item++ {
				inv, scale := m.densePagedInv(item, positions[item], longRope)
				applyRoPEHeads(c.q[item*m.qDim:(item+1)*m.qDim], m.numHeads, m.headDim, m.ropeDim, positions[item], inv, scale)
				applyRoPEHeads(c.kTmp[item*m.kvDim:(item+1)*m.kvDim], m.numKV, m.headDim, m.ropeDim, positions[item], inv, scale)
			}
		}
		for item := 0; item < C; item++ {
			if err := cpuPagedAppendKV(c, li, pageTables[item], positions[item], c.kTmp[item*m.kvDim:(item+1)*m.kvDim], c.vTmp[item*m.kvDim:(item+1)*m.kvDim]); err != nil {
				return err
			}
		}
		if err := cpuPagedAttention(c.q[:qC], c.attn[:qC], c, li, pageTables, positions, C, m.numHeads, m.numKV, m.headDim, m.qDim, window, m.attnScale, 0, c.scores); err != nil {
			return err
		}
		if l.attnGateW != nil {
			matmulCPU(l.attnGateW, c.xn[:hC], nil, c.q[:qC], m.qDim, m.hidden, C)
			sigmoidInPlace(c.q[:qC])
			mulInPlace(c.attn[:qC], c.attn[:qC], c.q[:qC])
		}
		matmulCPU(l.oW, c.attn[:qC], nil, c.tmp[:hC], m.hidden, m.qDim, C)
		if m.olmo2 {
			rmsNormRows(c.tmp[:hC], l.attnOutNorm, c.tmp[:hC], C, m.hidden, m.normEps, false)
			addInPlace(c.x[:hC], c.tmp[:hC])
			matmulCPU(l.gateW, c.x[:hC], nil, c.gate[:interC], m.inter, m.hidden, C)
			matmulCPU(l.upW, c.x[:hC], nil, c.up[:interC], m.inter, m.hidden, C)
			applyActivation(c.gate[:interC], m.act)
			mulInPlace(c.gate[:interC], c.gate[:interC], c.up[:interC])
			matmulCPU(l.downW, c.gate[:interC], nil, c.tmp[:hC], m.hidden, m.inter, C)
			rmsNormRows(c.tmp[:hC], l.ffnOutNorm, c.tmp[:hC], C, m.hidden, m.normEps, false)
			addInPlace(c.x[:hC], c.tmp[:hC])
		} else {
			if m.attnOutNorm {
				rmsNormRows(c.tmp[:hC], l.attnOutNorm, c.tmp[:hC], C, m.hidden, m.postNormEps, m.centeredNorms)
			}
			addScaledInPlace(c.x[:hC], c.tmp[:hC], m.residualMultiplier)
			rmsNormRows(c.x[:hC], l.postAttnNorm, c.xn[:hC], C, m.hidden, m.normEps, m.centeredNorms)
			if l.isMoE {
				moeOut := m.moeMLPBatchCPU(c.xn[:hC], C, l, &c.moe)
				addScaledInPlace(c.x[:hC], moeOut, m.residualMultiplier)
				continue
			}
			matmulCPU(l.gateW, c.xn[:hC], nil, c.gate[:interC], m.inter, m.hidden, C)
			matmulCPU(l.upW, c.xn[:hC], nil, c.up[:interC], m.inter, m.hidden, C)
			applyActivation(c.gate[:interC], m.act)
			mulInPlace(c.gate[:interC], c.gate[:interC], c.up[:interC])
			matmulCPU(l.downW, c.gate[:interC], nil, c.tmp[:hC], m.hidden, m.inter, C)
			if m.ffnOutNorm {
				rmsNormRows(c.tmp[:hC], l.ffnOutNorm, c.tmp[:hC], C, m.hidden, m.postNormEps, m.centeredNorms)
			}
			addScaledInPlace(c.x[:hC], c.tmp[:hC], m.residualMultiplier)
		}
	}
	rmsNormRows(c.x[:hC], m.norm, c.x[:hC], C, m.hidden, m.normEps, false)
	if len(logitItems) != len(logitDst) {
		return fmt.Errorf("goformer: logitItems (%d) and logit destinations (%d) length mismatch", len(logitItems), len(logitDst))
	}
	for k, dst := range logitDst {
		item := logitItems[k]
		if item < 0 || item >= C {
			return fmt.Errorf("goformer: logit item %d out of batch range [0,%d)", item, C)
		}
		if len(dst) < m.vocab {
			return fmt.Errorf("goformer: logits destination has %d elements, need %d", len(dst), m.vocab)
		}
		writeDenseLogit(dst, m, c.x[item*m.hidden:(item+1)*m.hidden])
	}
	return nil
}
