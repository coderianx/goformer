package goformer

import (
	"fmt"
	"math"
)

func init() {
	registerArchitecture("gemma2", buildGemmaModel)
	registerArchitecture("gemma3", buildGemmaModel)
}

func buildGemmaModel(cfg *modelConfig, ws *weightStore) (causalModel, error) {
	return newGemmaModel(cfg, ws)
}

type gemmaLayer struct {
	inputNorm    []float32
	postAttnNorm []float32
	preFFNorm    []float32
	postFFNorm   []float32

	qW, kW, vW, oW    *tensor
	qNorm, kNorm      []float32 // Gemma 3 only (per-head RMSNorm)
	gateW, upW, downW *tensor

	isSliding    bool
	useLocalRope bool
	window       int
}

type gemmaModel struct {
	cfg *modelConfig

	embed  *tensor
	lmHead *tensor
	norm   []float32
	layers []gemmaLayer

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

func newGemmaModel(cfg *modelConfig, ws *weightStore) (*gemmaModel, error) {
	m := &gemmaModel{cfg: cfg, isGemma3: cfg.ModelType == "gemma3", normAddOne: !cfg.NormStoredWithOne}
	hidden := cfg.HiddenSize
	inter := cfg.IntermediateSize
	headDim := cfg.HeadDim
	numHeads := cfg.NumHeads
	numKV := cfg.NumKVHeads
	qDim := numHeads * headDim
	kvDim := numKV * headDim
	ropeDim := int(float64(headDim) * cfg.PartialRotaryFactor)
	m.hidden, m.inter, m.vocab, m.maxPos = hidden, inter, cfg.VocabSize, cfg.MaxPosition
	m.headDim, m.numHeads, m.numKV = headDim, numHeads, numKV
	m.qDim, m.kvDim, m.ropeDim = qDim, kvDim, ropeDim
	m.normEps = float32(cfg.RMSNormEps)
	preAttnScalar := cfg.QueryPreAttnScalar
	if preAttnScalar <= 0 {
		preAttnScalar = float64(headDim)
	}
	m.attnScale = float32(1.0 / math.Sqrt(preAttnScalar))
	m.attnSoftcap = float32(cfg.AttnLogitSoftcap)
	m.finalSoftcap = float32(cfg.FinalLogitSoftcap)
	m.embedScale = float32(math.Sqrt(float64(hidden)))
	m.act = cfg.HiddenAct

	// Weight name prefixes. Gemma 3 checkpoints may be single-modality
	// ("model.") or multimodal ("model.language_model." in current transformers,
	// or the legacy "language_model.model." layout).
	var prefixes []string
	if cfg.ModelType == "gemma3" {
		prefixes = []string{"model.language_model.", "language_model.model.", "model."}
	} else {
		prefixes = []string{"model."}
	}
	lmHeadCandidates := []string{"", "language_model.", "model.language_model."}

	// RoPE tables: global RoPE uses rope_theta + rope_scaling; Gemma 3 local
	// (sliding-window) layers use rope_local_base_freq with default scaling.
	globalInv, globalScale, err := computeRopeInvFreq(cfg.RopeTheta, ropeDim, cfg.RopeScaling, cfg.MaxPosition)
	if err != nil {
		return nil, err
	}
	localInv, localScale, err := computeRopeInvFreq(cfg.RopeLocalBaseFreq, ropeDim, nil, cfg.MaxPosition)
	if err != nil {
		return nil, err
	}
	m.globalInv, m.globalRopeScale = globalInv, globalScale
	m.localInv, m.localRopeScale = localInv, localScale

	embed, name, err := mustWeight(ws, prefixes, "embed_tokens.weight")
	if err != nil {
		return nil, err
	}
	if err := checkMatrix(embed, name, cfg.VocabSize, hidden); err != nil {
		return nil, err
	}
	m.embed = embed

	if lm, lmName, ok := pickTensor(ws, lmHeadCandidates, "lm_head.weight"); ok {
		if err := checkMatrix(lm, lmName, cfg.VocabSize, hidden); err != nil {
			return nil, err
		}
		m.lmHead = lm
	} else if !cfg.TieWordEmbeddings {
		return nil, fmt.Errorf("missing model weight: expected lm_head.weight (tie_word_embeddings is false)")
	}

	if m.norm, err = mustVector(ws, prefixes, "norm.weight", hidden); err != nil {
		return nil, err
	}

	pattern := cfg.SlidingWindowPattern
	if pattern <= 0 {
		if m.isGemma3 {
			pattern = 6
		} else {
			pattern = 2
		}
	}
	m.layers = make([]gemmaLayer, cfg.NumLayers)
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		l := &m.layers[i]
		if l.inputNorm, err = mustVector(ws, prefixes, p+"input_layernorm.weight", hidden); err != nil {
			return nil, err
		}
		if l.postAttnNorm, err = mustVector(ws, prefixes, p+"post_attention_layernorm.weight", hidden); err != nil {
			return nil, err
		}
		if l.preFFNorm, err = mustVector(ws, prefixes, p+"pre_feedforward_layernorm.weight", hidden); err != nil {
			return nil, err
		}
		if l.postFFNorm, err = mustVector(ws, prefixes, p+"post_feedforward_layernorm.weight", hidden); err != nil {
			return nil, err
		}
		if l.qW, err = mustMatrix(ws, prefixes, p+"self_attn.q_proj.weight", qDim, hidden); err != nil {
			return nil, err
		}
		if l.kW, err = mustMatrix(ws, prefixes, p+"self_attn.k_proj.weight", kvDim, hidden); err != nil {
			return nil, err
		}
		if l.vW, err = mustMatrix(ws, prefixes, p+"self_attn.v_proj.weight", kvDim, hidden); err != nil {
			return nil, err
		}
		if l.oW, err = mustMatrix(ws, prefixes, p+"self_attn.o_proj.weight", hidden, qDim); err != nil {
			return nil, err
		}
		if m.isGemma3 {
			if l.qNorm, err = mustVector(ws, prefixes, p+"self_attn.q_norm.weight", headDim); err != nil {
				return nil, err
			}
			if l.kNorm, err = mustVector(ws, prefixes, p+"self_attn.k_norm.weight", headDim); err != nil {
				return nil, err
			}
		}
		if l.gateW, err = mustMatrix(ws, prefixes, p+"mlp.gate_proj.weight", inter, hidden); err != nil {
			return nil, err
		}
		if l.upW, err = mustMatrix(ws, prefixes, p+"mlp.up_proj.weight", inter, hidden); err != nil {
			return nil, err
		}
		if l.downW, err = mustMatrix(ws, prefixes, p+"mlp.down_proj.weight", hidden, inter); err != nil {
			return nil, err
		}
		if cfg.SlidingWindow > 0 {
			if m.isGemma3 {
				l.isSliding = (i+1)%pattern != 0
				l.useLocalRope = l.isSliding
			} else {
				// Gemma 2: even layers use sliding-window attention.
				l.isSliding = i%2 == 0
			}
			if l.isSliding {
				l.window = cfg.SlidingWindow
			}
		}
	}
	return m, nil
}

func (m *gemmaModel) vocabSize() int   { return m.vocab }
func (m *gemmaModel) maxPosition() int { return m.maxPos }

func (m *gemmaModel) newRunState(cacheLen int) (generationState, error) {
	return newBaseRunState(cacheLen, m.hidden, m.inter, m.qDim, m.kvDim, len(m.layers)), nil
}

func (m *gemmaModel) forwardToken(tokenID, pos int, st generationState) error {
	s := st.(*runState)
	if err := s.ensureKV(pos); err != nil {
		return err
	}
	m.forwardTokenCPU(tokenID, pos, s)
	return nil
}

func (m *gemmaModel) forwardTokens(tokens []int, startPos int, st generationState) error {
	s := st.(*runState)
	if len(tokens) == 1 {
		return m.forwardToken(tokens[0], startPos, st)
	}
	for off := 0; off < len(tokens); off += cpuPrefillChunk {
		end := off + cpuPrefillChunk
		if end > len(tokens) {
			end = len(tokens)
		}
		if err := m.prefillChunkCPU(tokens[off:end], startPos+off, s); err != nil {
			return err
		}
	}
	return nil
}

// prefillChunkCPU processes up to cpuPrefillChunk prompt tokens together for
// Gemma 2/3, reusing each weight row across all tokens in the chunk.
func (m *gemmaModel) prefillChunkCPU(tokens []int, startPos int, st *runState) error {
	C := len(tokens)
	if C == 0 {
		return nil
	}
	if err := st.ensureKV(startPos + C - 1); err != nil {
		return err
	}
	p := st.ensurePrefill(m.hidden, m.inter, m.qDim, m.kvDim)
	hC := m.hidden * C
	qC := m.qDim * C
	interC := m.inter * C
	kvC := m.kvDim * C
	for c, tok := range tokens {
		m.embed.copyRowTo(tok, p.x[c*m.hidden:(c+1)*m.hidden], m.embedScale)
	}
	for li := range m.layers {
		l := &m.layers[li]
		inv, ropeScale := m.globalInv, m.globalRopeScale
		if l.useLocalRope {
			inv, ropeScale = m.localInv, m.localRopeScale
		}
		// Attention block.
		copy(p.residual[:hC], p.x[:hC])
		rmsNormRows(p.x[:hC], l.inputNorm, p.xn[:hC], C, m.hidden, m.normEps, m.normAddOne)
		matmulCPU(l.qW, p.xn[:hC], nil, p.q[:qC], m.qDim, m.hidden, C)
		if m.isGemma3 {
			rmsNormHeadsRows(p.q[:qC], l.qNorm, m.numHeads, m.headDim, C, m.normEps, m.normAddOne)
		}
		for c := 0; c < C; c++ {
			applyRoPEHeads(p.q[c*m.qDim:(c+1)*m.qDim], m.numHeads, m.headDim, m.ropeDim, startPos+c, inv, ropeScale)
		}
		matmulCPU(l.kW, p.xn[:hC], nil, p.kTmp[:kvC], m.kvDim, m.hidden, C)
		if m.isGemma3 {
			rmsNormHeadsRows(p.kTmp[:kvC], l.kNorm, m.numKV, m.headDim, C, m.normEps, m.normAddOne)
		}
		for c := 0; c < C; c++ {
			applyRoPEHeads(p.kTmp[c*m.kvDim:(c+1)*m.kvDim], m.numKV, m.headDim, m.ropeDim, startPos+c, inv, ropeScale)
		}
		matmulCPU(l.vW, p.xn[:hC], nil, p.vTmp[:kvC], m.kvDim, m.hidden, C)
		for c := 0; c < C; c++ {
			copy(st.kCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.kTmp[c*m.kvDim:(c+1)*m.kvDim])
			copy(st.vCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.vTmp[c*m.kvDim:(c+1)*m.kvDim])
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		attentionChunkCPU(p.q[:qC], p.attn[:qC], st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, m.attnSoftcap, st.scores)
		matmulCPU(l.oW, p.attn[:qC], nil, p.tmp[:hC], m.hidden, m.qDim, C)
		rmsNormRows(p.tmp[:hC], l.postAttnNorm, p.tmp[:hC], C, m.hidden, m.normEps, m.normAddOne)
		copy(p.x[:hC], p.residual[:hC])
		addInPlace(p.x[:hC], p.tmp[:hC])

		// MLP block.
		copy(p.residual[:hC], p.x[:hC])
		rmsNormRows(p.x[:hC], l.preFFNorm, p.xn[:hC], C, m.hidden, m.normEps, m.normAddOne)
		matmulCPU(l.gateW, p.xn[:hC], nil, p.gate[:interC], m.inter, m.hidden, C)
		matmulCPU(l.upW, p.xn[:hC], nil, p.up[:interC], m.inter, m.hidden, C)
		applyActivation(p.gate[:interC], m.act)
		mulInPlace(p.gate[:interC], p.gate[:interC], p.up[:interC])
		matmulCPU(l.downW, p.gate[:interC], nil, p.tmp[:hC], m.hidden, m.inter, C)
		rmsNormRows(p.tmp[:hC], l.postFFNorm, p.tmp[:hC], C, m.hidden, m.normEps, m.normAddOne)
		copy(p.x[:hC], p.residual[:hC])
		addInPlace(p.x[:hC], p.tmp[:hC])
	}
	rmsNormRows(p.x[:hC], m.norm, p.x[:hC], C, m.hidden, m.normEps, m.normAddOne)
	copy(st.x, p.x[(C-1)*m.hidden:C*m.hidden])
	return nil
}

func (m *gemmaModel) close() error { return nil }

func (m *gemmaModel) forwardTokenCPU(tokenID, pos int, st *runState) {
	m.embed.copyRowTo(tokenID, st.x, m.embedScale)
	for li := range m.layers {
		l := &m.layers[li]

		// --- Attention block ---
		copy(st.residual, st.x)
		rmsNorm(st.x, l.inputNorm, st.xn, m.normEps, m.normAddOne)

		inv, ropeScale := m.globalInv, m.globalRopeScale
		if l.useLocalRope {
			inv, ropeScale = m.localInv, m.localRopeScale
		}

		l.qW.matvec(st.xn, st.q)
		if m.isGemma3 {
			rmsNormHeads(st.q, l.qNorm, m.numHeads, m.headDim, m.normEps, m.normAddOne)
		}
		applyRoPEHeads(st.q, m.numHeads, m.headDim, m.ropeDim, pos, inv, ropeScale)

		kSlice := st.kCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
		l.kW.matvec(st.xn, kSlice)
		if m.isGemma3 {
			rmsNormHeads(kSlice, l.kNorm, m.numKV, m.headDim, m.normEps, m.normAddOne)
		}
		applyRoPEHeads(kSlice, m.numKV, m.headDim, m.ropeDim, pos, inv, ropeScale)

		vSlice := st.vCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
		l.vW.matvec(st.xn, vSlice)

		window := 0
		if l.isSliding {
			window = l.window
		}
		attentionDecode(st.q, st.attn, st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, pos, window, m.attnScale, m.attnSoftcap, st.scores)
		l.oW.matvec(st.attn, st.tmp)
		rmsNorm(st.tmp, l.postAttnNorm, st.tmp, m.normEps, m.normAddOne)
		copy(st.x, st.residual)
		addInPlace(st.x, st.tmp)

		// --- MLP block ---
		copy(st.residual, st.x)
		rmsNorm(st.x, l.preFFNorm, st.xn, m.normEps, m.normAddOne)
		l.gateW.matvec(st.xn, st.gate)
		l.upW.matvec(st.xn, st.up)
		applyActivation(st.gate, m.act)
		mulInPlace(st.gate, st.gate, st.up)
		l.downW.matvec(st.gate, st.tmp)
		rmsNorm(st.tmp, l.postFFNorm, st.tmp, m.normEps, m.normAddOne)
		copy(st.x, st.residual)
		addInPlace(st.x, st.tmp)
	}
	rmsNorm(st.x, m.norm, st.x, m.normEps, m.normAddOne)
}

func (m *gemmaModel) logits(st generationState, out []float32) error {
	m.logitsCPU(st.(*runState), out)
	return nil
}

func (m *gemmaModel) logitsCPU(st *runState, out []float32) {
	if m.lmHead != nil {
		m.lmHead.matvec(st.x, out)
	} else {
		m.embed.matvec(st.x, out)
	}
	if m.finalSoftcap > 0 {
		cap := m.finalSoftcap
		for i := range out {
			out[i] = cap * float32(math.Tanh(float64(out[i]/cap)))
		}
	}
}

func (m *gemmaModel) newPagedCache(pageSize, numBlocks, maxBatch int) (pagedKVCache, error) {
	return newCPUPagedCache(pageSize, numBlocks, maxBatch, m.maxPos, m.hidden, m.inter, m.qDim, m.kvDim, len(m.layers))
}

func (m *gemmaModel) pagedPrefillChunk() int { return cpuPrefillChunk }

func (m *gemmaModel) forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32, logitItems []int, logitDst [][]float32, longRope []bool) error {
	pc, ok := cache.(*cpuPagedCache)
	if !ok {
		return fmt.Errorf("goformer: invalid paged KV cache type %T for CPU Gemma model", cache)
	}
	C := len(tokens)
	if C == 0 {
		return nil
	}
	if C > pc.maxBatch || len(positions) != C || len(pageTables) != C {
		return fmt.Errorf("goformer: invalid paged batch (tokens=%d positions=%d tables=%d maxBatch=%d)", C, len(positions), len(pageTables), pc.maxBatch)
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
		m.embed.copyRowTo(tokens[ti], pc.x[ti*m.hidden:(ti+1)*m.hidden], m.embedScale)
	}
	for li := range m.layers {
		l := &m.layers[li]
		inv, ropeScale := m.globalInv, m.globalRopeScale
		if l.useLocalRope {
			inv, ropeScale = m.localInv, m.localRopeScale
		}
		copy(pc.residual[:hC], pc.x[:hC])
		rmsNormRows(pc.x[:hC], l.inputNorm, pc.xn[:hC], C, m.hidden, m.normEps, m.normAddOne)
		matmulCPU(l.qW, pc.xn[:hC], nil, pc.q[:qC], m.qDim, m.hidden, C)
		if m.isGemma3 {
			rmsNormHeadsRows(pc.q[:qC], l.qNorm, m.numHeads, m.headDim, C, m.normEps, m.normAddOne)
		}
		matmulCPU(l.kW, pc.xn[:hC], nil, pc.kTmp[:kvC], m.kvDim, m.hidden, C)
		if m.isGemma3 {
			rmsNormHeadsRows(pc.kTmp[:kvC], l.kNorm, m.numKV, m.headDim, C, m.normEps, m.normAddOne)
		}
		matmulCPU(l.vW, pc.xn[:hC], nil, pc.vTmp[:kvC], m.kvDim, m.hidden, C)
		for item := 0; item < C; item++ {
			applyRoPEHeads(pc.q[item*m.qDim:(item+1)*m.qDim], m.numHeads, m.headDim, m.ropeDim, positions[item], inv, ropeScale)
			applyRoPEHeads(pc.kTmp[item*m.kvDim:(item+1)*m.kvDim], m.numKV, m.headDim, m.ropeDim, positions[item], inv, ropeScale)
		}
		for item := 0; item < C; item++ {
			if err := cpuPagedAppendKV(pc, li, pageTables[item], positions[item], pc.kTmp[item*m.kvDim:(item+1)*m.kvDim], pc.vTmp[item*m.kvDim:(item+1)*m.kvDim]); err != nil {
				return err
			}
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		if err := cpuPagedAttention(pc.q[:qC], pc.attn[:qC], pc, li, pageTables, positions, C, m.numHeads, m.numKV, m.headDim, m.qDim, window, m.attnScale, m.attnSoftcap, pc.scores); err != nil {
			return err
		}
		matmulCPU(l.oW, pc.attn[:qC], nil, pc.tmp[:hC], m.hidden, m.qDim, C)
		rmsNormRows(pc.tmp[:hC], l.postAttnNorm, pc.tmp[:hC], C, m.hidden, m.normEps, m.normAddOne)
		copy(pc.x[:hC], pc.residual[:hC])
		addInPlace(pc.x[:hC], pc.tmp[:hC])

		copy(pc.residual[:hC], pc.x[:hC])
		rmsNormRows(pc.x[:hC], l.preFFNorm, pc.xn[:hC], C, m.hidden, m.normEps, m.normAddOne)
		matmulCPU(l.gateW, pc.xn[:hC], nil, pc.gate[:interC], m.inter, m.hidden, C)
		matmulCPU(l.upW, pc.xn[:hC], nil, pc.up[:interC], m.inter, m.hidden, C)
		applyActivation(pc.gate[:interC], m.act)
		mulInPlace(pc.gate[:interC], pc.gate[:interC], pc.up[:interC])
		matmulCPU(l.downW, pc.gate[:interC], nil, pc.tmp[:hC], m.hidden, m.inter, C)
		rmsNormRows(pc.tmp[:hC], l.postFFNorm, pc.tmp[:hC], C, m.hidden, m.normEps, m.normAddOne)
		copy(pc.x[:hC], pc.residual[:hC])
		addInPlace(pc.x[:hC], pc.tmp[:hC])
	}
	rmsNormRows(pc.x[:hC], m.norm, pc.x[:hC], C, m.hidden, m.normEps, m.normAddOne)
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
		target := dst[:m.vocab]
		hidden := pc.x[item*m.hidden : (item+1)*m.hidden]
		if m.lmHead != nil {
			m.lmHead.matvec(hidden, target)
		} else {
			m.embed.matvec(hidden, target)
		}
		if m.finalSoftcap > 0 {
			cap := m.finalSoftcap
			for i := range target {
				target[i] = cap * float32(math.Tanh(float64(target[i]/cap)))
			}
		}
	}
	return nil
}
