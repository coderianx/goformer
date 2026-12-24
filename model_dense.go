package goformer

import (
	"fmt"
	"math"
)

// generationState is the per-generation working state (scratch buffers and
// KV cache) owned by a model backend.
type generationState interface {
	close() error
}

// causalModel is the architecture-independent interface used by generation.
type causalModel interface {
	newRunState(cacheLen int) (generationState, error)
	forwardToken(tokenID, pos int, st generationState) error
	forwardTokens(tokens []int, startPos int, st generationState) error
	logits(st generationState, out []float32) error
	vocabSize() int
	maxPosition() int
	close() error
}

// runState holds the per-generation scratch buffers and the KV cache. The KV
// cache starts small and grows geometrically up to cacheLimit tokens so that
// requesting a large max_new_tokens does not allocate huge buffers up front.
type runState struct {
	cacheLen   int // current KV cache capacity in tokens
	cacheLimit int // maximum number of tokens that will be processed
	kvDim      int
	x          []float32
	xn         []float32
	tmp        []float32
	residual   []float32
	q          []float32
	attn       []float32
	gate       []float32
	up         []float32

	kCache [][]float32 // per layer: [cacheLen * kvDim]
	vCache [][]float32
	scores []float32 // attention scores scratch: [cacheLen]

	moe     moeCPUScratch
	prefill *cpuPrefillBuffers // lazily allocated batched prefill scratch
}

func newBaseRunState(cacheLen, hidden, inter, qDim, kvDim, layers int) *runState {
	initial := cacheLen
	if initial > 256 {
		initial = 256
	}
	if initial < 1 {
		initial = 1
	}
	st := &runState{
		cacheLen:   initial,
		cacheLimit: cacheLen,
		kvDim:      kvDim,
		x:          make([]float32, hidden),
		xn:         make([]float32, hidden),
		tmp:        make([]float32, hidden),
		residual:   make([]float32, hidden),
		q:          make([]float32, qDim),
		attn:       make([]float32, qDim),
		gate:       make([]float32, inter),
		up:         make([]float32, inter),
		kCache:     make([][]float32, layers),
		vCache:     make([][]float32, layers),
		scores:     make([]float32, initial),
	}
	for i := 0; i < layers; i++ {
		st.kCache[i] = make([]float32, initial*kvDim)
		st.vCache[i] = make([]float32, initial*kvDim)
	}
	return st
}

func (st *runState) close() error { return nil }

// ensureKV makes sure the KV cache can store the token at position pos.
func (st *runState) ensureKV(pos int) error {
	if pos < st.cacheLen {
		return nil
	}
	newCap := st.cacheLen * 2
	for newCap <= pos {
		newCap *= 2
	}
	if newCap > st.cacheLimit {
		newCap = st.cacheLimit
	}
	for i := range st.kCache {
		nk := make([]float32, newCap*st.kvDim)
		copy(nk, st.kCache[i])
		st.kCache[i] = nk
		nv := make([]float32, newCap*st.kvDim)
		copy(nv, st.vCache[i])
		st.vCache[i] = nv
	}
	ns := make([]float32, newCap)
	copy(ns, st.scores)
	st.scores = ns
	st.cacheLen = newCap
	return nil
}

// ---------------------------------------------------------------------------
// Weight loading helpers
// ---------------------------------------------------------------------------

func mustMatrix(ws *weightStore, prefixes []string, suffix string, rows, cols int) (*tensor, error) {
	t, name, err := mustWeight(ws, prefixes, suffix)
	if err != nil {
		return nil, err
	}
	if err := checkMatrix(t, name, rows, cols); err != nil {
		return nil, err
	}
	return t, nil
}

func mustVector(ws *weightStore, prefixes []string, suffix string, n int) ([]float32, error) {
	t, name, err := mustWeight(ws, prefixes, suffix)
	if err != nil {
		return nil, err
	}
	if err := checkVector(t, name, n); err != nil {
		return nil, err
	}
	v, err := toFloat32Vec(t, name)
	if err != nil {
		return nil, err
	}
	return v, nil
}

func optionalVector(ws *weightStore, prefixes []string, suffix string, n int) ([]float32, error) {
	t, name, ok := pickTensor(ws, prefixes, suffix)
	if !ok {
		return nil, nil
	}
	if err := checkVector(t, name, n); err != nil {
		return nil, err
	}
	v, err := toFloat32Vec(t, name)
	if err != nil {
		return nil, err
	}
	return v, nil
}

// ---------------------------------------------------------------------------
// Dense transformer: Qwen2 / Qwen2.5, Llama 3, Qwen3, Mistral / Ministral,
// Phi-3 / Phi-3.5 / Phi-4-mini / Phi-4
// ---------------------------------------------------------------------------

func init() {
	registerArchitecture("qwen2", buildDenseModel)
	registerArchitecture("llama", buildDenseModel)
	registerArchitecture("qwen3", buildDenseModel)
	registerArchitecture("qwen3_moe", buildDenseModel)
	registerArchitecture("nanbeige", buildDenseModel)
	registerArchitecture("minimax_m2", buildDenseModel)
	registerArchitecture("muse_glimmer", buildDenseModel)
	registerArchitecture("mistral", buildDenseModel)
	registerArchitecture("phi3", buildDenseModel)
	registerArchitecture("olmo2", buildDenseModel)
	registerArchitecture("granite", buildDenseModel)
	registerArchitecture("smollm3", buildDenseModel)
}

func buildDenseModel(cfg *modelConfig, ws *weightStore) (causalModel, error) {
	return newDenseModel(cfg, ws)
}

type denseLayer struct {
	inputNorm    []float32
	postAttnNorm []float32

	// OLMo 2 post-norms (applied to attention/MLP outputs before residual add)
	// and full-width Q/K RMSNorm weights.
	attnOutNorm []float32
	ffnOutNorm  []float32

	qW, kW, vW, oW *tensor
	qB, kB, vB     []float32 // optional (Qwen2)
	qNorm, kNorm   []float32 // Qwen3 per-head or OLMo2 full-width QK-norm

	gateW, upW, downW *tensor

	// Qwen3-MoE / MiniMax-M2: router projection [numExperts, hidden],
	// optional router correction bias, and routed experts.
	isMoE      bool
	routerW    *tensor
	routerBias []float32
	experts    []moeExpert

	// Muse Glimmer attention output gate: sigmoid(gate_proj(x)) * attn_out.
	attnGateW *tensor

	noRope    bool // SmolLM3 NoPE layers
	isSliding bool
	window    int
}

type denseModel struct {
	cfg *modelConfig

	embed  *tensor
	lmHead *tensor // nil means tied to embed
	norm   []float32
	layers []denseLayer

	hidden, inter, vocab, maxPos int
	headDim, numHeads, numKV     int
	qDim, kvDim, ropeDim         int
	scratchInter                 int // max(inter, moeInter) for scratch buffers

	ropeInv           []float64
	ropeAttnScale     float32
	ropeInvLong       []float64 // LongRoPE long-context frequencies (Phi-3.5+/Phi-4-mini)
	ropeAttnScaleLong float32
	ropeSwitchAtPos   int // LongRoPE switches when seq_len > ropeSwitchAtPos; 0 = no switch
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

func newDenseModel(cfg *modelConfig, ws *weightStore) (*denseModel, error) {
	m := &denseModel{cfg: cfg}
	prefixes := []string{"model."}
	if cfg.ModelType == "muse_glimmer" {
		prefixes = []string{"model.language_model.", "model."}
	}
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
	m.scratchInter = inter
	m.moe = cfg.ModelType == "qwen3_moe" || cfg.ModelType == "minimax_m2"
	if m.moe {
		m.numExperts = cfg.NumExperts
		m.topK = cfg.NumExpertsPerTok
		m.moeInter = cfg.MoeIntermediateSize
		m.normTopKProb = cfg.NormTopKProb
		m.moeRouting = cfg.MoeRouting
		if m.moeRouting == "" {
			m.moeRouting = "softmax"
		}
		if m.moeInter > m.scratchInter {
			m.scratchInter = m.moeInter
		}
	}
	m.loops = cfg.NumLoops
	if m.loops < 1 {
		m.loops = 1
	}
	m.physLayers = cfg.NumLayers
	m.skipLoopFinalNorm = cfg.SkipLoopFinalNorm
	m.qkNormFullWidth = cfg.QKNormFullWidth
	m.centeredNorms = cfg.CenteredNorms
	m.attnOutNorm = cfg.ModelType == "muse_glimmer"
	m.ffnOutNorm = cfg.ModelType == "muse_glimmer"
	m.embedNorm = cfg.ModelType == "muse_glimmer"
	m.logitsMultiplier = float32(cfg.LogitsMultiplier)
	if m.logitsMultiplier == 0 {
		m.logitsMultiplier = 1
	}
	m.postNormEps = m.normEps
	if cfg.PostNormEps > 0 {
		m.postNormEps = float32(cfg.PostNormEps)
	}
	m.normEps = float32(cfg.RMSNormEps)
	m.attnScale = float32(1.0 / math.Sqrt(float64(headDim)))
	if cfg.ModelType == "granite" && cfg.AttentionMultiplier > 0 {
		m.attnScale = float32(cfg.AttentionMultiplier)
	}
	m.act = cfg.HiddenAct
	m.finalSoftcap = float32(cfg.FinalLogitSoftcap)
	m.embedScale = float32(cfg.EmbeddingMultiplier)
	if m.embedScale == 0 {
		m.embedScale = 1
	}
	m.olmo2 = cfg.ModelType == "olmo2"
	m.residualMultiplier = float32(cfg.ResidualMultiplier)
	if m.residualMultiplier == 0 {
		m.residualMultiplier = 1
	}
	m.logitsScaling = float32(cfg.LogitsScaling)
	if m.logitsScaling == 0 {
		m.logitsScaling = 1
	}
	m.qkNorm = cfg.ModelType == "qwen3" || cfg.ModelType == "qwen3_moe" || cfg.ModelType == "olmo2" ||
		cfg.ModelType == "minimax_m2" || cfg.ModelType == "muse_glimmer"
	if cfg.ModelType == "olmo2" {
		m.qkNormFullWidth = true
	}

	var inv []float64
	var ropeScale float32
	if cfg.RopeScaling != nil && cfg.RopeScaling.Type == "longrope" {
		shortInv, err := computeLongropeInvFreq(cfg.RopeTheta, ropeDim, cfg.RopeScaling.ShortFactor)
		if err != nil {
			return nil, err
		}
		longInv, err := computeLongropeInvFreq(cfg.RopeTheta, ropeDim, cfg.RopeScaling.LongFactor)
		if err != nil {
			return nil, err
		}
		scale := longropeAttentionScale(cfg.MaxPosition, cfg.RopeScaling.OriginalMaxPosition)
		if cfg.RopeScaling.AttentionFactor != nil {
			scale = float32(*cfg.RopeScaling.AttentionFactor)
		}
		inv = shortInv
		ropeScale = scale
		m.ropeInvLong = longInv
		m.ropeAttnScaleLong = scale
		m.ropeSwitchAtPos = cfg.RopeScaling.OriginalMaxPosition
	} else {
		var err error
		inv, ropeScale, err = computeRopeInvFreq(cfg.RopeTheta, ropeDim, cfg.RopeScaling, cfg.MaxPosition)
		if err != nil {
			return nil, err
		}
	}
	m.ropeInv = inv
	m.ropeAttnScale = ropeScale

	embed, name, err := mustWeight(ws, prefixes, "embed_tokens.weight")
	if err != nil {
		return nil, err
	}
	if err := checkMatrix(embed, name, cfg.VocabSize, hidden); err != nil {
		return nil, err
	}
	m.embed = embed

	if lm, lmName, ok := pickTensor(ws, []string{""}, "lm_head.weight"); ok {
		if err := checkMatrix(lm, lmName, cfg.VocabSize, hidden); err != nil {
			return nil, err
		}
		m.lmHead = lm
	} else if !cfg.TieWordEmbeddings {
		return nil, fmt.Errorf("missing model weight: expected lm_head.weight (tie_word_embeddings is false)")
	}

	m.norm, err = mustVector(ws, prefixes, "norm.weight", hidden)
	if err != nil {
		return nil, err
	}

	m.layers = make([]denseLayer, cfg.NumLayers)
	for i := 0; i < cfg.NumLayers; i++ {
		p := fmt.Sprintf("layers.%d.", i)
		l := &m.layers[i]
		if cfg.ModelType == "olmo2" {
			// OLMo 2 has no input/pre-MLP norms; it uses full-width Q/K
			// RMSNorm and post-attention/post-FFN norms before residual adds.
			if _, _, fused := pickTensor(ws, prefixes, p+"self_attn.qkv_proj.weight"); fused {
				qkv, err := mustMatrix(ws, prefixes, p+"self_attn.qkv_proj.weight", qDim+2*kvDim, hidden)
				if err != nil {
					return nil, err
				}
				l.qW = sliceTensorRows(qkv, 0, qDim)
				l.kW = sliceTensorRows(qkv, qDim, kvDim)
				l.vW = sliceTensorRows(qkv, qDim+kvDim, kvDim)
			} else {
				if l.qW, err = mustMatrix(ws, prefixes, p+"self_attn.q_proj.weight", qDim, hidden); err != nil {
					return nil, err
				}
				if l.kW, err = mustMatrix(ws, prefixes, p+"self_attn.k_proj.weight", kvDim, hidden); err != nil {
					return nil, err
				}
				if l.vW, err = mustMatrix(ws, prefixes, p+"self_attn.v_proj.weight", kvDim, hidden); err != nil {
					return nil, err
				}
			}
			if l.oW, err = mustMatrix(ws, prefixes, p+"self_attn.o_proj.weight", hidden, qDim); err != nil {
				return nil, err
			}
			if l.qNorm, err = mustVector(ws, prefixes, p+"self_attn.q_norm.weight", qDim); err != nil {
				return nil, err
			}
			if l.kNorm, err = mustVector(ws, prefixes, p+"self_attn.k_norm.weight", kvDim); err != nil {
				return nil, err
			}
			if l.attnOutNorm, err = mustVector(ws, prefixes, p+"post_attention_layernorm.weight", hidden); err != nil {
				return nil, err
			}
			if l.ffnOutNorm, err = mustVector(ws, prefixes, p+"post_feedforward_layernorm.weight", hidden); err != nil {
				return nil, err
			}
			if _, _, fused := pickTensor(ws, prefixes, p+"mlp.gate_up_proj.weight"); fused {
				gateUp, err := mustMatrix(ws, prefixes, p+"mlp.gate_up_proj.weight", 2*inter, hidden)
				if err != nil {
					return nil, err
				}
				l.gateW = sliceTensorRows(gateUp, 0, inter)
				l.upW = sliceTensorRows(gateUp, inter, inter)
			} else {
				if l.gateW, err = mustMatrix(ws, prefixes, p+"mlp.gate_proj.weight", inter, hidden); err != nil {
					return nil, err
				}
				if l.upW, err = mustMatrix(ws, prefixes, p+"mlp.up_proj.weight", inter, hidden); err != nil {
					return nil, err
				}
			}
			if l.downW, err = mustMatrix(ws, prefixes, p+"mlp.down_proj.weight", hidden, inter); err != nil {
				return nil, err
			}
		} else {
			if l.inputNorm, err = mustVector(ws, prefixes, p+"input_layernorm.weight", hidden); err != nil {
				return nil, err
			}
			if cfg.ModelType == "muse_glimmer" {
				// Muse Glimmer: post-attention norm (before the residual add),
				// pre-FFN norm (used as postAttnNorm below), and post-FFN norm.
				if l.attnOutNorm, err = mustVector(ws, prefixes, p+"post_attention_layernorm.weight", hidden); err != nil {
					return nil, err
				}
				if l.postAttnNorm, err = mustVector(ws, prefixes, p+"pre_feedforward_layernorm.weight", hidden); err != nil {
					return nil, err
				}
				if l.ffnOutNorm, err = mustVector(ws, prefixes, p+"post_feedforward_layernorm.weight", hidden); err != nil {
					return nil, err
				}
			} else if l.postAttnNorm, err = mustVector(ws, prefixes, p+"post_attention_layernorm.weight", hidden); err != nil {
				return nil, err
			}
			if cfg.ModelType == "phi3" {
				// Phi-3/3.5/Phi-4 checkpoints usually fuse QKV and gate/up
				// projections into single matrices (HF safetensors and GGUF).
				// Expose contiguous row views so the rest of the dense forward
				// path stays unchanged. Some converted checkpoints keep separate
				// projections; accept those too.
				if _, _, fused := pickTensor(ws, prefixes, p+"self_attn.qkv_proj.weight"); fused {
					qkv, err := mustMatrix(ws, prefixes, p+"self_attn.qkv_proj.weight", qDim+2*kvDim, hidden)
					if err != nil {
						return nil, err
					}
					l.qW = sliceTensorRows(qkv, 0, qDim)
					l.kW = sliceTensorRows(qkv, qDim, kvDim)
					l.vW = sliceTensorRows(qkv, qDim+kvDim, kvDim)
				} else {
					if l.qW, err = mustMatrix(ws, prefixes, p+"self_attn.q_proj.weight", qDim, hidden); err != nil {
						return nil, err
					}
					if l.kW, err = mustMatrix(ws, prefixes, p+"self_attn.k_proj.weight", kvDim, hidden); err != nil {
						return nil, err
					}
					if l.vW, err = mustMatrix(ws, prefixes, p+"self_attn.v_proj.weight", kvDim, hidden); err != nil {
						return nil, err
					}
				}
				if l.oW, err = mustMatrix(ws, prefixes, p+"self_attn.o_proj.weight", hidden, qDim); err != nil {
					return nil, err
				}
				if _, _, fused := pickTensor(ws, prefixes, p+"mlp.gate_up_proj.weight"); fused {
					gateUp, err := mustMatrix(ws, prefixes, p+"mlp.gate_up_proj.weight", 2*inter, hidden)
					if err != nil {
						return nil, err
					}
					l.gateW = sliceTensorRows(gateUp, 0, inter)
					l.upW = sliceTensorRows(gateUp, inter, inter)
				} else {
					if l.gateW, err = mustMatrix(ws, prefixes, p+"mlp.gate_proj.weight", inter, hidden); err != nil {
						return nil, err
					}
					if l.upW, err = mustMatrix(ws, prefixes, p+"mlp.up_proj.weight", inter, hidden); err != nil {
						return nil, err
					}
				}
				if l.downW, err = mustMatrix(ws, prefixes, p+"mlp.down_proj.weight", hidden, inter); err != nil {
					return nil, err
				}
			} else {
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
				if cfg.AttentionBias {
					if l.qB, err = optionalVector(ws, prefixes, p+"self_attn.q_proj.bias", qDim); err != nil {
						return nil, err
					}
					if l.kB, err = optionalVector(ws, prefixes, p+"self_attn.k_proj.bias", kvDim); err != nil {
						return nil, err
					}
					if l.vB, err = optionalVector(ws, prefixes, p+"self_attn.v_proj.bias", kvDim); err != nil {
						return nil, err
					}
				}
				if m.qkNorm {
					if m.qkNormFullWidth {
						if l.qNorm, err = mustVector(ws, prefixes, p+"self_attn.q_norm.weight", qDim); err != nil {
							return nil, err
						}
						if l.kNorm, err = mustVector(ws, prefixes, p+"self_attn.k_norm.weight", kvDim); err != nil {
							return nil, err
						}
					} else if cfg.ModelType == "muse_glimmer" {
						// Safetensors checkpoints have weightless QK RMSNorm plus
						// a Q scale factor; GGUF conversions synthesize q_norm/k_norm
						// weights with the factor folded in.
						if qt, qname, ok := pickTensor(ws, prefixes, p+"self_attn.q_norm.weight"); ok {
							if err := checkVector(qt, qname, headDim); err != nil {
								return nil, err
							}
							if l.qNorm, err = toFloat32Vec(qt, qname); err != nil {
								return nil, err
							}
							if l.kNorm, err = mustVector(ws, prefixes, p+"self_attn.k_norm.weight", headDim); err != nil {
								return nil, err
							}
						} else {
							scale := float32(cfg.QKScaleFactor)
							if scale == 0 {
								scale = 1
							}
							l.qNorm = make([]float32, headDim)
							l.kNorm = make([]float32, headDim)
							for d := 0; d < headDim; d++ {
								l.qNorm[d] = scale
								l.kNorm[d] = 1
							}
						}
					} else {
						if l.qNorm, err = mustVector(ws, prefixes, p+"self_attn.q_norm.weight", headDim); err != nil {
							return nil, err
						}
						if l.kNorm, err = mustVector(ws, prefixes, p+"self_attn.k_norm.weight", headDim); err != nil {
							return nil, err
						}
					}
				}
				if cfg.ModelType == "muse_glimmer" {
					if l.attnGateW, err = mustMatrix(ws, prefixes, p+"self_attn.gate_proj.weight", qDim, hidden); err != nil {
						return nil, err
					}
				}
				// Qwen3-MoE / MiniMax-M2 layers replace the dense MLP with a
				// sparse expert block. Some converted checkpoints keep dense
				// MLP tensors on selected layers (mlp_only_layers /
				// decoder_sparse_step); those fall through to the dense loader.
				if layerUsesMoE(cfg, i) {
					routerSuffixes := []string{p + "mlp.gate.weight", p + "block_sparse_moe.gate.weight"}
					if _, _, ok := pickTensor(ws, prefixes, routerSuffixes...); ok {
						l.isMoE = true
						if l.routerW, err = mustMatrixAny(ws, prefixes, routerSuffixes, cfg.NumExperts, hidden); err != nil {
							return nil, err
						}
						if cfg.ModelType == "minimax_m2" {
							if l.routerBias, err = optionalVectorAny(ws, prefixes, []string{
								p + "mlp.e_score_correction_bias",
								p + "block_sparse_moe.e_score_correction_bias",
							}, cfg.NumExperts); err != nil {
								return nil, err
							}
						}
						l.experts = make([]moeExpert, cfg.NumExperts)
						for e := 0; e < cfg.NumExperts; e++ {
							ex := &l.experts[e]
							if ex.gateW, err = mustMatrixAny(ws, prefixes, []string{
								fmt.Sprintf("%smlp.experts.%d.gate_proj.weight", p, e),
								fmt.Sprintf("%smlp.experts.%d.w1.weight", p, e),
								fmt.Sprintf("%sblock_sparse_moe.experts.%d.w1.weight", p, e),
							}, m.moeInter, hidden); err != nil {
								return nil, err
							}
							if ex.upW, err = mustMatrixAny(ws, prefixes, []string{
								fmt.Sprintf("%smlp.experts.%d.up_proj.weight", p, e),
								fmt.Sprintf("%smlp.experts.%d.w3.weight", p, e),
								fmt.Sprintf("%sblock_sparse_moe.experts.%d.w3.weight", p, e),
							}, m.moeInter, hidden); err != nil {
								return nil, err
							}
							if ex.downW, err = mustMatrixAny(ws, prefixes, []string{
								fmt.Sprintf("%smlp.experts.%d.down_proj.weight", p, e),
								fmt.Sprintf("%smlp.experts.%d.w2.weight", p, e),
								fmt.Sprintf("%sblock_sparse_moe.experts.%d.w2.weight", p, e),
							}, hidden, m.moeInter); err != nil {
								return nil, err
							}
						}
					}
				}
				if !l.isMoE {
					if l.gateW, err = mustMatrix(ws, prefixes, p+"mlp.gate_proj.weight", inter, hidden); err != nil {
						return nil, err
					}
					if l.upW, err = mustMatrix(ws, prefixes, p+"mlp.up_proj.weight", inter, hidden); err != nil {
						return nil, err
					}
					if l.downW, err = mustMatrix(ws, prefixes, p+"mlp.down_proj.weight", hidden, inter); err != nil {
						return nil, err
					}
				}
			}
		}
		if cfg.UseRopeLayers != nil && i < len(cfg.UseRopeLayers) && !cfg.UseRopeLayers[i] {
			l.noRope = true
		}
		if cfg.UseSlidingLayers != nil && i < len(cfg.UseSlidingLayers) && cfg.UseSlidingLayers[i] {
			l.isSliding = true
			l.window = cfg.SlidingWindow
		}
		switch cfg.ModelType {
		case "qwen3", "qwen3_moe":
			if cfg.UseSlidingWindow && cfg.SlidingWindow > 0 && i >= cfg.MaxWindowLayers {
				l.isSliding = true
				l.window = cfg.SlidingWindow
			}
		case "phi3", "mistral":
			// Sliding-window attention applies to every layer when configured.
			if cfg.UseSlidingWindow && cfg.SlidingWindow > 0 {
				l.isSliding = true
				l.window = cfg.SlidingWindow
			}
		}
	}
	// Nanbeige loops reuse the same physical layer weights across logical
	// decoder steps; each logical step gets its own KV cache slot.
	if m.loops > 1 {
		phys := len(m.layers)
		logical := make([]denseLayer, 0, phys*m.loops)
		for loop := 0; loop < m.loops; loop++ {
			logical = append(logical, m.layers...)
		}
		m.layers = logical
	}
	return m, nil
}

// sliceTensorRows returns a contiguous row slice [startRow, startRow+rows) of
// a 2D tensor without copying the underlying data.
func sliceTensorRows(t *tensor, startRow, rows int) *tensor {
	cols := t.shape[1]
	if t.rowOrder != nil {
		// Materialize the requested logical rows contiguously.
		nt, err := materializeTensorRows(t, startRow, rows)
		if err != nil {
			panic(err)
		}
		return nt
	}
	nt := &tensor{dtype: t.dtype, shape: []int{rows, cols}}
	if t.dtype.quantized() {
		rowBytes := t.dtype.rowBytes(cols)
		nt.raw = t.raw[startRow*rowBytes : (startRow+rows)*rowBytes]
		return nt
	}
	off := startRow * cols
	n := rows * cols
	elemSize := t.dtype.size()
	nt.raw = t.raw[off*elemSize : (off+n)*elemSize]
	if t.f32 != nil {
		nt.f32 = t.f32[off : off+n]
	}
	if t.u16 != nil {
		nt.u16 = t.u16[off : off+n]
	}
	return nt
}

func (m *denseModel) ropeForSeqLen(seqLen int) ([]float64, float32) {
	if m.ropeInvLong != nil && m.ropeSwitchAtPos > 0 && seqLen > m.ropeSwitchAtPos {
		return m.ropeInvLong, m.ropeAttnScaleLong
	}
	return m.ropeInv, m.ropeAttnScale
}

// ropeSwitchAt reports the sequence length at which LongRoPE switches to its
// long-context frequencies (0 if the model does not use LongRoPE).
func (m *denseModel) ropeSwitchAt() int { return m.ropeSwitchAtPos }

func (m *denseModel) vocabSize() int   { return m.vocab }
func (m *denseModel) maxPosition() int { return m.maxPos }

func (m *denseModel) newRunState(cacheLen int) (generationState, error) {
	st := newBaseRunState(cacheLen, m.hidden, m.scratchInter, m.qDim, m.kvDim, len(m.layers))
	if m.moe {
		st.moe.init(1, m.numExperts, m.topK, m.moeInter, m.hidden)
	}
	return st, nil
}

func (m *denseModel) forwardToken(tokenID, pos int, st generationState) error {
	s := st.(*runState)
	if err := s.ensureKV(pos); err != nil {
		return err
	}
	inv, scale := m.ropeForSeqLen(pos + 1)
	m.forwardTokenCPU(tokenID, pos, s, inv, scale)
	return nil
}

func (m *denseModel) forwardTokens(tokens []int, startPos int, st generationState) error {
	s := st.(*runState)
	if len(tokens) == 0 {
		return nil
	}
	inv, scale := m.ropeForSeqLen(startPos + len(tokens))
	if len(tokens) == 1 {
		if err := s.ensureKV(startPos); err != nil {
			return err
		}
		m.forwardTokenCPU(tokens[0], startPos, s, inv, scale)
		return nil
	}
	for off := 0; off < len(tokens); off += cpuPrefillChunk {
		end := off + cpuPrefillChunk
		if end > len(tokens) {
			end = len(tokens)
		}
		if err := m.prefillChunkCPU(tokens[off:end], startPos+off, s, inv, scale); err != nil {
			return err
		}
	}
	return nil
}

// prefillChunkCPU processes up to cpuPrefillChunk prompt tokens together,
// reusing each weight row across all tokens in the chunk.
func (m *denseModel) prefillChunkCPU(tokens []int, startPos int, st *runState, inv []float64, attnScale float32) error {
	C := len(tokens)
	if C == 0 {
		return nil
	}
	if err := st.ensureKV(startPos + C - 1); err != nil {
		return err
	}
	p := st.ensurePrefill(m.hidden, m.scratchInter, m.qDim, m.kvDim)
	if m.moe {
		p.moe.init(C, m.numExperts, m.topK, m.moeInter, m.hidden)
	}
	hC := m.hidden * C
	qC := m.qDim * C
	interC := m.inter * C
	kvC := m.kvDim * C
	for c, tok := range tokens {
		m.embed.copyRowTo(tok, p.x[c*m.hidden:(c+1)*m.hidden], m.embedScale)
	}
	if m.embedNorm {
		for c := 0; c < C; c++ {
			x := p.x[c*m.hidden : (c+1)*m.hidden]
			rmsNorm(x, nil, x, m.normEps, false)
		}
	}
	for li := range m.layers {
		l := &m.layers[li]
		if m.loops > 1 && !m.skipLoopFinalNorm && li > 0 && li%m.physLayers == 0 {
			rmsNormRows(p.x[:hC], m.norm, p.x[:hC], C, m.hidden, m.normEps, false)
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		if m.olmo2 {
			// OLMo 2: Q/K full-width norm, post-attention/FFN norms.
			matmulCPU(l.qW, p.x[:hC], nil, p.q[:qC], m.qDim, m.hidden, C)
			rmsNormRows(p.q[:qC], l.qNorm, p.q[:qC], C, m.qDim, m.normEps, false)
			if !l.noRope {
				for c := 0; c < C; c++ {
					applyRoPEHeads(p.q[c*m.qDim:(c+1)*m.qDim], m.numHeads, m.headDim, m.ropeDim, startPos+c, inv, attnScale)
				}
			}
			matmulCPU(l.kW, p.x[:hC], nil, p.kTmp[:kvC], m.kvDim, m.hidden, C)
			rmsNormRows(p.kTmp[:kvC], l.kNorm, p.kTmp[:kvC], C, m.kvDim, m.normEps, false)
			if !l.noRope {
				for c := 0; c < C; c++ {
					applyRoPEHeads(p.kTmp[c*m.kvDim:(c+1)*m.kvDim], m.numKV, m.headDim, m.ropeDim, startPos+c, inv, attnScale)
				}
			}
			matmulCPU(l.vW, p.x[:hC], nil, p.vTmp[:kvC], m.kvDim, m.hidden, C)
			for c := 0; c < C; c++ {
				copy(st.kCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.kTmp[c*m.kvDim:(c+1)*m.kvDim])
				copy(st.vCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.vTmp[c*m.kvDim:(c+1)*m.kvDim])
			}
			attentionChunkCPU(p.q[:qC], p.attn[:qC], st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, 0, st.scores)
			matmulCPU(l.oW, p.attn[:qC], nil, p.tmp[:hC], m.hidden, m.qDim, C)
			rmsNormRows(p.tmp[:hC], l.attnOutNorm, p.tmp[:hC], C, m.hidden, m.normEps, false)
			addInPlace(p.x[:hC], p.tmp[:hC])
			matmulCPU(l.gateW, p.x[:hC], nil, p.gate[:interC], m.inter, m.hidden, C)
			matmulCPU(l.upW, p.x[:hC], nil, p.up[:interC], m.inter, m.hidden, C)
			applyActivation(p.gate[:interC], m.act)
			mulInPlace(p.gate[:interC], p.gate[:interC], p.up[:interC])
			matmulCPU(l.downW, p.gate[:interC], nil, p.tmp[:hC], m.hidden, m.inter, C)
			rmsNormRows(p.tmp[:hC], l.ffnOutNorm, p.tmp[:hC], C, m.hidden, m.normEps, false)
			addInPlace(p.x[:hC], p.tmp[:hC])
			continue
		}
		rmsNormRows(p.x[:hC], l.inputNorm, p.xn[:hC], C, m.hidden, m.normEps, m.centeredNorms)
		matmulCPU(l.qW, p.xn[:hC], l.qB, p.q[:qC], m.qDim, m.hidden, C)
		if m.qkNorm {
			if m.qkNormFullWidth {
				rmsNormRows(p.q[:qC], l.qNorm, p.q[:qC], C, m.qDim, m.normEps, false)
			} else {
				rmsNormHeadsRows(p.q[:qC], l.qNorm, m.numHeads, m.headDim, C, m.normEps, false)
			}
		}
		if !l.noRope {
			for c := 0; c < C; c++ {
				applyRoPEHeads(p.q[c*m.qDim:(c+1)*m.qDim], m.numHeads, m.headDim, m.ropeDim, startPos+c, inv, attnScale)
			}
		}
		matmulCPU(l.kW, p.xn[:hC], l.kB, p.kTmp[:kvC], m.kvDim, m.hidden, C)
		if m.qkNorm {
			if m.qkNormFullWidth {
				rmsNormRows(p.kTmp[:kvC], l.kNorm, p.kTmp[:kvC], C, m.kvDim, m.normEps, false)
			} else {
				rmsNormHeadsRows(p.kTmp[:kvC], l.kNorm, m.numKV, m.headDim, C, m.normEps, false)
			}
		}
		if !l.noRope {
			for c := 0; c < C; c++ {
				applyRoPEHeads(p.kTmp[c*m.kvDim:(c+1)*m.kvDim], m.numKV, m.headDim, m.ropeDim, startPos+c, inv, attnScale)
			}
		}
		matmulCPU(l.vW, p.xn[:hC], l.vB, p.vTmp[:kvC], m.kvDim, m.hidden, C)
		for c := 0; c < C; c++ {
			copy(st.kCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.kTmp[c*m.kvDim:(c+1)*m.kvDim])
			copy(st.vCache[li][(startPos+c)*m.kvDim:(startPos+c+1)*m.kvDim], p.vTmp[c*m.kvDim:(c+1)*m.kvDim])
		}
		attentionChunkCPU(p.q[:qC], p.attn[:qC], st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, startPos, C, window, m.attnScale, 0, st.scores)
		if l.attnGateW != nil {
			matmulCPU(l.attnGateW, p.xn[:hC], nil, p.q[:qC], m.qDim, m.hidden, C)
			sigmoidInPlace(p.q[:qC])
			mulInPlace(p.attn[:qC], p.attn[:qC], p.q[:qC])
		}
		matmulCPU(l.oW, p.attn[:qC], nil, p.tmp[:hC], m.hidden, m.qDim, C)
		if m.attnOutNorm {
			rmsNormRows(p.tmp[:hC], l.attnOutNorm, p.tmp[:hC], C, m.hidden, m.postNormEps, m.centeredNorms)
		}
		addScaledInPlace(p.x[:hC], p.tmp[:hC], m.residualMultiplier)
		rmsNormRows(p.x[:hC], l.postAttnNorm, p.xn[:hC], C, m.hidden, m.normEps, m.centeredNorms)
		if l.isMoE {
			moeOut := m.moeMLPBatchCPU(p.xn[:hC], C, l, &p.moe)
			addScaledInPlace(p.x[:hC], moeOut, m.residualMultiplier)
			continue
		}
		matmulCPU(l.gateW, p.xn[:hC], nil, p.gate[:interC], m.inter, m.hidden, C)
		matmulCPU(l.upW, p.xn[:hC], nil, p.up[:interC], m.inter, m.hidden, C)
		applyActivation(p.gate[:interC], m.act)
		mulInPlace(p.gate[:interC], p.gate[:interC], p.up[:interC])
		matmulCPU(l.downW, p.gate[:interC], nil, p.tmp[:hC], m.hidden, m.inter, C)
		if m.ffnOutNorm {
			rmsNormRows(p.tmp[:hC], l.ffnOutNorm, p.tmp[:hC], C, m.hidden, m.postNormEps, m.centeredNorms)
		}
		addScaledInPlace(p.x[:hC], p.tmp[:hC], m.residualMultiplier)
	}
	rmsNormRows(p.x[:hC], m.norm, p.x[:hC], C, m.hidden, m.normEps, false)
	copy(st.x, p.x[(C-1)*m.hidden:C*m.hidden])
	return nil
}

func (m *denseModel) forwardTokenCPU(tokenID, pos int, st *runState, inv []float64, attnScale float32) {
	m.embed.copyRowTo(tokenID, st.x, m.embedScale)
	if m.embedNorm {
		rmsNorm(st.x, nil, st.x, m.normEps, false)
	}
	for li := range m.layers {
		l := &m.layers[li]
		if m.loops > 1 && !m.skipLoopFinalNorm && li > 0 && li%m.physLayers == 0 {
			rmsNorm(st.x, m.norm, st.x, m.normEps, false)
		}
		window := 0
		if l.isSliding {
			window = l.window
		}
		if m.olmo2 {
			l.qW.matvec(st.x, st.q)
			rmsNorm(st.q, l.qNorm, st.q, m.normEps, false)
			if !l.noRope {
				applyRoPEHeads(st.q, m.numHeads, m.headDim, m.ropeDim, pos, inv, attnScale)
			}
			kSlice := st.kCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
			l.kW.matvec(st.x, kSlice)
			rmsNorm(kSlice, l.kNorm, kSlice, m.normEps, false)
			if !l.noRope {
				applyRoPEHeads(kSlice, m.numKV, m.headDim, m.ropeDim, pos, inv, attnScale)
			}
			vSlice := st.vCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
			l.vW.matvec(st.x, vSlice)
			attentionDecode(st.q, st.attn, st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, pos, window, m.attnScale, 0, st.scores)
			l.oW.matvec(st.attn, st.xn)
			rmsNorm(st.xn, l.attnOutNorm, st.xn, m.normEps, false)
			addInPlace(st.x, st.xn)
			l.gateW.matvec(st.x, st.gate)
			l.upW.matvec(st.x, st.up)
			applyActivation(st.gate, m.act)
			mulInPlace(st.gate, st.gate, st.up)
			l.downW.matvec(st.gate, st.xn)
			rmsNorm(st.xn, l.ffnOutNorm, st.xn, m.normEps, false)
			addInPlace(st.x, st.xn)
			continue
		}
		rmsNorm(st.x, l.inputNorm, st.xn, m.normEps, m.centeredNorms)

		// Queries.
		l.qW.matvec(st.xn, st.q)
		addBias(st.q, l.qB)
		if m.qkNorm {
			if m.qkNormFullWidth {
				rmsNorm(st.q, l.qNorm, st.q, m.normEps, false)
			} else {
				rmsNormHeads(st.q, l.qNorm, m.numHeads, m.headDim, m.normEps, false)
			}
		}
		if !l.noRope {
			applyRoPEHeads(st.q, m.numHeads, m.headDim, m.ropeDim, pos, inv, attnScale)
		}

		// Keys and values are written directly into the KV cache.
		kSlice := st.kCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
		l.kW.matvec(st.xn, kSlice)
		addBias(kSlice, l.kB)
		if m.qkNorm {
			if m.qkNormFullWidth {
				rmsNorm(kSlice, l.kNorm, kSlice, m.normEps, false)
			} else {
				rmsNormHeads(kSlice, l.kNorm, m.numKV, m.headDim, m.normEps, false)
			}
		}
		if !l.noRope {
			applyRoPEHeads(kSlice, m.numKV, m.headDim, m.ropeDim, pos, inv, attnScale)
		}

		vSlice := st.vCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
		l.vW.matvec(st.xn, vSlice)
		addBias(vSlice, l.vB)

		attentionDecode(st.q, st.attn, st.kCache[li], st.vCache[li], m.numHeads, m.numKV, m.headDim, pos, window, m.attnScale, 0, st.scores)
		if l.attnGateW != nil {
			l.attnGateW.matvec(st.xn, st.q)
			sigmoidInPlace(st.q[:m.qDim])
			mulInPlace(st.attn, st.attn, st.q)
		}
		l.oW.matvec(st.attn, st.xn)
		if m.attnOutNorm {
			rmsNorm(st.xn, l.attnOutNorm, st.xn, m.postNormEps, m.centeredNorms)
		}
		addScaledInPlace(st.x, st.xn, m.residualMultiplier)

		// MLP (SwiGLU / GeGLU) or sparse MoE block.
		rmsNorm(st.x, l.postAttnNorm, st.xn, m.normEps, m.centeredNorms)
		if l.isMoE {
			moeOut := m.moeMLPBatchCPU(st.xn, 1, l, &st.moe)
			addScaledInPlace(st.x, moeOut, m.residualMultiplier)
			continue
		}
		l.gateW.matvec(st.xn, st.gate)
		l.upW.matvec(st.xn, st.up)
		applyActivation(st.gate, m.act)
		mulInPlace(st.gate, st.gate, st.up)
		l.downW.matvec(st.gate, st.xn)
		if m.ffnOutNorm {
			rmsNorm(st.xn, l.ffnOutNorm, st.xn, m.postNormEps, m.centeredNorms)
		}
		addScaledInPlace(st.x, st.xn, m.residualMultiplier)
	}
	rmsNorm(st.x, m.norm, st.x, m.normEps, false)
}

func (m *denseModel) logits(st generationState, out []float32) error {
	m.logitsCPU(st.(*runState), out)
	return nil
}

func (m *denseModel) close() error { return nil }

func (m *denseModel) logitsCPU(st *runState, out []float32) {
	if m.lmHead != nil {
		m.lmHead.matvec(st.x, out)
	} else {
		// Tied embeddings: the embedding matrix [vocab, hidden] is the lm_head.
		m.embed.matvec(st.x, out)
	}
	if m.logitsScaling != 0 && m.logitsScaling != 1 {
		scaleInPlace(out, 1/m.logitsScaling)
	}
	if m.logitsMultiplier != 0 && m.logitsMultiplier != 1 {
		scaleInPlace(out, m.logitsMultiplier)
	}
	if m.finalSoftcap > 0 {
		cap := m.finalSoftcap
		for i := range out {
			out[i] = cap * float32(math.Tanh(float64(out[i]/cap)))
		}
	}
}

// materializeTensorRows copies logical rows [startRow, startRow+rows) of a
// possibly row-permuted tensor into a new contiguous tensor.
func materializeTensorRows(t *tensor, startRow, rows int) (*tensor, error) {
	cols := t.shape[1]
	nt := &tensor{dtype: t.dtype, shape: []int{rows, cols}}
	if t.dtype.quantized() {
		rb := t.dtype.rowBytes(cols)
		nt.raw = make([]byte, rows*rb)
		for r := 0; r < rows; r++ {
			src := t.rowIndex(startRow + r)
			copy(nt.raw[r*rb:(r+1)*rb], t.raw[src*rb:(src+1)*rb])
		}
		return nt, nil
	}
	elemSize := t.dtype.size()
	nt.raw = make([]byte, rows*cols*elemSize)
	for r := 0; r < rows; r++ {
		src := t.rowIndex(startRow + r)
		soff := src * cols * elemSize
		copy(nt.raw[r*cols*elemSize:(r+1)*cols*elemSize], t.raw[soff:soff+cols*elemSize])
	}
	return nt, nil
}
