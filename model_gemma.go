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
	act          string
}

func newGemmaModel(cfg *modelConfig, ws *weightStore) (*gemmaModel, error) {
	m := &gemmaModel{cfg: cfg, isGemma3: cfg.ModelType == "gemma3"}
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

func (m *gemmaModel) newRunState(cacheLen int) *runState {
	return newBaseRunState(cacheLen, m.hidden, m.inter, m.qDim, m.kvDim, len(m.layers))
}

func (m *gemmaModel) forwardToken(tokenID, pos int, st *runState) {
	st.ensureKV(pos)
	m.embed.copyRowTo(tokenID, st.x, m.embedScale)
	for li := range m.layers {
		l := &m.layers[li]

		// --- Attention block ---
		copy(st.residual, st.x)
		rmsNorm(st.x, l.inputNorm, st.xn, m.normEps, true)

		inv, ropeScale := m.globalInv, m.globalRopeScale
		if l.useLocalRope {
			inv, ropeScale = m.localInv, m.localRopeScale
		}

		l.qW.matvec(st.xn, st.q)
		if m.isGemma3 {
			rmsNormHeads(st.q, l.qNorm, m.numHeads, m.headDim, m.normEps, true)
		}
		applyRoPEHeads(st.q, m.numHeads, m.headDim, m.ropeDim, pos, inv, ropeScale)

		kSlice := st.kCache[li][pos*m.kvDim : (pos+1)*m.kvDim]
		l.kW.matvec(st.xn, kSlice)
		if m.isGemma3 {
			rmsNormHeads(kSlice, l.kNorm, m.numKV, m.headDim, m.normEps, true)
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
		rmsNorm(st.tmp, l.postAttnNorm, st.tmp, m.normEps, true)
		copy(st.x, st.residual)
		addInPlace(st.x, st.tmp)

		// --- MLP block ---
		copy(st.residual, st.x)
		rmsNorm(st.x, l.preFFNorm, st.xn, m.normEps, true)
		l.gateW.matvec(st.xn, st.gate)
		l.upW.matvec(st.xn, st.up)
		applyActivation(st.gate, m.act)
		mulInPlace(st.gate, st.gate, st.up)
		l.downW.matvec(st.gate, st.tmp)
		rmsNorm(st.tmp, l.postFFNorm, st.tmp, m.normEps, true)
		copy(st.x, st.residual)
		addInPlace(st.x, st.tmp)
	}
	rmsNorm(st.x, m.norm, st.x, m.normEps, true)
}

func (m *gemmaModel) logits(st *runState, out []float32) {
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
