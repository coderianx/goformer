package goformer

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// intOrSlice unmarshals a JSON value that may be a single integer, an array of
// integers, or null.
type intOrSlice []int

func (s *intOrSlice) UnmarshalJSON(b []byte) error {
	t := strings.TrimSpace(string(b))
	if t == "" || t == "null" {
		*s = nil
		return nil
	}
	var one int
	if err := json.Unmarshal(b, &one); err == nil {
		*s = []int{one}
		return nil
	}
	var many []int
	if err := json.Unmarshal(b, &many); err != nil {
		return err
	}
	*s = many
	return nil
}

type ropeScaling struct {
	Type                string
	Factor              float64
	OriginalMaxPosition int
	OriginalExplicit    bool
	ShortFactor         []float64
	LongFactor          []float64
	FreqFactors         []float64 // GGUF rope_freqs.weight frequency scale divisors
	LowFreqFactor       float64
	HighFreqFactor      float64
	BetaFast            float64
	BetaSlow            float64
	AttentionFactor     *float64
	Mscale              *float64
	MscaleAllDim        *float64
}

type rawRopeScaling struct {
	RopeType                      string    `json:"rope_type"`
	Type                          string    `json:"type"`
	Factor                        *float64  `json:"factor"`
	OriginalMaxPositionEmbeddings *int      `json:"original_max_position_embeddings"`
	LowFreqFactor                 *float64  `json:"low_freq_factor"`
	HighFreqFactor                *float64  `json:"high_freq_factor"`
	BetaFast                      *float64  `json:"beta_fast"`
	BetaSlow                      *float64  `json:"beta_slow"`
	ShortFactor                   []float64 `json:"short_factor"`
	LongFactor                    []float64 `json:"long_factor"`
	AttentionFactor               *float64  `json:"attention_factor"`
	Mscale                        *float64  `json:"mscale"`
	MscaleAllDim                  *float64  `json:"mscale_all_dim"`
}

func parseRopeScaling(raw json.RawMessage, maxPos int) (*ropeScaling, error) {
	if isJSONNull(raw) {
		return nil, nil
	}
	var rr rawRopeScaling
	if err := json.Unmarshal(raw, &rr); err != nil {
		return nil, fmt.Errorf("parse rope_scaling: %w", err)
	}
	typ := rr.RopeType
	if typ == "" {
		typ = rr.Type
	}
	if typ == "" || typ == "default" {
		return nil, nil
	}
	switch typ {
	case "linear", "llama3", "yarn":
		if rr.Factor == nil {
			return nil, fmt.Errorf("rope_scaling type %q requires a factor", typ)
		}
	case "longrope":
		if len(rr.ShortFactor) == 0 || len(rr.LongFactor) == 0 {
			return nil, fmt.Errorf("longrope rope_scaling requires short_factor and long_factor")
		}
	default:
		return nil, fmt.Errorf("unsupported rope_scaling type %q (supported: linear, llama3, yarn, longrope)", typ)
	}
	rs := &ropeScaling{
		Type:                typ,
		OriginalMaxPosition: maxPos,
		ShortFactor:         append([]float64(nil), rr.ShortFactor...),
		LongFactor:          append([]float64(nil), rr.LongFactor...),
		LowFreqFactor:       1.0,
		HighFreqFactor:      4.0,
		BetaFast:            32.0,
		BetaSlow:            1.0,
		AttentionFactor:     rr.AttentionFactor,
		Mscale:              rr.Mscale,
		MscaleAllDim:        rr.MscaleAllDim,
	}
	if rr.Factor != nil {
		rs.Factor = *rr.Factor
	}
	if rr.OriginalMaxPositionEmbeddings != nil {
		rs.OriginalMaxPosition = *rr.OriginalMaxPositionEmbeddings
		rs.OriginalExplicit = true
	}
	if rr.LowFreqFactor != nil {
		rs.LowFreqFactor = *rr.LowFreqFactor
	}
	if rr.HighFreqFactor != nil {
		rs.HighFreqFactor = *rr.HighFreqFactor
	}
	if rr.BetaFast != nil {
		rs.BetaFast = *rr.BetaFast
	}
	if rr.BetaSlow != nil {
		rs.BetaSlow = *rr.BetaSlow
	}
	return rs, nil
}

type rawRopeParams struct {
	RopeTheta           *float64 `json:"rope_theta"`
	PartialRotaryFactor *float64 `json:"partial_rotary_factor"`
	RopeType            string   `json:"rope_type"`
	Type                string   `json:"type"`
	Factor              *float64 `json:"factor"`
	OriginalMaxPosition *int     `json:"original_max_position_embeddings"`
	LowFreqFactor       *float64 `json:"low_freq_factor"`
	HighFreqFactor      *float64 `json:"high_freq_factor"`
	BetaFast            *float64 `json:"beta_fast"`
	BetaSlow            *float64 `json:"beta_slow"`
	AttentionFactor     *float64 `json:"attention_factor"`
	Mscale              *float64 `json:"mscale"`
	MscaleAllDim        *float64 `json:"mscale_all_dim"`
}

type rawModelConfig struct {
	Architectures         []string        `json:"architectures"`
	ModelType             string          `json:"model_type"`
	HiddenSize            int             `json:"hidden_size"`
	IntermediateSize      int             `json:"intermediate_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	NumKeyValueHeads      *int            `json:"num_key_value_heads"`
	HeadDim               *int            `json:"head_dim"`
	VocabSize             int             `json:"vocab_size"`
	MaxPositionEmbeddings *int            `json:"max_position_embeddings"`
	RMSNormEps            *float64        `json:"rms_norm_eps"`
	RopeTheta             *float64        `json:"rope_theta"`
	RopeScaling           json.RawMessage `json:"rope_scaling"`
	RopeLocalBaseFreq     *float64        `json:"rope_local_base_freq"`
	PartialRotaryFactor   *float64        `json:"partial_rotary_factor"`
	SlidingWindow         *int            `json:"sliding_window"`
	SlidingWindowPattern  *int            `json:"sliding_window_pattern"`
	UseSlidingWindow      *bool           `json:"use_sliding_window"`
	OriginalMaxPosition   *int            `json:"original_max_position_embeddings"`
	MaxWindowLayers       *int            `json:"max_window_layers"`
	TieWordEmbeddings     *bool           `json:"tie_word_embeddings"`
	AttentionBias         *bool           `json:"attention_bias"`
	HiddenAct             string          `json:"hidden_act"`
	HiddenActivation      string          `json:"hidden_activation"`
	AttnLogitSoftcapping  *float64        `json:"attn_logit_softcapping"`
	FinalLogitSoftcapping *float64        `json:"final_logit_softcapping"`
	QueryPreAttnScalar    *float64        `json:"query_pre_attn_scalar"`
	EmbeddingMultiplier   *float64        `json:"embedding_multiplier"`
	ResidualMultiplier    *float64        `json:"residual_multiplier"`
	AttentionMultiplier   *float64        `json:"attention_multiplier"`
	LogitsScaling         *float64        `json:"logits_scaling"`
	NoRopeLayers          []int           `json:"no_rope_layers"`
	MoeIntermediateSize   int             `json:"moe_intermediate_size"`
	NumExperts            int             `json:"num_experts"`
	NumLocalExperts       int             `json:"num_local_experts"`
	NumExpertsPerTok      int             `json:"num_experts_per_tok"`
	DecoderSparseStep     int             `json:"decoder_sparse_step"`
	MLPOnlyLayers         []int           `json:"mlp_only_layers"`
	NormTopKProb          *bool           `json:"norm_topk_prob"`
	ScoringFunc           string          `json:"scoring_func"`
	RotaryDim             *int            `json:"rotary_dim"`
	NumLoops              int             `json:"num_loops"`
	LoopLossWeights       []float64       `json:"loop_loss_weights"`
	SkipLoopFinalNorm     *bool           `json:"skip_loop_final_norm"`
	LayerTypes            []string        `json:"layer_types"`
	LayerRopeTheta        []float64       `json:"layer_rope_theta"`
	QKScaleFactor         *float64        `json:"qk_scale_factor"`
	OutputMultiplier      *float64        `json:"output_multiplier"`
	PostNormEps           *float64        `json:"post_norm_eps"`
	RopeParameters        *rawRopeParams  `json:"rope_parameters"`
	BosTokenID            intOrSlice      `json:"bos_token_id"`
	EosTokenID            intOrSlice      `json:"eos_token_id"`
	PadTokenID            intOrSlice      `json:"pad_token_id"`
	TextConfig            *rawModelConfig `json:"text_config"`
}

// modelConfig is the normalized configuration shared by all supported
// architectures.
type modelConfig struct {
	Architecture         string
	ModelType            string // registered family name (qwen2, llama, ..., olmo2, granite, smollm3)
	HiddenSize           int
	IntermediateSize     int
	NumLayers            int
	NumHeads             int
	NumKVHeads           int
	HeadDim              int
	VocabSize            int
	MaxPosition          int
	RMSNormEps           float64
	RopeTheta            float64
	RopeScaling          *ropeScaling
	RopeLocalBaseFreq    float64
	PartialRotaryFactor  float64
	SlidingWindow        int
	SlidingWindowPattern int
	UseSlidingWindow     bool
	MaxWindowLayers      int
	TieWordEmbeddings    bool
	AttentionBias        bool
	HiddenAct            string
	AttnLogitSoftcap     float64
	FinalLogitSoftcap    float64
	QueryPreAttnScalar   float64
	EmbeddingMultiplier  float64
	ResidualMultiplier   float64
	AttentionMultiplier  float64 // Granite attention score scale; 0 = default 1/sqrt(head_dim)
	LogitsScaling        float64
	UseRopeLayers        []bool // per-layer RoPE enable flags (SmolLM3 no_rope_layers); nil = all layers
	NormStoredWithOne    bool   // GGUF Gemma norms already have +1 baked into the weight
	MoeIntermediateSize  int    // per-expert intermediate size (Qwen3-MoE / MiniMax-M2)
	NumExperts           int    // routed experts per MoE layer
	NumExpertsPerTok     int    // active experts per token
	DecoderSparseStep    int    // MoE layer frequency (1 = every layer)
	MLPOnlyLayers        []int  // layer indices that use the dense MLP instead of MoE
	NormTopKProb         bool   // normalize selected expert weights to sum to 1
	MoeRouting           string // "softmax" (Qwen3-MoE) or "sigmoid_bias" (MiniMax-M2)
	NumLoops             int    // logical transformer loops sharing physical weights (Nanbeige)
	SkipLoopFinalNorm    bool   // skip the norm between Nanbeige loops
	UseSlidingLayers     []bool // explicit per-layer sliding-attention flags (Muse Glimmer)
	QKNormFullWidth      bool   // Q/K RMSNorm covers the whole projection (OLMo 2, MiniMax-M2)
	QKScaleFactor        float64
	CenteredNorms        bool // layer norms store (weight-1) and apply (1+weight) (Muse Glimmer safetensors)
	PostNormEps          float64
	LogitsMultiplier     float64
	EosTokenIDs          []int
	BosTokenIDs          []int
	PadTokenIDs          []int
}

func parseModelConfig(data []byte) (*modelConfig, error) {
	var top rawModelConfig
	if err := json.Unmarshal(data, &top); err != nil {
		return nil, fmt.Errorf("parse config.json: %w", err)
	}
	raw := top
	if top.TextConfig != nil {
		// Multimodal configs (e.g. Gemma 3 4B+): the language model settings
		// live under text_config, while architectures and token IDs are on the
		// top-level config.
		raw = *top.TextConfig
		raw.Architectures = top.Architectures
		if raw.ModelType == "" {
			raw.ModelType = top.ModelType
		}
		if len(raw.EosTokenID) == 0 {
			raw.EosTokenID = top.EosTokenID
		}
		if len(raw.BosTokenID) == 0 {
			raw.BosTokenID = top.BosTokenID
		}
		if len(raw.PadTokenID) == 0 {
			raw.PadTokenID = top.PadTokenID
		}
		if raw.TieWordEmbeddings == nil {
			raw.TieWordEmbeddings = top.TieWordEmbeddings
		}
	}

	arch := ""
	if len(raw.Architectures) > 0 {
		arch = raw.Architectures[0]
	}
	family := ""
	switch arch {
	case "Qwen2ForCausalLM":
		family = "qwen2"
	case "LlamaForCausalLM":
		family = "llama"
	case "Qwen3ForCausalLM":
		family = "qwen3"
	case "Qwen3MoeForCausalLM":
		family = "qwen3_moe"
	case "NanbeigeForCausalLM":
		family = "nanbeige"
	case "MiniMaxM2ForCausalLM":
		family = "minimax_m2"
	case "MuseGlimmerForConditionalGeneration":
		family = "muse_glimmer"
	case "Gemma2ForCausalLM":
		family = "gemma2"
	case "Gemma3ForCausalLM", "Gemma3ForConditionalGeneration":
		family = "gemma3"
	case "MistralForCausalLM":
		family = "mistral"
	case "Phi3ForCausalLM":
		family = "phi3"
	case "Olmo2ForCausalLM":
		family = "olmo2"
	case "GraniteForCausalLM":
		family = "granite"
	case "SmolLM3ForCausalLM":
		family = "smollm3"
	}
	if family == "" {
		switch raw.ModelType {
		case "qwen2":
			family = "qwen2"
		case "llama":
			family = "llama"
		case "qwen3":
			family = "qwen3"
		case "qwen3_moe":
			family = "qwen3_moe"
		case "nanbeige":
			family = "nanbeige"
		case "minimax_m2":
			family = "minimax_m2"
		case "muse_glimmer", "muse_glimmer_text":
			family = "muse_glimmer"
		case "gemma2":
			family = "gemma2"
		case "gemma3", "gemma3_text":
			family = "gemma3"
		case "mistral":
			family = "mistral"
		case "phi3":
			family = "phi3"
		case "olmo2":
			family = "olmo2"
		case "granite":
			family = "granite"
		case "smollm3":
			family = "smollm3"
		}
	}
	if family == "" {
		if arch == "" {
			arch = raw.ModelType
		}
		return nil, fmt.Errorf("unsupported model architecture %q (supported families: %s)", arch, supportedModelTypesString())
	}

	c := &modelConfig{
		Architecture:        arch,
		ModelType:           family,
		HiddenSize:          raw.HiddenSize,
		IntermediateSize:    raw.IntermediateSize,
		NumLayers:           raw.NumHiddenLayers,
		NumHeads:            raw.NumAttentionHeads,
		VocabSize:           raw.VocabSize,
		MaxPosition:         32768,
		RMSNormEps:          1e-6,
		RopeTheta:           10000,
		RopeLocalBaseFreq:   10000,
		PartialRotaryFactor: 1.0,
		SlidingWindow:       0,
		TieWordEmbeddings:   true,
		HiddenAct:           "silu",
		EmbeddingMultiplier: 1,
		ResidualMultiplier:  1,
		LogitsScaling:       1,
		LogitsMultiplier:    1,
		DecoderSparseStep:   1,
		NumLoops:            1,
		MoeRouting:          "softmax",
	}
	if raw.NumKeyValueHeads != nil {
		c.NumKVHeads = *raw.NumKeyValueHeads
	} else {
		c.NumKVHeads = c.NumHeads
	}
	if raw.HeadDim != nil {
		c.HeadDim = *raw.HeadDim
	} else if c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if raw.MaxPositionEmbeddings != nil {
		c.MaxPosition = *raw.MaxPositionEmbeddings
	}
	if family == "phi3" {
		c.RMSNormEps = 1e-5
	}
	if raw.RMSNormEps != nil {
		c.RMSNormEps = *raw.RMSNormEps
	}
	if raw.RopeTheta != nil {
		c.RopeTheta = *raw.RopeTheta
	}
	if raw.RopeLocalBaseFreq != nil {
		c.RopeLocalBaseFreq = *raw.RopeLocalBaseFreq
	}
	if raw.PartialRotaryFactor != nil {
		c.PartialRotaryFactor = *raw.PartialRotaryFactor
	}
	if raw.RopeParameters != nil {
		if raw.RopeTheta == nil && raw.RopeParameters.RopeTheta != nil {
			c.RopeTheta = *raw.RopeParameters.RopeTheta
		}
		if raw.PartialRotaryFactor == nil && raw.RopeParameters.PartialRotaryFactor != nil {
			c.PartialRotaryFactor = *raw.RopeParameters.PartialRotaryFactor
		}
	}
	if raw.RotaryDim != nil && raw.PartialRotaryFactor == nil &&
		(raw.RopeParameters == nil || raw.RopeParameters.PartialRotaryFactor == nil) && c.HeadDim > 0 {
		c.PartialRotaryFactor = float64(*raw.RotaryDim) / float64(c.HeadDim)
	}
	if raw.SlidingWindow != nil {
		c.SlidingWindow = *raw.SlidingWindow
	}
	if raw.UseSlidingWindow != nil {
		c.UseSlidingWindow = *raw.UseSlidingWindow
	} else if family == "mistral" || family == "phi3" {
		// Mistral and Phi-3 default to using the sliding window when the
		// checkpoint configures one (MistralModel/Phi3Model use getattr(...,
		// "use_sliding_window", True)).
		c.UseSlidingWindow = true
	}
	if raw.MaxWindowLayers != nil {
		c.MaxWindowLayers = *raw.MaxWindowLayers
	}
	if raw.TieWordEmbeddings != nil {
		c.TieWordEmbeddings = *raw.TieWordEmbeddings
	}
	if raw.AttentionBias != nil {
		c.AttentionBias = *raw.AttentionBias
	}
	if raw.AttnLogitSoftcapping != nil {
		c.AttnLogitSoftcap = *raw.AttnLogitSoftcapping
	}
	if raw.FinalLogitSoftcapping != nil {
		c.FinalLogitSoftcap = *raw.FinalLogitSoftcapping
	}
	act := raw.HiddenActivation
	if act == "" {
		act = raw.HiddenAct
	}
	if act == "" {
		if family == "gemma2" || family == "gemma3" {
			act = "gelu_pytorch_tanh"
		} else {
			act = "silu"
		}
	}
	c.HiddenAct = act
	if raw.QueryPreAttnScalar != nil {
		c.QueryPreAttnScalar = *raw.QueryPreAttnScalar
	} else {
		c.QueryPreAttnScalar = float64(c.HeadDim)
	}
	if raw.EmbeddingMultiplier != nil && *raw.EmbeddingMultiplier > 0 {
		c.EmbeddingMultiplier = *raw.EmbeddingMultiplier
	}
	if raw.ResidualMultiplier != nil && *raw.ResidualMultiplier > 0 {
		c.ResidualMultiplier = *raw.ResidualMultiplier
	}
	if raw.AttentionMultiplier != nil && *raw.AttentionMultiplier > 0 {
		c.AttentionMultiplier = *raw.AttentionMultiplier
	}
	if raw.LogitsScaling != nil && *raw.LogitsScaling > 0 {
		c.LogitsScaling = *raw.LogitsScaling
	}
	c.MoeIntermediateSize = raw.MoeIntermediateSize
	c.NumExperts = raw.NumExperts
	if c.NumExperts == 0 {
		c.NumExperts = raw.NumLocalExperts
	}
	c.NumExpertsPerTok = raw.NumExpertsPerTok
	if raw.DecoderSparseStep > 0 {
		c.DecoderSparseStep = raw.DecoderSparseStep
	}
	c.MLPOnlyLayers = append([]int(nil), raw.MLPOnlyLayers...)
	if raw.NormTopKProb != nil {
		c.NormTopKProb = *raw.NormTopKProb
	}
	if raw.NumLoops > 0 {
		c.NumLoops = raw.NumLoops
	}
	if len(raw.LoopLossWeights) > 0 {
		c.NumLoops = len(raw.LoopLossWeights) + 1
	}
	if raw.SkipLoopFinalNorm != nil {
		c.SkipLoopFinalNorm = *raw.SkipLoopFinalNorm
	}
	if family == "minimax_m2" {
		if c.MoeIntermediateSize == 0 {
			c.MoeIntermediateSize = raw.IntermediateSize
		}
		c.DecoderSparseStep = 1
		c.MoeRouting = "sigmoid_bias"
		if raw.ScoringFunc == "softmax" {
			c.MoeRouting = "softmax"
		}
		c.QKNormFullWidth = true
	}
	if family == "muse_glimmer" {
		c.CenteredNorms = true
		if raw.QKScaleFactor != nil {
			c.QKScaleFactor = *raw.QKScaleFactor
		} else {
			c.QKScaleFactor = 3.87
		}
		if raw.OutputMultiplier != nil && *raw.OutputMultiplier != 0 {
			c.LogitsMultiplier = *raw.OutputMultiplier
		}
		if raw.PostNormEps != nil {
			c.PostNormEps = *raw.PostNormEps
		} else {
			c.PostNormEps = 1e-8
		}
		if len(raw.LayerTypes) > 0 {
			if len(raw.LayerTypes) != c.NumLayers {
				return nil, fmt.Errorf("invalid model config: layer_types has %d entries, want num_hidden_layers=%d", len(raw.LayerTypes), c.NumLayers)
			}
			c.UseSlidingLayers = make([]bool, len(raw.LayerTypes))
			for i, typ := range raw.LayerTypes {
				c.UseSlidingLayers[i] = typ == "sliding_attention" || typ == "sliding"
			}
		} else {
			c.UseSlidingLayers = make([]bool, c.NumLayers)
			for i := range c.UseSlidingLayers {
				c.UseSlidingLayers[i] = (c.NumLayers-1-i)%4 != 0
			}
		}
		if len(raw.LayerRopeTheta) > 0 {
			if len(raw.LayerRopeTheta) != c.NumLayers {
				return nil, fmt.Errorf("invalid model config: layer_rope_theta has %d entries, want num_hidden_layers=%d", len(raw.LayerRopeTheta), c.NumLayers)
			}
			c.UseRopeLayers = make([]bool, len(raw.LayerRopeTheta))
			for i, theta := range raw.LayerRopeTheta {
				c.UseRopeLayers[i] = theta != 0
			}
		} else {
			c.UseRopeLayers = append([]bool(nil), c.UseSlidingLayers...)
		}
	}
	if len(raw.NoRopeLayers) > 0 {
		if len(raw.NoRopeLayers) != c.NumLayers {
			return nil, fmt.Errorf("invalid model config: no_rope_layers has %d entries, want num_hidden_layers=%d", len(raw.NoRopeLayers), c.NumLayers)
		}
		c.UseRopeLayers = make([]bool, len(raw.NoRopeLayers))
		for i, v := range raw.NoRopeLayers {
			c.UseRopeLayers[i] = v != 0
		}
	} else if family == "smollm3" {
		// SmolLM3 defaults to a NoPE layer every 4th layer.
		c.UseRopeLayers = make([]bool, c.NumLayers)
		for i := range c.UseRopeLayers {
			c.UseRopeLayers[i] = (i+1)%4 != 0
		}
	}
	// Qwen2's attention implementation always uses bias on q/k/v projections.
	if family == "qwen2" {
		c.AttentionBias = true
	}
	if family == "gemma3" && raw.SlidingWindowPattern != nil {
		c.SlidingWindowPattern = *raw.SlidingWindowPattern
	} else if family == "gemma3" {
		c.SlidingWindowPattern = 6
	}
	if family == "gemma2" {
		c.SlidingWindowPattern = 2
	}
	if family == "gemma2" || family == "gemma3" {
		if raw.TieWordEmbeddings == nil {
			c.TieWordEmbeddings = true
		}
	}
	c.EosTokenIDs = append([]int(nil), raw.EosTokenID...)
	c.BosTokenIDs = append([]int(nil), raw.BosTokenID...)
	c.PadTokenIDs = append([]int(nil), raw.PadTokenID...)

	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid model config: missing required dimensions (hidden_size=%d, intermediate_size=%d, num_hidden_layers=%d, num_attention_heads=%d, vocab_size=%d)",
			c.HiddenSize, c.IntermediateSize, c.NumLayers, c.NumHeads, c.VocabSize)
	}
	if c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0 {
		return nil, fmt.Errorf("invalid model config: num_attention_heads (%d) must be divisible by num_key_value_heads (%d)", c.NumHeads, c.NumKVHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 {
		return nil, fmt.Errorf("invalid model config: head_dim (%d) must be a positive even number", c.HeadDim)
	}
	if family == "qwen3_moe" || family == "minimax_m2" {
		if c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts || c.MoeIntermediateSize <= 0 {
			return nil, fmt.Errorf("invalid %s config: num_experts=%d, num_experts_per_tok=%d, moe_intermediate_size=%d",
				family, c.NumExperts, c.NumExpertsPerTok, c.MoeIntermediateSize)
		}
		if c.DecoderSparseStep <= 0 {
			c.DecoderSparseStep = 1
		}
		for _, idx := range c.MLPOnlyLayers {
			if idx < 0 || idx >= c.NumLayers {
				return nil, fmt.Errorf("invalid %s config: mlp_only_layers index %d out of range [0,%d)", family, idx, c.NumLayers)
			}
		}
	}
	if family == "nanbeige" && c.NumLoops < 1 {
		return nil, fmt.Errorf("invalid nanbeige config: num_loops=%d", c.NumLoops)
	}
	ropeDim := int(float64(c.HeadDim) * c.PartialRotaryFactor)
	if ropeDim <= 0 || ropeDim%2 != 0 {
		return nil, fmt.Errorf("invalid model config: rotary dimension (%d) must be positive and even", ropeDim)
	}
	rs, err := parseRopeScaling(raw.RopeScaling, c.MaxPosition)
	if err != nil {
		return nil, err
	}
	if rs != nil && rs.Type == "longrope" {
		if raw.OriginalMaxPosition != nil {
			rs.OriginalMaxPosition = *raw.OriginalMaxPosition
			rs.OriginalExplicit = true
		} else if !rs.OriginalExplicit {
			// No original_max_position_embeddings in either the top-level
			// config or rope_scaling: fall back to max_position_embeddings.
			rs.OriginalMaxPosition = c.MaxPosition
		}
		if rs.OriginalMaxPosition <= 0 {
			rs.OriginalMaxPosition = c.MaxPosition
		}
	}
	c.RopeScaling = rs
	return c, nil
}

// computeRopeInvFreq returns the inverse RoPE frequencies and attention scaling
// factor following transformers' ROPE_INIT_FUNCTIONS.
func computeRopeInvFreq(theta float64, dim int, scaling *ropeScaling, maxPos int) ([]float64, float32, error) {
	half := dim / 2
	inv := make([]float64, half)
	// transformers computes inv_freq in float32; mirror that precision.
	base := float32(theta)
	for i := 0; i < half; i++ {
		inv[i] = float64(float32(1.0 / math.Pow(float64(base), float64(2*i)/float64(dim))))
	}
	if scaling == nil {
		return inv, 1.0, nil
	}
	const twoPi = 2 * math.Pi
	switch scaling.Type {
	case "gguf_freqs":
		if len(scaling.FreqFactors) != half {
			return nil, 0, fmt.Errorf("GGUF rope frequency factors have %d entries, want %d", len(scaling.FreqFactors), half)
		}
		for i := range inv {
			f := scaling.FreqFactors[i]
			if f <= 0 {
				return nil, 0, fmt.Errorf("GGUF rope frequency factor %d must be positive, got %v", i, f)
			}
			inv[i] = float64(float32(float64(float32(inv[i])) / float64(float32(f))))
		}
		return inv, 1.0, nil
	case "linear":
		if scaling.Factor <= 0 {
			return nil, 0, fmt.Errorf("linear rope_scaling factor must be positive")
		}
		for i := range inv {
			inv[i] /= scaling.Factor
		}
		return inv, 1.0, nil
	case "llama3":
		factor := scaling.Factor
		lowFreqFactor := scaling.LowFreqFactor
		highFreqFactor := scaling.HighFreqFactor
		oldContext := float64(scaling.OriginalMaxPosition)
		if factor <= 0 || lowFreqFactor <= 0 || highFreqFactor <= 0 || oldContext <= 0 {
			return nil, 0, fmt.Errorf("invalid llama3 rope_scaling parameters")
		}
		lowFreqWavelen := oldContext / lowFreqFactor
		highFreqWavelen := oldContext / highFreqFactor
		for i := range inv {
			wavelen := twoPi / inv[i]
			switch {
			case wavelen > lowFreqWavelen:
				inv[i] = inv[i] / factor
			case wavelen < highFreqWavelen:
				// high frequency: unchanged
			default:
				smooth := (oldContext/wavelen - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
				inv[i] = (1-smooth)*inv[i]/factor + smooth*inv[i]
			}
		}
		return inv, 1.0, nil
	case "yarn":
		orig := scaling.OriginalMaxPosition
		if orig <= 0 {
			orig = maxPos
		}
		factor := scaling.Factor
		if scaling.OriginalExplicit && orig > 0 && maxPos > 0 {
			// transformers uses max_position_embeddings / original_max_position_embeddings
			// when original_max_position_embeddings is present in rope_scaling.
			factor = float64(maxPos) / float64(orig)
		}
		mscale := 1.0
		if scaling.Mscale != nil {
			mscale = *scaling.Mscale
		}
		mscaleAllDim := 1.0
		if scaling.MscaleAllDim != nil {
			mscaleAllDim = *scaling.MscaleAllDim
		}
		getMscale := func(scale, m float64) float64 {
			if scale <= 1 {
				return 1.0
			}
			return 0.1*m*math.Log(scale) + 1.0
		}
		attnFactor := getMscale(factor, 1.0)
		if scaling.AttentionFactor != nil {
			attnFactor = *scaling.AttentionFactor
		} else if scaling.Mscale != nil && scaling.MscaleAllDim != nil {
			attnFactor = getMscale(factor, mscale) / getMscale(factor, mscaleAllDim)
		}
		findCorrectionDim := func(numRotations float64) float64 {
			return (float64(dim) * math.Log(float64(orig)/(numRotations*twoPi))) / (2 * math.Log(theta))
		}
		low := math.Floor(findCorrectionDim(scaling.BetaFast))
		high := math.Ceil(findCorrectionDim(scaling.BetaSlow))
		if low < 0 {
			low = 0
		}
		if high > float64(dim-1) {
			high = float64(dim - 1)
		}
		if low == high {
			high += 0.001
		}
		ramp := func(i int) float64 {
			t := (float64(i) - low) / (high - low)
			if t < 0 {
				return 0
			}
			if t > 1 {
				return 1
			}
			return t
		}
		extrap := append([]float64(nil), inv...)
		for i := range inv {
			interp := inv[i] / factor
			extFactor := 1 - ramp(i)
			inv[i] = interp*(1-extFactor) + extrap[i]*extFactor
		}
		return inv, float32(attnFactor), nil
	default:
		return nil, 0, fmt.Errorf("unsupported rope_scaling type %q", scaling.Type)
	}
}

// computeLongropeInvFreq computes LongRoPE inverse frequencies for the given
// short/long scaling factors (Phi-3.5 / Phi-4-mini style).
func computeLongropeInvFreq(theta float64, dim int, factors []float64) ([]float64, error) {
	half := dim / 2
	if len(factors) != half {
		return nil, fmt.Errorf("longrope factor list has %d entries, want %d (rotary dim %d)", len(factors), half, dim)
	}
	inv := make([]float64, half)
	for i := 0; i < half; i++ {
		if factors[i] == 0 {
			return nil, fmt.Errorf("longrope factor %d is zero", i)
		}
		v := 1.0 / (factors[i] * math.Pow(theta, float64(2*i)/float64(dim)))
		inv[i] = float64(float32(v))
	}
	return inv, nil
}

// longropeAttentionScale mirrors transformers' _compute_longrope_parameters
// attention factor: sqrt(1 + ln(max_pos / original_max_pos) / ln(original_max_pos)).
func longropeAttentionScale(maxPos, originalMax int) float32 {
	if originalMax <= 1 || maxPos <= originalMax {
		return 1
	}
	factor := float64(maxPos) / float64(originalMax)
	if factor <= 1 {
		return 1
	}
	return float32(math.Sqrt(1 + math.Log(factor)/math.Log(float64(originalMax))))
}
