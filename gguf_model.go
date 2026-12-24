package goformer

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// ggufArchitecture maps a GGUF general.architecture value to the internal
// model family and the HF architecture name reported by ModelType/metadata.
func ggufArchitecture(arch string) (family, hfArch string, ok bool) {
	switch arch {
	case "qwen2":
		return "qwen2", "Qwen2ForCausalLM", true
	case "llama":
		return "llama", "LlamaForCausalLM", true
	case "qwen3":
		return "qwen3", "Qwen3ForCausalLM", true
	case "qwen3moe":
		return "qwen3_moe", "Qwen3MoeForCausalLM", true
	case "nanbeige":
		return "nanbeige", "NanbeigeForCausalLM", true
	case "minimax-m2":
		return "minimax_m2", "MiniMaxM2ForCausalLM", true
	case "muse-glimmer":
		return "muse_glimmer", "MuseGlimmerForConditionalGeneration", true
	case "gemma2":
		return "gemma2", "Gemma2ForCausalLM", true
	case "gemma3":
		return "gemma3", "Gemma3ForCausalLM", true
	case "mistral":
		return "mistral", "MistralForCausalLM", true
	case "phi3":
		return "phi3", "Phi3ForCausalLM", true
	case "olmo2":
		return "olmo2", "Olmo2ForCausalLM", true
	case "granite":
		return "granite", "GraniteForCausalLM", true
	case "smollm3":
		return "smollm3", "SmolLM3ForCausalLM", true
	}
	return "", "", false
}

func ggufTensorF32(g *ggufFile, name string) ([]float32, error) {
	t, ok := g.tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing GGUF tensor %q", name)
	}
	if len(t.shape) != 1 {
		return nil, fmt.Errorf("GGUF tensor %q: expected 1D shape, got %v", name, t.shape)
	}
	if t.dtype.quantized() {
		return nil, fmt.Errorf("GGUF tensor %q: quantized dtype %s is not supported for this auxiliary tensor", name, t.dtype)
	}
	return toFloat32Vec(t, name)
}

// modelConfigFromGGUF builds the normalized model configuration from GGUF
// metadata (the GGUF equivalent of config.json for the supported families).
func modelConfigFromGGUF(g *ggufFile) (*modelConfig, error) {
	arch, ok := g.getString("general.architecture")
	if !ok || arch == "" {
		return nil, fmt.Errorf("GGUF metadata is missing general.architecture")
	}
	family, hfArch, ok := ggufArchitecture(arch)
	if !ok {
		return nil, fmt.Errorf("unsupported GGUF architecture %q (supported: qwen2, llama, qwen3, qwen3moe, nanbeige, minimax-m2, muse-glimmer, gemma2, gemma3, mistral, phi3, olmo2, granite, smollm3)", arch)
	}
	if arch == "llama" {
		// llama.cpp stores Mistral/Ministral checkpoints under the "llama"
		// architecture; identify them by name so Mistral-specific defaults
		// (sliding window handling, architecture metadata) apply.
		for _, key := range []string{"general.name", "general.basename"} {
			if name, ok := g.getString(key); ok {
				lower := strings.ToLower(name)
				if strings.Contains(lower, "mistral") || strings.Contains(lower, "ministral") {
					family = "mistral"
					hfArch = "MistralForCausalLM"
					break
				}
			}
		}
	}
	c := &modelConfig{
		Architecture:        hfArch,
		ModelType:           family,
		MaxPosition:         32768,
		RMSNormEps:          1e-6,
		RopeTheta:           10000,
		RopeLocalBaseFreq:   10000,
		PartialRotaryFactor: 1.0,
		HiddenAct:           "silu",
		EmbeddingMultiplier: 1,
		ResidualMultiplier:  1,
		LogitsScaling:       1,
	}
	if family == "gemma2" || family == "gemma3" {
		c.HiddenAct = "gelu_pytorch_tanh"
		c.NormStoredWithOne = true
	}
	if family == "phi3" {
		c.RMSNormEps = 1e-5
	}

	needInt := func(key string) (int, error) {
		v, ok := g.getInt(arch + "." + key)
		if !ok {
			return 0, fmt.Errorf("GGUF metadata is missing %s.%s", arch, key)
		}
		return v, nil
	}
	var err error
	if c.NumLayers, err = needInt("block_count"); err != nil {
		return nil, err
	}
	if c.HiddenSize, err = needInt("embedding_length"); err != nil {
		return nil, err
	}
	if c.IntermediateSize, err = needInt("feed_forward_length"); err != nil {
		return nil, err
	}
	if c.NumHeads, err = needInt("attention.head_count"); err != nil {
		return nil, err
	}
	if c.MaxPosition, err = needInt("context_length"); err != nil {
		return nil, err
	}
	if kv, ok := g.getInt(arch + ".attention.head_count_kv"); ok && kv > 0 {
		c.NumKVHeads = kv
	} else {
		c.NumKVHeads = c.NumHeads
	}
	if kd, ok := g.getInt(arch + ".attention.key_length"); ok && kd > 0 {
		c.HeadDim = kd
	} else if c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if vd, ok := g.getInt(arch + ".attention.value_length"); ok && vd > 0 && c.HeadDim == 0 {
		c.HeadDim = vd
	}
	if c.VocabSize, err = ggufVocabSize(g, arch); err != nil {
		return nil, err
	}
	if family == "qwen3_moe" || family == "minimax_m2" {
		experts, ok := g.getInt(arch + ".expert_count")
		if !ok || experts <= 0 {
			return nil, fmt.Errorf("GGUF metadata is missing %s.expert_count", arch)
		}
		used, ok := g.getInt(arch + ".expert_used_count")
		if !ok || used <= 0 || used > experts {
			return nil, fmt.Errorf("GGUF metadata is missing or invalid %s.expert_used_count", arch)
		}
		moeInter, ok := ggufIntOrFirst(g, arch+".expert_feed_forward_length")
		if !ok || moeInter <= 0 {
			return nil, fmt.Errorf("GGUF metadata is missing %s.expert_feed_forward_length", arch)
		}
		c.NumExperts = experts
		c.NumExpertsPerTok = used
		c.MoeIntermediateSize = moeInter
		c.DecoderSparseStep = 1
		c.NormTopKProb = true
		if family == "minimax_m2" {
			c.MoeRouting = "sigmoid_bias"
			c.QKNormFullWidth = true
			if gating, ok := g.getInt(arch + ".expert_gating_func"); ok {
				if gating == 1 {
					c.MoeRouting = "softmax"
				} else if gating == 2 {
					c.MoeRouting = "sigmoid_bias"
				}
			}
		}
		if v, ok := g.getBool(arch + ".expert_weights_norm"); ok {
			c.NormTopKProb = v
		}
	}
	if family == "nanbeige" {
		if v, ok := g.getInt(arch + ".num_loops"); ok && v > 0 {
			c.NumLoops = v
		}
		if v, ok := g.getBool(arch + ".skip_loop_final_norm"); ok {
			c.SkipLoopFinalNorm = v
		}
	}
	if family == "muse_glimmer" {
		// llama.cpp folds the centered norm's +1 into GGUF norm weights and
		// synthesizes q_norm/k_norm weights with qk_scale_factor applied.
		c.CenteredNorms = false
		c.PostNormEps = 1e-8
		if v, ok := g.getFloat(arch + ".logit_scale"); ok && v != 0 {
			c.LogitsMultiplier = v
		}
		if pat, ok := g.getBools(arch + ".attention.sliding_window_pattern"); ok && len(pat) == c.NumLayers {
			c.UseSlidingLayers = append([]bool(nil), pat...)
		} else {
			c.UseSlidingLayers = make([]bool, c.NumLayers)
			for i := range c.UseSlidingLayers {
				c.UseSlidingLayers[i] = (c.NumLayers-1-i)%4 != 0
			}
		}
		c.UseRopeLayers = append([]bool(nil), c.UseSlidingLayers...)
	}
	if v, ok := g.getFloat(arch + ".rope.freq_base"); ok && v > 0 {
		c.RopeTheta = v
	}
	if v, ok := g.getFloat(arch + ".attention.layer_norm_rms_epsilon"); ok && v > 0 {
		c.RMSNormEps = v
	}
	if dim, ok := g.getInt(arch + ".rope.dimension_count"); ok && dim > 0 && c.HeadDim > 0 {
		if dim > c.HeadDim {
			return nil, fmt.Errorf("GGUF metadata %s.rope.dimension_count=%d exceeds head_dim=%d", arch, dim, c.HeadDim)
		}
		c.PartialRotaryFactor = float64(dim) / float64(c.HeadDim)
	}
	if v, ok := g.getFloat(arch + ".rope.freq_base_swa"); ok && v > 0 {
		c.RopeLocalBaseFreq = v
	}
	if v, ok := g.getInt(arch + ".attention.sliding_window"); ok && v > 0 {
		c.SlidingWindow = v
	}
	if v, ok := g.getInt(arch + ".attention.sliding_window_pattern"); ok && v > 0 {
		c.SlidingWindowPattern = v
	}
	switch family {
	case "gemma2":
		c.SlidingWindowPattern = 2
	case "gemma3":
		if c.SlidingWindowPattern <= 0 {
			c.SlidingWindowPattern = 6
		}
	}
	switch family {
	case "mistral", "phi3", "gemma2", "gemma3":
		c.UseSlidingWindow = true
	}
	if v, ok := g.getFloat(arch + ".attn_logit_softcapping"); ok {
		c.AttnLogitSoftcap = v
	}
	if v, ok := g.getFloat(arch + ".final_logit_softcapping"); ok {
		c.FinalLogitSoftcap = v
	}
	if v, ok := g.getFloat(arch + ".attention.query_pre_attn_scalar"); ok && v > 0 {
		c.QueryPreAttnScalar = v
	} else {
		c.QueryPreAttnScalar = float64(c.HeadDim)
	}
	if v, ok := g.getFloat(arch + ".attention.scale"); ok && v > 0 && c.QueryPreAttnScalar == 0 {
		c.QueryPreAttnScalar = 1 / (v * v)
	}
	if family == "granite" {
		if v, ok := g.getFloat("granite.embedding_scale"); ok && v > 0 {
			c.EmbeddingMultiplier = v
		} else if v, ok := g.getFloat("granite.embedding_multiplier"); ok && v > 0 {
			c.EmbeddingMultiplier = v
		}
		if v, ok := g.getFloat("granite.residual_scale"); ok && v > 0 {
			c.ResidualMultiplier = v
		} else if v, ok := g.getFloat("granite.residual_multiplier"); ok && v > 0 {
			c.ResidualMultiplier = v
		}
		if v, ok := g.getFloat("granite.attention.scale"); ok && v > 0 {
			c.AttentionMultiplier = v
		} else if v, ok := g.getFloat("granite.attention_multiplier"); ok && v > 0 {
			c.AttentionMultiplier = v
		}
		if v, ok := g.getFloat("granite.logit_scale"); ok && v > 0 {
			c.LogitsScaling = v
		} else if v, ok := g.getFloat("granite.logits_scaling"); ok && v > 0 {
			c.LogitsScaling = v
		}
	}
	if family == "smollm3" {
		// SmolLM3 GGUF does not carry an explicit no_rope_layers array; the
		// architecture uses the default pattern (NoPE every 4th layer).
		c.UseRopeLayers = make([]bool, c.NumLayers)
		for i := range c.UseRopeLayers {
			c.UseRopeLayers[i] = (i+1)%4 != 0
		}
	}

	// Weight tying: output.weight is omitted for tied-embedding checkpoints.
	_, hasOutput := g.tensors["output.weight"]
	c.TieWordEmbeddings = !hasOutput
	if family == "qwen2" {
		c.AttentionBias = true
	} else if _, ok := g.tensors["blk.0.attn_q.bias"]; ok {
		c.AttentionBias = true
	}

	rs, err := ggufRopeScaling(g, arch, family, c)
	if err != nil {
		return nil, err
	}
	c.RopeScaling = rs

	// Token IDs from tokenizer metadata.
	if id, ok := g.getInt("tokenizer.ggml.bos_token_id"); ok && id >= 0 {
		c.BosTokenIDs = []int{id}
	}
	if id, ok := g.getInt("tokenizer.ggml.eos_token_id"); ok && id >= 0 {
		c.EosTokenIDs = []int{id}
	}
	if id, ok := g.getInt("tokenizer.ggml.padding_token_id"); ok && id >= 0 {
		c.PadTokenIDs = []int{id}
	}
	// Add well-known end-of-turn tokens used by chat templates as EOS ids when
	// they exist in the vocabulary. Chat checkpoints often place the stop
	// token in the template rather than in eos_token_id.
	if toks, ok := g.getStrings("tokenizer.ggml.tokens"); ok {
		wanted := map[string]bool{
			"<|im_end|>": true, "<end_of_turn>": true, "<|end|>": true, "<|eot_id|>": true,
		}
		seen := make(map[int]bool, len(c.EosTokenIDs))
		for _, id := range c.EosTokenIDs {
			seen[id] = true
		}
		for i, tok := range toks {
			if wanted[tok] && !seen[i] {
				c.EosTokenIDs = append(c.EosTokenIDs, i)
				seen[i] = true
			}
		}
	}

	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.VocabSize <= 0 {
		return nil, fmt.Errorf("invalid GGUF model config: hidden_size=%d, intermediate_size=%d, layers=%d, heads=%d, vocab=%d",
			c.HiddenSize, c.IntermediateSize, c.NumLayers, c.NumHeads, c.VocabSize)
	}
	if c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0 {
		return nil, fmt.Errorf("invalid GGUF model config: attention head count %d is not divisible by head_count_kv %d", c.NumHeads, c.NumKVHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 {
		return nil, fmt.Errorf("invalid GGUF model config: head_dim=%d must be positive and even", c.HeadDim)
	}
	ropeDim := int(float64(c.HeadDim) * c.PartialRotaryFactor)
	if ropeDim <= 0 || ropeDim%2 != 0 {
		return nil, fmt.Errorf("invalid GGUF model config: rotary dimension %d must be positive and even", ropeDim)
	}
	return c, nil
}

func ggufIntOrFirst(g *ggufFile, key string) (int, bool) {
	if v, ok := g.getInt(key); ok {
		return v, true
	}
	if arr, ok := ggufIntArray(g, key); ok && len(arr) > 0 {
		return int(arr[0]), true
	}
	return 0, false
}

func ggufVocabSize(g *ggufFile, arch string) (int, error) {
	if v, ok := g.getInt(arch + ".vocab_size"); ok && v > 0 {
		return v, nil
	}
	if t, ok := g.tensors["token_embd.weight"]; ok && len(t.shape) == 2 {
		return t.shape[0], nil
	}
	if t, ok := g.tensors["output.weight"]; ok && len(t.shape) == 2 {
		return t.shape[0], nil
	}
	return 0, fmt.Errorf("GGUF metadata is missing vocab size (no %s.vocab_size metadata or token_embd.weight)", arch)
}

func ggufRopeScaling(g *ggufFile, arch, family string, c *modelConfig) (*ropeScaling, error) {
	origCtx, hasOrig := g.getInt(arch + ".rope.scaling.original_context_length")
	if hasOrig && origCtx <= 0 {
		hasOrig = false
	}
	// Phi-3.5 / Phi-4-mini LongRoPE stores the short and long factor tables as
	// auxiliary GGUF tensors.
	_, hasShort := g.tensors["rope_factors_short.weight"]
	_, hasLong := g.tensors["rope_factors_long.weight"]
	if hasShort || hasLong {
		if !hasShort || !hasLong {
			return nil, fmt.Errorf("GGUF LongRoPE requires both rope_factors_short.weight and rope_factors_long.weight")
		}
		short, err := ggufTensorF32(g, "rope_factors_short.weight")
		if err != nil {
			return nil, err
		}
		long, err := ggufTensorF32(g, "rope_factors_long.weight")
		if err != nil {
			return nil, err
		}
		toF64 := func(in []float32) []float64 {
			out := make([]float64, len(in))
			for i, v := range in {
				out[i] = float64(v)
			}
			return out
		}
		rs := &ropeScaling{
			Type:                "longrope",
			OriginalMaxPosition: c.MaxPosition,
			ShortFactor:         toF64(short),
			LongFactor:          toF64(long),
		}
		if hasOrig {
			rs.OriginalMaxPosition = origCtx
			rs.OriginalExplicit = true
		}
		if af, ok := g.getFloat(arch + ".rope.scaling.attn_factor"); ok {
			rs.AttentionFactor = &af
		}
		return rs, nil
	}

	typ, ok := g.getString(arch + ".rope.scaling.type")
	if !ok || typ == "" || typ == "none" || typ == "default" {
		// Older Llama-3.x GGUF conversions store the per-dimension frequency
		// scaling factors (base_inv_freq / scaled_inv_freq) in rope_freqs.weight
		// instead of rope.scaling.* metadata.
		if t, ok := g.tensors["rope_freqs.weight"]; ok && len(t.shape) == 1 {
			ropeDim := int(float64(c.HeadDim) * c.PartialRotaryFactor)
			if ropeDim > 0 && t.shape[0] == ropeDim/2 {
				vals, err := ggufTensorF32(g, "rope_freqs.weight")
				if err != nil {
					return nil, err
				}
				factors := make([]float64, len(vals))
				for i, v := range vals {
					factors[i] = float64(v)
				}
				return &ropeScaling{
					Type:                "gguf_freqs",
					OriginalMaxPosition: c.MaxPosition,
					FreqFactors:         factors,
				}, nil
			}
		}
		return nil, nil
	}
	switch typ {
	case "linear", "yarn", "llama3":
	default:
		return nil, fmt.Errorf("unsupported GGUF rope scaling type %q (supported: linear, yarn, llama3, longrope)", typ)
	}
	rs := &ropeScaling{
		Type:                typ,
		OriginalMaxPosition: c.MaxPosition,
		LowFreqFactor:       1.0,
		HighFreqFactor:      4.0,
		BetaFast:            32.0,
		BetaSlow:            1.0,
	}
	if hasOrig {
		rs.OriginalMaxPosition = origCtx
		rs.OriginalExplicit = true
	}
	if f, ok := g.getFloat(arch + ".rope.scaling.factor"); ok && f > 0 {
		rs.Factor = f
	} else if typ != "llama3" && rs.OriginalMaxPosition > 0 {
		rs.Factor = float64(c.MaxPosition) / float64(rs.OriginalMaxPosition)
	}
	if rs.Factor <= 0 {
		return nil, fmt.Errorf("GGUF rope scaling type %q requires %s.rope.scaling.factor", typ, arch)
	}
	if typ == "llama3" {
		if v, ok := g.getFloat(arch + ".rope.scaling.low_freq_factor"); ok && v > 0 {
			rs.LowFreqFactor = v
		}
		if v, ok := g.getFloat(arch + ".rope.scaling.high_freq_factor"); ok && v > 0 {
			rs.HighFreqFactor = v
		}
	}
	if typ == "yarn" {
		if v, ok := g.getFloat(arch + ".rope.scaling.yarn_beta_fast"); ok && v > 0 {
			rs.BetaFast = v
		}
		if v, ok := g.getFloat(arch + ".rope.scaling.yarn_beta_slow"); ok && v > 0 {
			rs.BetaSlow = v
		}
		if v, ok := g.getFloat(arch + ".rope.scaling.yarn_attn_factor"); ok {
			rs.AttentionFactor = &v
		} else if v, ok := g.getFloat(arch + ".rope.scaling.attn_factor"); ok {
			rs.AttentionFactor = &v
		}
	}
	_ = family
	return rs, nil
}

// canonicalGGUFWeightName maps a GGUF tensor name to the canonical name used
// by the dense and Gemma model loaders. Unknown/auxiliary tensors are ignored.
func canonicalGGUFWeightName(name string, t *tensor, cfg *modelConfig) (string, bool) {
	switch name {
	case "token_embd.weight":
		return "model.embed_tokens.weight", true
	case "output.weight":
		return "lm_head.weight", true
	case "output_norm.weight":
		return "model.norm.weight", true
	}
	if strings.HasPrefix(name, "blk.") {
		rest := name[len("blk."):]
		dot := strings.IndexByte(rest, '.')
		if dot <= 0 {
			return "", false
		}
		idx, err := strconv.Atoi(rest[:dot])
		if err != nil || idx < 0 {
			return "", false
		}
		suffix := rest[dot+1:]
		prefix := fmt.Sprintf("model.layers.%d.", idx)
		switch suffix {
		case "attn_norm.weight":
			return prefix + "input_layernorm.weight", true
		case "attn_q.weight":
			return prefix + "self_attn.q_proj.weight", true
		case "attn_k.weight":
			return prefix + "self_attn.k_proj.weight", true
		case "attn_v.weight":
			return prefix + "self_attn.v_proj.weight", true
		case "attn_output.weight":
			return prefix + "self_attn.o_proj.weight", true
		case "attn_qkv.weight":
			return prefix + "self_attn.qkv_proj.weight", true
		case "attn_q.bias":
			return prefix + "self_attn.q_proj.bias", true
		case "attn_k.bias":
			return prefix + "self_attn.k_proj.bias", true
		case "attn_v.bias":
			return prefix + "self_attn.v_proj.bias", true
		case "attn_q_norm.weight":
			return prefix + "self_attn.q_norm.weight", true
		case "attn_k_norm.weight":
			return prefix + "self_attn.k_norm.weight", true
		case "ffn_norm.weight":
			if cfg.ModelType == "gemma2" || cfg.ModelType == "gemma3" || cfg.ModelType == "muse_glimmer" {
				return prefix + "pre_feedforward_layernorm.weight", true
			}
			return prefix + "post_attention_layernorm.weight", true
		case "post_attention_norm.weight":
			return prefix + "post_attention_layernorm.weight", true
		case "post_ffw_norm.weight", "post_ffn_norm.weight", "ffn_post_norm.weight":
			return prefix + "post_feedforward_layernorm.weight", true
		case "ffn_gate.weight":
			return prefix + "mlp.gate_proj.weight", true
		case "ffn_gate_inp.weight":
			if cfg.ModelType == "qwen3_moe" || cfg.ModelType == "minimax_m2" {
				return prefix + "mlp.gate.weight", true
			}
			return "", false
		case "exp_probs_b.bias":
			if cfg.ModelType == "minimax_m2" {
				return prefix + "mlp.e_score_correction_bias", true
			}
			return "", false
		case "attn_gate.weight":
			if cfg.ModelType == "muse_glimmer" {
				return prefix + "self_attn.gate_proj.weight", true
			}
			return "", false
		case "ffn_up.weight":
			if cfg.ModelType == "phi3" && len(t.shape) == 2 && t.shape[0] == 2*cfg.IntermediateSize && t.shape[1] == cfg.HiddenSize {
				return prefix + "mlp.gate_up_proj.weight", true
			}
			return prefix + "mlp.up_proj.weight", true
		case "ffn_gate_up.weight", "ffn_gate_up_proj.weight":
			return prefix + "mlp.gate_up_proj.weight", true
		case "ffn_down.weight":
			return prefix + "mlp.down_proj.weight", true
		}
	}
	// Auxiliary tensors (rope factors/freqs, vision tower, etc.) are ignored.
	return "", false
}

// weightStoreFromGGUF exposes canonical GGUF tensors through a weightStore
// that keeps the mmap alive until Close.
func weightStoreFromGGUF(g *ggufFile, cfg *modelConfig) (*weightStore, error) {
	ws := &weightStore{
		tensors: make(map[string]*tensor),
		closeFn: g.close,
	}
	arch, _ := g.getString("general.architecture")
	for name, t := range g.tensors {
		if cfg.ModelType == "qwen3_moe" || cfg.ModelType == "minimax_m2" {
			if split, ok, err := splitGGUFMoEExperts(name, t, cfg); err != nil {
				return nil, err
			} else if ok {
				for _, nt := range split {
					if _, dup := ws.tensors[nt.name]; dup {
						return nil, fmt.Errorf("duplicate canonical weight %q (from GGUF tensor %q)", nt.name, name)
					}
					ws.tensors[nt.name] = nt.t
				}
				continue
			}
		}
		canon, ok := canonicalGGUFWeightName(name, t, cfg)
		if !ok {
			continue
		}
		if _, dup := ws.tensors[canon]; dup {
			return nil, fmt.Errorf("duplicate canonical weight %q (from GGUF tensor %q)", canon, name)
		}
		// llama.cpp permutes Q/K projection rows for architectures that use
		// its NORM RoPE layout (Llama/Mistral under "llama", Granite and
		// SmolLM3). Undo that permutation for the HF-style half-split RoPE
		// used by our dense and CUDA backends. The permutation only reorders
		// rows, so quantized row blocks stay intact.
		if ggufPermutesQKRows(arch) && len(t.shape) == 2 &&
			(strings.HasSuffix(name, ".attn_q.weight") || strings.HasSuffix(name, ".attn_k.weight")) {
			nHeads := cfg.NumHeads
			if strings.HasSuffix(name, ".attn_k.weight") {
				nHeads = cfg.NumKVHeads
			}
			order, err := llamaReverseRowPermutation(t.shape[0], nHeads, cfg.HeadDim)
			if err != nil {
				return nil, fmt.Errorf("GGUF tensor %q: %w", name, err)
			}
			clone := *t
			clone.rowOrder = order
			t = &clone
		}
		ws.tensors[canon] = t
	}
	return ws, nil
}

// sliceTensorDim0 returns expert idx from a 3D tensor shaped
// [count, rows, cols] as a zero-copy 2D tensor [rows, cols].
func sliceTensorDim0(t *tensor, idx, rows, cols int) (*tensor, error) {
	if len(t.shape) != 3 || t.shape[0] <= idx || t.shape[1] != rows || t.shape[2] != cols {
		return nil, fmt.Errorf("tensor shape %v does not match [%d %d %d]", t.shape, t.shape[0], rows, cols)
	}
	nt := &tensor{dtype: t.dtype, shape: []int{rows, cols}}
	if t.dtype.quantized() {
		bs := t.dtype.quantBlockSize()
		if cols%bs != 0 {
			return nil, fmt.Errorf("quantized tensor columns %d not divisible by block size %d", cols, bs)
		}
		rowBytes := t.dtype.rowBytes(cols)
		blockBytes := rows * rowBytes
		if len(t.raw) < t.shape[0]*blockBytes {
			return nil, fmt.Errorf("quantized tensor raw size %d too small for %d experts", len(t.raw), t.shape[0])
		}
		nt.raw = t.raw[idx*blockBytes : (idx+1)*blockBytes]
		return nt, nil
	}
	elems := rows * cols
	sz := t.dtype.size()
	if sz == 0 || len(t.raw) < t.shape[0]*elems*sz {
		return nil, fmt.Errorf("tensor raw size %d too small for %d experts", len(t.raw), t.shape[0])
	}
	start := idx * elems
	nt.raw = t.raw[start*sz : (start+elems)*sz]
	if t.f32 != nil {
		nt.f32 = t.f32[start : start+elems]
	}
	if t.u16 != nil {
		nt.u16 = t.u16[start : start+elems]
	}
	return nt, nil
}

// splitGGUFMoEExperts splits llama.cpp's packed 3D expert tensors
// (blk.N.ffn_{gate,up,down}_exps.weight, shape [experts, rows, cols] after
// reversing GGUF dimensions) into per-expert 2D views using the HF naming
// scheme.
func splitGGUFMoEExperts(name string, t *tensor, cfg *modelConfig) ([]namedTensor, bool, error) {
	if !strings.HasPrefix(name, "blk.") || len(t.shape) != 3 {
		return nil, false, nil
	}
	rest := name[len("blk."):]
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return nil, false, nil
	}
	idx, err := strconv.Atoi(rest[:dot])
	if err != nil || idx < 0 || idx >= cfg.NumLayers {
		return nil, false, nil
	}
	suffix := rest[dot+1:]
	var kind string
	var rows, cols int
	switch suffix {
	case "ffn_gate_exps.weight":
		kind, rows, cols = "gate_proj", cfg.MoeIntermediateSize, cfg.HiddenSize
	case "ffn_up_exps.weight":
		kind, rows, cols = "up_proj", cfg.MoeIntermediateSize, cfg.HiddenSize
	case "ffn_down_exps.weight":
		kind, rows, cols = "down_proj", cfg.HiddenSize, cfg.MoeIntermediateSize
	default:
		return nil, false, nil
	}
	if t.shape[0] != cfg.NumExperts || t.shape[1] != rows || t.shape[2] != cols {
		return nil, true, fmt.Errorf("GGUF tensor %q: expected shape [%d %d %d], got %v", name, cfg.NumExperts, rows, cols, t.shape)
	}
	out := make([]namedTensor, cfg.NumExperts)
	for e := 0; e < cfg.NumExperts; e++ {
		et, err := sliceTensorDim0(t, e, rows, cols)
		if err != nil {
			return nil, true, fmt.Errorf("GGUF tensor %q expert %d: %w", name, e, err)
		}
		out[e] = namedTensor{
			name: fmt.Sprintf("model.layers.%d.mlp.experts.%d.%s.weight", idx, e, kind),
			t:    et,
		}
	}
	return out, true, nil
}

type namedTensor struct {
	name string
	t    *tensor
}

// ggufPermutesQKRows reports whether the GGUF converter stores Q/K projection
// rows in llama.cpp's interleaved NORM RoPE layout (as opposed to the HF
// half-split NEOX layout used by Qwen, Phi, Gemma and OLMo 2).
func ggufPermutesQKRows(arch string) bool {
	switch arch {
	case "llama", "granite", "smollm3", "nanbeige", "muse-glimmer":
		return true
	}
	return false
}

// llamaReverseRowPermutation maps logical (HF layout) rows to source (GGUF
// llama.cpp layout) rows. See transformers' LlamaTensorProcessor and
// llama.cpp's convert_hf_to_gguf.py permute().
func llamaReverseRowPermutation(rows, nHeads, headDim int) ([]int32, error) {
	if nHeads <= 0 || headDim <= 0 || headDim%2 != 0 {
		return nil, fmt.Errorf("invalid head layout nHeads=%d headDim=%d", nHeads, headDim)
	}
	if rows != nHeads*headDim {
		return nil, fmt.Errorf("row count %d does not match %d heads * %d head_dim", rows, nHeads, headDim)
	}
	half := headDim / 2
	order := make([]int32, rows)
	for h := 0; h < nHeads; h++ {
		base := h * headDim
		for b := 0; b < 2; b++ {
			for a := 0; a < half; a++ {
				logical := base + b*half + a
				order[logical] = int32(base + a*2 + b)
			}
		}
	}
	return order, nil
}

// localGGUFFileInput reports whether modelID names an existing local .gguf
// file (as opposed to a directory or Hub repository ID).
func localGGUFFileInput(modelID string) (string, bool, error) {
	expanded, err := expandHome(strings.TrimSpace(modelID))
	if err != nil {
		return "", false, err
	}
	st, err := os.Stat(expanded)
	if err != nil || !st.Mode().IsRegular() {
		return "", false, nil
	}
	if !strings.HasSuffix(strings.ToLower(expanded), ".gguf") {
		return "", false, fmt.Errorf("local model path %q is a file, expected a directory or a .gguf file", modelID)
	}
	abs, err := filepath.Abs(expanded)
	if err != nil {
		return "", false, err
	}
	return abs, true, nil
}

// singleLocalGGUF returns the only *.gguf file in dir, or an empty string when
// there are none. Multiple files are an error asking for WithGGUFFile.
func singleLocalGGUF(dir string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	var found []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(strings.ToLower(name), ".gguf") {
			found = append(found, name)
		}
	}
	if len(found) == 0 {
		return "", nil
	}
	if len(found) > 1 {
		sort.Strings(found)
		return "", fmt.Errorf("multiple GGUF files found in %s (%s); select one with goformer.WithGGUFFile(name)", dir, strings.Join(found, ", "))
	}
	return found[0], nil
}

// resolveGGUFFilePath validates a GGUF filename relative to dir.
func resolveGGUFFilePath(dir, name string) (string, string, error) {
	safe, err := safeRelativeName(name)
	if err != nil {
		return "", "", fmt.Errorf("invalid GGUF file name %q: %w", name, err)
	}
	if !strings.HasSuffix(strings.ToLower(safe), ".gguf") {
		return "", "", fmt.Errorf("invalid GGUF file name %q: expected a .gguf file", name)
	}
	return filepath.Join(dir, safe), safe, nil
}

// loadGGUFTokenizerFile opens a GGUF file, builds a tokenizer from its
// metadata and releases the mmap.
func loadGGUFTokenizerFile(path string) (*Tokenizer, error) {
	g, err := openGGUF(path)
	if err != nil {
		return nil, err
	}
	defer g.close()
	return tokenizerFromGGUF(g)
}
