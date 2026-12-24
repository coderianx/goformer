package goformer

import (
	"math"
	"testing"
)

func TestParseQwen3MoeConfig(t *testing.T) {
	raw := `{
		"architectures": ["Qwen3MoeForCausalLM"],
		"model_type": "qwen3_moe",
		"hidden_size": 64,
		"intermediate_size": 128,
		"num_hidden_layers": 4,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"vocab_size": 100,
		"max_position_embeddings": 1024,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000,
		"moe_intermediate_size": 32,
		"num_experts": 8,
		"num_experts_per_tok": 2,
		"decoder_sparse_step": 2,
		"mlp_only_layers": [0],
		"norm_topk_prob": true,
		"tie_word_embeddings": false,
		"eos_token_id": 1
	}`
	cfg, err := parseModelConfig([]byte(raw))
	if err != nil {
		t.Fatalf("parseModelConfig: %v", err)
	}
	if cfg.ModelType != "qwen3_moe" || cfg.Architecture != "Qwen3MoeForCausalLM" {
		t.Fatalf("family=%q arch=%q", cfg.ModelType, cfg.Architecture)
	}
	if cfg.NumExperts != 8 || cfg.NumExpertsPerTok != 2 || cfg.MoeIntermediateSize != 32 ||
		cfg.DecoderSparseStep != 2 || !cfg.NormTopKProb || cfg.TieWordEmbeddings {
		t.Fatalf("unexpected config: %+v", cfg)
	}
	// Layers 1 and 3 follow decoder_sparse_step=2; layer 0 is listed in
	// mlp_only_layers (dense) and layer 2 is skipped by the sparse step.
	wantMoE := []bool{false, true, false, true}
	for i, want := range wantMoE {
		if got := layerUsesMoE(cfg, i); got != want {
			t.Errorf("layerUsesMoE(%d) = %v, want %v", i, got, want)
		}
	}
	bad := `{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":100,"num_experts":4,"num_experts_per_tok":5,"moe_intermediate_size":32}`
	if _, err := parseModelConfig([]byte(bad)); err == nil {
		t.Error("accepted num_experts_per_tok > num_experts")
	}
}

func TestParseNewFamilyConfigs(t *testing.T) {
	nan := `{
		"architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige",
		"hidden_size": 3072, "intermediate_size": 10752, "num_hidden_layers": 22,
		"num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
		"vocab_size": 166144, "max_position_embeddings": 524288, "rms_norm_eps": 1e-5,
		"rope_theta": 120000000, "num_loops": 2, "loop_loss_weights": [],
		"skip_loop_final_norm": false, "tie_word_embeddings": false
	}`
	cfg, err := parseModelConfig([]byte(nan))
	if err != nil {
		t.Fatalf("nanbeige config: %v", err)
	}
	if cfg.ModelType != "nanbeige" || cfg.NumLoops != 2 || cfg.SkipLoopFinalNorm || cfg.TieWordEmbeddings {
		t.Fatalf("nanbeige parsed: %+v", cfg)
	}

	mm := `{
		"architectures": ["MiniMaxM2ForCausalLM"], "model_type": "minimax_m2",
		"hidden_size": 3072, "intermediate_size": 1536, "num_hidden_layers": 62,
		"num_attention_heads": 48, "num_key_value_heads": 8, "head_dim": 128,
		"vocab_size": 200064, "max_position_embeddings": 196608, "rms_norm_eps": 1e-6,
		"rope_theta": 5000000, "rotary_dim": 64, "num_local_experts": 256,
		"num_experts_per_tok": 8, "scoring_func": "sigmoid", "use_routing_bias": true,
		"tie_word_embeddings": false
	}`
	cfg, err = parseModelConfig([]byte(mm))
	if err != nil {
		t.Fatalf("minimax config: %v", err)
	}
	if cfg.ModelType != "minimax_m2" || cfg.NumExperts != 256 || cfg.NumExpertsPerTok != 8 ||
		cfg.MoeIntermediateSize != 1536 || cfg.PartialRotaryFactor != 0.5 ||
		cfg.MoeRouting != "sigmoid_bias" || !cfg.QKNormFullWidth {
		t.Fatalf("minimax parsed: %+v", cfg)
	}

	muse := `{
		"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
		"text_config": {
			"model_type": "muse_glimmer_text", "hidden_size": 6656, "intermediate_size": 19968,
			"num_hidden_layers": 4, "num_attention_heads": 32, "num_key_value_heads": 2,
			"head_dim": 128, "vocab_size": 202048, "max_position_embeddings": 1048576,
			"rms_norm_eps": 1e-5, "post_norm_eps": 1e-8,
			"rope_parameters": {"rope_theta": 500000, "rope_type": "default"},
			"sliding_window": 2048,
			"layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
			"layer_rope_theta": [500000, 500000, 500000, 0],
			"qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404,
			"final_logit_softcapping": 20, "hidden_activation": "silu",
			"tie_word_embeddings": false
		}
	}`
	cfg, err = parseModelConfig([]byte(muse))
	if err != nil {
		t.Fatalf("muse config: %v", err)
	}
	if cfg.ModelType != "muse_glimmer" || cfg.RopeTheta != 500000 || cfg.SlidingWindow != 2048 ||
		!cfg.CenteredNorms || cfg.PostNormEps != 1e-8 || cfg.QKScaleFactor != 3.87 ||
		cfg.LogitsMultiplier != 0.19611613513818404 || cfg.FinalLogitSoftcap != 20 ||
		len(cfg.UseSlidingLayers) != 4 || !cfg.UseSlidingLayers[0] || cfg.UseSlidingLayers[3] ||
		len(cfg.UseRopeLayers) != 4 || !cfg.UseRopeLayers[0] || cfg.UseRopeLayers[3] {
		t.Fatalf("muse parsed: %+v", cfg)
	}
}

func TestMoeSigmoidRouting(t *testing.T) {
	logits := []float32{0, 0, 0, 0}
	bias := []float32{0, 5, 0, -1}
	probs := make([]float32, 4)
	selIdx := make([]int, 2)
	selW := make([]float32, 2)
	moeRoute(logits, 4, 2, "sigmoid_bias", false, bias, probs, selIdx, selW)
	// Expert 1 wins via bias; the second choice is expert 0 (tie with 2 broken by
	// lower index; expert 3 is penalized by the bias).
	if selIdx[0] != 1 || selIdx[1] != 0 {
		t.Fatalf("selected %v, want [1 0]", selIdx)
	}
	if math.Abs(float64(selW[0]+selW[1]-1)) > 1e-6 {
		t.Fatalf("weights sum = %v, want 1", selW[0]+selW[1])
	}
	// All equal sigmoid scores -> normalized weights are equal.
	for _, w := range selW {
		if math.Abs(float64(w-0.5)) > 1e-5 {
			t.Fatalf("weight = %v, want 0.5", w)
		}
	}
}

func TestMoeSoftmaxTopK(t *testing.T) {
	logits := []float32{1, 4, 2, 4, 0}
	probs := make([]float32, len(logits))
	selIdx := make([]int, 2)
	selW := make([]float32, 2)
	moeSoftmaxTopK(logits, len(logits), 2, true, probs, selIdx, selW)
	if selIdx[0] != 1 || selIdx[1] != 3 {
		t.Fatalf("selected %v, want [1 3]", selIdx)
	}
	if math.Abs(float64(selW[0]+selW[1]-1)) > 1e-6 {
		t.Fatalf("normalized weights sum = %v, want 1", selW[0]+selW[1])
	}
	var sum float32
	for _, p := range probs {
		sum += p
	}
	if math.Abs(float64(sum-1)) > 1e-5 {
		t.Fatalf("softmax probs sum = %v", sum)
	}
	// Without normalization the selected weights are raw softmax probabilities.
	moeSoftmaxTopK(logits, len(logits), 2, false, probs, selIdx, selW)
	if selW[0]+selW[1] >= 1 {
		t.Fatalf("unnormalized top-k weights = %v, want < 1", selW)
	}
	if math.Abs(float64(selW[0]-probs[1])) > 1e-6 || math.Abs(float64(selW[1]-probs[3])) > 1e-6 {
		t.Fatalf("unnormalized weights %v do not match probabilities", selW)
	}
}
