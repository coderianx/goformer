package goformer

import (
	"math"
	"testing"
)

func TestParseModelConfigFamilies(t *testing.T) {
	// Qwen2 defaults.
	cfg, err := parseModelConfig([]byte(`{
		"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2",
		"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
		"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":100,
		"max_position_embeddings":512,"rope_theta":1000000,"attention_bias":false,
		"eos_token_id":7
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "qwen2" || cfg.Architecture != "Qwen2ForCausalLM" {
		t.Errorf("unexpected family/arch: %q/%q", cfg.ModelType, cfg.Architecture)
	}
	if cfg.HeadDim != 16 || cfg.NumKVHeads != 2 || cfg.TieWordEmbeddings != true {
		t.Errorf("unexpected derived fields: headDim=%d kv=%d tie=%v", cfg.HeadDim, cfg.NumKVHeads, cfg.TieWordEmbeddings)
	}
	if !cfg.AttentionBias {
		t.Error("Qwen2 attention_bias must be forced true (HF hardcodes q/k/v bias)")
	}
	if cfg.RMSNormEps != 1e-6 || cfg.HiddenAct != "silu" || !equalInts(cfg.EosTokenIDs, []int{7}) {
		t.Errorf("unexpected defaults: %+v", cfg)
	}

	// Llama 3 with llama3 rope scaling and explicit lm_head.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["LlamaForCausalLM"],"model_type":"llama",
		"hidden_size":64,"intermediate_size":256,"num_hidden_layers":2,
		"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,
		"vocab_size":100,"max_position_embeddings":131072,
		"rope_theta":500000,"rope_scaling":{"rope_type":"llama3","factor":32,"low_freq_factor":1,"high_freq_factor":4,"original_max_position_embeddings":8192},
		"tie_word_embeddings":false,"attention_bias":false,"rms_norm_eps":1e-5
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "llama" || cfg.HeadDim != 32 || cfg.TieWordEmbeddings {
		t.Errorf("unexpected llama config: %+v", cfg)
	}
	if cfg.RopeScaling == nil || cfg.RopeScaling.Type != "llama3" || cfg.RopeScaling.Factor != 32 {
		t.Errorf("rope scaling = %+v", cfg.RopeScaling)
	}
	if cfg.RMSNormEps != 1e-5 {
		t.Errorf("rms norm eps = %v", cfg.RMSNormEps)
	}

	// Qwen3 with explicit head_dim and qk norm indicator (model type).
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3",
		"hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,
		"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
		"vocab_size":151936,"max_position_embeddings":40960,"rope_theta":1000000,
		"use_sliding_window":false,"sliding_window":4096,"max_window_layers":28,"tie_word_embeddings":true
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "qwen3" || cfg.HeadDim != 128 || cfg.MaxWindowLayers != 28 || cfg.UseSlidingWindow {
		t.Errorf("unexpected qwen3 config: %+v", cfg)
	}

	// OLMo 2: no input/pre-FF norms, explicit rope theta, untied output.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Olmo2ForCausalLM"],"model_type":"olmo2",
		"hidden_size":2048,"intermediate_size":8192,"num_hidden_layers":16,
		"num_attention_heads":16,"num_key_value_heads":16,
		"vocab_size":100352,"max_position_embeddings":4096,"rope_theta":500000,
		"tie_word_embeddings":false,"attention_bias":false,"rms_norm_eps":1e-6,
		"eos_token_id":100257
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "olmo2" || cfg.Architecture != "Olmo2ForCausalLM" || cfg.TieWordEmbeddings ||
		cfg.RopeTheta != 500000 || cfg.HeadDim != 128 || cfg.NumKVHeads != 16 {
		t.Errorf("unexpected olmo2 config: %+v", cfg)
	}

	// Granite 3.1: scalar multipliers, logits scaling and attention scale.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["GraniteForCausalLM"],"model_type":"granite",
		"hidden_size":2048,"intermediate_size":8192,"num_hidden_layers":40,
		"num_attention_heads":32,"num_key_value_heads":8,
		"vocab_size":49155,"max_position_embeddings":131072,"rope_theta":5000000,
		"embedding_multiplier":12.0,"residual_multiplier":0.22,
		"attention_multiplier":0.015625,"logits_scaling":8.0,
		"rms_norm_eps":1e-5,"tie_word_embeddings":true,"attention_bias":false,
		"eos_token_id":0
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "granite" || cfg.Architecture != "GraniteForCausalLM" ||
		cfg.EmbeddingMultiplier != 12 || cfg.ResidualMultiplier != 0.22 ||
		cfg.AttentionMultiplier != 0.015625 || cfg.LogitsScaling != 8 ||
		cfg.RMSNormEps != 1e-5 || cfg.RopeTheta != 5000000 {
		t.Errorf("unexpected granite config: %+v", cfg)
	}

	// SmolLM3: explicit no_rope_layers array maps 1 -> use RoPE, 0 -> NoPE.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["SmolLM3ForCausalLM"],"model_type":"smollm3",
		"hidden_size":2048,"intermediate_size":11008,"num_hidden_layers":4,
		"num_attention_heads":16,"num_key_value_heads":4,
		"vocab_size":128256,"max_position_embeddings":65536,"rope_theta":5000000,
		"no_rope_layers":[1,0,1,1],"tie_word_embeddings":true
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "smollm3" || len(cfg.UseRopeLayers) != 4 ||
		!cfg.UseRopeLayers[0] || cfg.UseRopeLayers[1] || !cfg.UseRopeLayers[2] || !cfg.UseRopeLayers[3] {
		t.Errorf("unexpected smollm3 config: %+v", cfg)
	}
	// SmolLM3 default pattern without an explicit array: NoPE every 4th layer.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["SmolLM3ForCausalLM"],"model_type":"smollm3",
		"hidden_size":64,"intermediate_size":128,"num_hidden_layers":8,
		"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":100,
		"max_position_embeddings":128
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.UseRopeLayers) != 8 {
		t.Fatalf("smollm3 default no_rope_layers = %v", cfg.UseRopeLayers)
	}
	for i, use := range cfg.UseRopeLayers {
		if want := (i+1)%4 != 0; use != want {
			t.Errorf("smollm3 default layer %d UseRope=%v want %v", i, use, want)
		}
	}

	// Gemma 2: defaults for activation/softcaps/norm/tie.	// Gemma 2: defaults for activation/softcaps/norm/tie.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Gemma2ForCausalLM"],"model_type":"gemma2",
		"hidden_size":2304,"intermediate_size":9216,"num_hidden_layers":26,
		"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,
		"vocab_size":256000,"max_position_embeddings":8192,"rope_theta":10000,
		"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0,
		"query_pre_attn_scalar":256,"sliding_window":4096,"eos_token_id":[1,107]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "gemma2" || cfg.HiddenAct != "gelu_pytorch_tanh" || !cfg.TieWordEmbeddings {
		t.Errorf("unexpected gemma2 config: %+v", cfg)
	}
	if cfg.AttnLogitSoftcap != 50 || cfg.FinalLogitSoftcap != 30 || cfg.QueryPreAttnScalar != 256 || cfg.SlidingWindowPattern != 2 {
		t.Errorf("gemma2 softcaps/sliding = %+v", cfg)
	}
	if !equalInts(cfg.EosTokenIDs, []int{1, 107}) {
		t.Errorf("gemma2 eos = %v", cfg.EosTokenIDs)
	}
	if cfg.AttentionBias {
		t.Error("gemma2 attention_bias should default to false")
	}

	// Gemma 3 multimodal config: language settings come from text_config.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Gemma3ForConditionalGeneration"],"model_type":"gemma3",
		"eos_token_id":106,"bos_token_id":2,
		"text_config":{
			"model_type":"gemma3_text","hidden_size":2560,"intermediate_size":10240,
			"num_hidden_layers":34,"num_attention_heads":8,"num_key_value_heads":4,
			"head_dim":256,"vocab_size":262208,"max_position_embeddings":131072,
			"rope_theta":1000000,"rope_local_base_freq":10000,
			"rope_scaling":{"rope_type":"linear","factor":8.0},
			"sliding_window":1024,"sliding_window_pattern":6,
			"query_pre_attn_scalar":256,"rms_norm_eps":1e-6
		}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "gemma3" || cfg.Architecture != "Gemma3ForConditionalGeneration" {
		t.Errorf("unexpected gemma3 family/arch: %q/%q", cfg.ModelType, cfg.Architecture)
	}
	if cfg.HiddenSize != 2560 || cfg.NumLayers != 34 || cfg.HeadDim != 256 || cfg.VocabSize != 262208 {
		t.Errorf("gemma3 text config not merged: %+v", cfg)
	}
	if !equalInts(cfg.EosTokenIDs, []int{106}) || len(cfg.BosTokenIDs) != 1 || cfg.BosTokenIDs[0] != 2 {
		t.Errorf("gemma3 token ids: eos=%v bos=%v", cfg.EosTokenIDs, cfg.BosTokenIDs)
	}
	if cfg.RopeScaling == nil || cfg.RopeScaling.Type != "linear" || cfg.RopeScaling.Factor != 8 {
		t.Errorf("gemma3 rope scaling = %+v", cfg.RopeScaling)
	}
	if cfg.SlidingWindow != 1024 || cfg.SlidingWindowPattern != 6 || cfg.RopeLocalBaseFreq != 10000 {
		t.Errorf("gemma3 sliding/local rope fields: %+v", cfg)
	}

	// Gemma 3 text-only defaults.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Gemma3ForCausalLM"],"model_type":"gemma3_text",
		"hidden_size":1152,"intermediate_size":6912,"num_hidden_layers":26,
		"num_attention_heads":4,"num_key_value_heads":1,"head_dim":256,
		"vocab_size":262144,"max_position_embeddings":32768,"rope_theta":1000000,
		"rope_local_base_freq":10000,"sliding_window":512,"query_pre_attn_scalar":256
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "gemma3" || cfg.SlidingWindowPattern != 6 || cfg.RopeLocalBaseFreq != 10000 {
		t.Errorf("unexpected gemma3 text defaults: %+v", cfg)
	}
}

// TestParseMistralAndPhi3Configs covers the Mistral/Ministral and
// Phi-3/Phi-3.5/Phi-4/Phi-4-mini configuration surface.
func TestParseMistralAndPhi3Configs(t *testing.T) {
	// Ministral-8B style Mistral config: explicit head_dim and sliding_window.
	cfg, err := parseModelConfig([]byte(`{
		"architectures":["MistralForCausalLM"],"model_type":"mistral",
		"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,
		"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
		"vocab_size":131072,"max_position_embeddings":32768,
		"rope_theta":100000000,"sliding_window":32768,"tie_word_embeddings":false,
		"rms_norm_eps":1e-5
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "mistral" || cfg.Architecture != "MistralForCausalLM" {
		t.Errorf("mistral family/arch = %q/%q", cfg.ModelType, cfg.Architecture)
	}
	if cfg.HeadDim != 128 || cfg.NumKVHeads != 8 || cfg.TieWordEmbeddings || cfg.HiddenAct != "silu" {
		t.Errorf("mistral derived fields: %+v", cfg)
	}
	if !cfg.UseSlidingWindow || cfg.SlidingWindow != 32768 || cfg.RopeTheta != 100000000 || cfg.RMSNormEps != 1e-5 {
		t.Errorf("mistral sliding/rope/norm: %+v", cfg)
	}

	// Mistral sliding window is enabled by default but can be disabled
	// explicitly through use_sliding_window=false.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["MistralForCausalLM"],"model_type":"mistral",
		"hidden_size":4096,"intermediate_size":14336,"num_hidden_layers":32,
		"num_attention_heads":32,"num_key_value_heads":8,"vocab_size":32000,
		"max_position_embeddings":32768,"rope_theta":1000000,
		"sliding_window":4096,"use_sliding_window":false,"tie_word_embeddings":false,
		"rms_norm_eps":1e-5
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.UseSlidingWindow || cfg.SlidingWindow != 4096 || cfg.HeadDim != 128 {
		t.Errorf("mistral explicit use_sliding_window: %+v", cfg)
	}

	// Phi-3-mini: no rope scaling, GQA-less MHA, default rms_norm_eps 1e-5.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Phi3ForCausalLM"],"model_type":"phi3",
		"hidden_size":3072,"intermediate_size":8192,"num_hidden_layers":32,
		"num_attention_heads":32,"num_key_value_heads":32,"vocab_size":32064,
		"max_position_embeddings":4096,"rope_theta":10000,
		"sliding_window":2047,"tie_word_embeddings":false,
		"attention_bias":false,"hidden_act":"silu"
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "phi3" || cfg.Architecture != "Phi3ForCausalLM" || cfg.HeadDim != 96 {
		t.Errorf("phi3-mini family/headDim: %+v", cfg)
	}
	if cfg.RMSNormEps != 1e-5 || !cfg.UseSlidingWindow || cfg.SlidingWindow != 2047 {
		t.Errorf("phi3-mini defaults: %+v", cfg)
	}
	if cfg.TieWordEmbeddings || cfg.RopeScaling != nil || cfg.PartialRotaryFactor != 1.0 {
		t.Errorf("phi3-mini flags: %+v", cfg)
	}

	// Phi-4-mini: partial rotary LongRoPE with original max positions, tied
	// embeddings and a large sliding window.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Phi3ForCausalLM"],"model_type":"phi3",
		"hidden_size":3072,"intermediate_size":8192,"num_hidden_layers":32,
		"num_attention_heads":24,"num_key_value_heads":8,"vocab_size":200064,
		"max_position_embeddings":131072,"original_max_position_embeddings":4096,
		"partial_rotary_factor":0.75,"rope_theta":10000,
		"rope_scaling":{"type":"longrope","short_factor":[1,1,1,1],"long_factor":[1,1.1,1.2,1.3]},
		"sliding_window":262144,"tie_word_embeddings":true,
		"attention_bias":false,"hidden_act":"silu"
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.HeadDim != 128 || cfg.NumKVHeads != 8 || cfg.PartialRotaryFactor != 0.75 {
		t.Errorf("phi4-mini dimensions: %+v", cfg)
	}
	rs := cfg.RopeScaling
	if rs == nil || rs.Type != "longrope" || rs.OriginalMaxPosition != 4096 || !rs.OriginalExplicit {
		t.Fatalf("phi4-mini rope scaling = %+v", rs)
	}
	if len(rs.ShortFactor) != 4 || len(rs.LongFactor) != 4 || rs.ShortFactor[0] != 1 || rs.LongFactor[3] != 1.3 {
		t.Errorf("phi4-mini longrope factors = short %v long %v", rs.ShortFactor, rs.LongFactor)
	}
	if cfg.SlidingWindow != 262144 || !cfg.UseSlidingWindow || !cfg.TieWordEmbeddings {
		t.Errorf("phi4-mini sliding/tie: %+v", cfg)
	}

	// original_max_position_embeddings may also live inside rope_scaling.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Phi3ForCausalLM"],"model_type":"phi3",
		"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,
		"num_attention_heads":4,"vocab_size":100,"max_position_embeddings":8192,
		"rope_scaling":{"type":"longrope","original_max_position_embeddings":2048,
			"short_factor":[1,1,1,1],"long_factor":[2,2,2,2]}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RopeScaling == nil || cfg.RopeScaling.OriginalMaxPosition != 2048 {
		t.Errorf("rope_scaling original_max_position_embeddings = %+v", cfg.RopeScaling)
	}

	// Phi-4: plain RoPE at theta 250000, GQA 40/10, no sliding window.
	cfg, err = parseModelConfig([]byte(`{
		"architectures":["Phi3ForCausalLM"],"model_type":"phi3",
		"hidden_size":5120,"intermediate_size":17920,"num_hidden_layers":40,
		"num_attention_heads":40,"num_key_value_heads":10,"vocab_size":100352,
		"max_position_embeddings":16384,"original_max_position_embeddings":16384,
		"rope_theta":250000,"tie_word_embeddings":false,"attention_bias":false
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.HeadDim != 128 || cfg.NumKVHeads != 10 || cfg.RopeScaling != nil || cfg.SlidingWindow != 0 {
		t.Errorf("phi4 config: %+v", cfg)
	}
	if cfg.RopeTheta != 250000 || cfg.MaxPosition != 16384 || cfg.HiddenAct != "silu" {
		t.Errorf("phi4 rope/max/act: %+v", cfg)
	}
}

// TestLongRoPE verifies LongRoPE inverse frequencies and attention scaling
// against transformers 4.52.4 / Phi-4-mini checkpoint values.
func TestLongRoPE(t *testing.T) {
	if got, want := longropeAttentionScale(131072, 4096), float32(1.1902380714238083); math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("longrope attention scale = %v, want %v", got, want)
	}
	if longropeAttentionScale(131072, 131072) != 1 || longropeAttentionScale(4096, 131072) != 1 {
		t.Error("longrope attention scale should be 1 when max_pos <= original_max_pos")
	}

	shortInv, err := computeLongropeInvFreq(10000, 8, []float64{1.0, 1.5, 2.0, 2.5})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{1.0, 0.06666666666666667, 0.005, 0.0004}; !almostEqualSlice(shortInv, want, 1e-6) {
		t.Errorf("short inv = %v, want %v", shortInv, want)
	}
	longInv, err := computeLongropeInvFreq(10000, 8, []float64{2.0, 2.5, 3.0, 3.5})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{0.5, 0.04, 0.0033333333333333335, 0.00028571428571428574}; !almostEqualSlice(longInv, want, 1e-6) {
		t.Errorf("long inv = %v, want %v", longInv, want)
	}

	// Real Phi-4-mini factors (48 entries for rotary dim 96).
	phi4MiniShort := make([]float64, 48)
	for i := range phi4MiniShort {
		phi4MiniShort[i] = 1.0
	}
	phi4MiniLong := []float64{
		1, 1.118320672, 1.250641126, 1.398617824, 1.564103225, 1.74916897, 1.956131817, 2.187582649,
		2.446418898, 2.735880826, 3.059592084, 3.421605075, 3.826451687, 4.279200023, 4.785517845,
		5.351743533, 5.984965424, 6.693110555, 7.485043894, 8.370679318, 9.36110372, 10.4687158,
		11.70738129, 13.09260651, 14.64173252, 16.37415215, 18.31155283, 20.47818807, 22.90118105,
		25.61086418, 28.64115884, 32.03, 32.1, 32.13, 32.23, 32.6, 32.61, 32.64, 32.66, 32.7, 32.71,
		32.93, 32.97, 33.28, 33.49, 33.5, 44.16, 47.77,
	}
	shortInv, err = computeLongropeInvFreq(10000, 96, phi4MiniShort)
	if err != nil {
		t.Fatal(err)
	}
	if len(shortInv) != 48 || !almostEqualSlice(shortInv[:3], []float64{1.0, 0.8254041852680185, 0.6812920690579614}, 1e-6) ||
		!almostEqualSlice(shortInv[46:], []float64{0.0001467799267622069, 0.00012115276586285887}, 1e-6) {
		t.Errorf("phi4-mini short inv = %v", shortInv)
	}
	longInv, err = computeLongropeInvFreq(10000, 96, phi4MiniLong)
	if err != nil {
		t.Fatal(err)
	}
	if len(longInv) != 48 || !almostEqualSlice(longInv[:3], []float64{1.0, 0.738074691753546, 0.5447542503555582}, 1e-6) ||
		!almostEqualSlice(longInv[46:], []float64{3.3238208053035984e-06, 2.536168429199474e-06}, 1e-6) {
		t.Errorf("phi4-mini long inv = %v", longInv)
	}

	if _, err := computeLongropeInvFreq(10000, 8, []float64{1, 2}); err == nil {
		t.Error("longrope with wrong factor count accepted")
	}
	if _, err := computeLongropeInvFreq(10000, 8, []float64{1, 0, 1, 1}); err == nil {
		t.Error("longrope with zero factor accepted")
	}
}

func TestParseModelConfigErrors(t *testing.T) {
	for _, s := range []string{`not json`, `{"architectures":["UnknownForCausalLM"],"model_type":"unknown"}`} {
		if _, err := parseModelConfig([]byte(s)); err == nil {
			t.Errorf("config %q parsed without error", s)
		}
	}
	invalids := []string{
		`{"architectures":["LlamaForCausalLM"],"hidden_size":0,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":100}`,
		`{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":3,"vocab_size":100}`,
		`{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":63,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":7,"vocab_size":100}`,
		`{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":100,"rope_scaling":{"rope_type":"dynamic","factor":2}}`,
		`{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":100,"rope_scaling":{"rope_type":"linear"}}`,
		`{"architectures":["Phi3ForCausalLM"],"model_type":"phi3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":100,"rope_scaling":{"type":"longrope","short_factor":[1,1,1,1]}}`,
		`{"architectures":["Phi3ForCausalLM"],"model_type":"phi3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"vocab_size":100,"rope_scaling":{"type":"longrope","long_factor":[1,1,1,1]}}`,
		`{"architectures":["Phi3ForCausalLM"],"model_type":"phi3","hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":16,"partial_rotary_factor":0.5625,"vocab_size":100}`,
	}
	for _, s := range invalids {
		if _, err := parseModelConfig([]byte(s)); err == nil {
			t.Errorf("invalid config parsed without error: %s", s)
		}
	}
}

func almostEqualSlice(got []float64, want []float64, tol float64) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tol*math.Max(1, math.Abs(want[i])) {
			return false
		}
	}
	return true
}

// Reference values generated with transformers 4.52.4 ROPE_INIT_FUNCTIONS.
func TestRopeInvFreq(t *testing.T) {
	// default: theta=10000, dim=8
	inv, scale, err := computeRopeInvFreq(10000, 8, nil, 4096)
	if err != nil {
		t.Fatal(err)
	}
	if scale != 1 || !almostEqualSlice(inv, []float64{1.0, 0.10000000149, 0.009999999776, 0.001000000047}, 1e-5) {
		t.Errorf("default rope: %v scale %v", inv, scale)
	}
	// linear: theta=1e6, factor 8, dim=8
	inv, scale, err = computeRopeInvFreq(1000000, 8, &ropeScaling{Type: "linear", Factor: 8}, 131072)
	if err != nil {
		t.Fatal(err)
	}
	if scale != 1 || !almostEqualSlice(inv, []float64{0.125, 0.003952847328, 0.000125000006, 3.952847e-06}, 1e-5) {
		t.Errorf("linear rope: %v scale %v", inv, scale)
	}
	// llama3: theta=500000, dim=8, factor 32, old context 8192
	inv, scale, err = computeRopeInvFreq(500000, 8, &ropeScaling{
		Type: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPosition: 8192, OriginalExplicit: true,
	}, 131072)
	if err != nil {
		t.Fatal(err)
	}
	if scale != 1 || !almostEqualSlice(inv, []float64{1.0, 0.037606030703, 0.000429556705, 1.661967e-06}, 1e-5) {
		t.Errorf("llama3 rope: %v scale %v", inv, scale)
	}
	// yarn: max_pos=40960, original=32768 (factor becomes 40960/32768), dim=8
	inv, scale, err = computeRopeInvFreq(1000000, 8, &ropeScaling{
		Type: "yarn", Factor: 4, OriginalMaxPosition: 32768, OriginalExplicit: true, BetaFast: 32, BetaSlow: 1,
	}, 40960)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(scale)-1.022314355131) > 1e-4 || !almostEqualSlice(inv, []float64{1.0, 0.031622778624, 0.000899999985, 2.5298221e-05}, 1e-5) {
		t.Errorf("yarn rope: %v scale %v", inv, scale)
	}
	// yarn with mscale / mscale_all_dim.
	inv, scale, err = computeRopeInvFreq(1000000, 8, &ropeScaling{
		Type: "yarn", Factor: 4, BetaFast: 32, BetaSlow: 1, Mscale: ptrFloat(1.0), MscaleAllDim: ptrFloat(0.5),
	}, 40960)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(scale)-1.06482162537) > 1e-4 || !almostEqualSlice(inv, []float64{1.0, 0.031622778624, 0.000625000044, 7.905694e-06}, 1e-5) {
		t.Errorf("yarn mscale rope: %v scale %v", inv, scale)
	}
	// invalid settings.
	if _, _, err := computeRopeInvFreq(10000, 8, &ropeScaling{Type: "linear", Factor: 0}, 4096); err == nil {
		t.Error("linear factor 0 accepted")
	}
	if _, _, err := computeRopeInvFreq(10000, 8, &ropeScaling{Type: "llama3", Factor: 0, OriginalMaxPosition: 8192}, 4096); err == nil {
		t.Error("llama3 factor 0 accepted")
	}
	if _, _, err := computeRopeInvFreq(10000, 8, &ropeScaling{Type: "bogus"}, 4096); err == nil {
		t.Error("bogus rope type accepted")
	}
}

func ptrFloat(v float64) *float64 { return &v }

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestArchitectureRegistry(t *testing.T) {
	got := supportedModelTypes()
	want := []string{"gemma2", "gemma3", "granite", "llama", "minimax_m2", "mistral", "muse_glimmer", "nanbeige", "olmo2", "phi3", "qwen2", "qwen3", "qwen3_moe", "smollm3"}
	if len(got) != len(want) {
		t.Fatalf("supportedModelTypes = %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("supportedModelTypes = %v, want %v", got, want)
		}
	}
	for _, fam := range want {
		if _, ok := architectureBuilderFor(fam); !ok {
			t.Errorf("no builder registered for %q", fam)
		}
	}
	if _, ok := architectureBuilderFor("not-a-model"); ok {
		t.Error("builder found for unregistered family")
	}
	defer func() {
		if recover() == nil {
			t.Error("duplicate registerArchitecture did not panic")
		}
	}()
	registerArchitecture("qwen2", buildDenseModel)
}
