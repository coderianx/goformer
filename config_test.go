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

	// Gemma 2: defaults for activation/softcaps/norm/tie.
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
	want := []string{"gemma2", "gemma3", "llama", "qwen2", "qwen3"}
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
