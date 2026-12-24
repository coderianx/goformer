package goformer

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type stEntry struct {
	name  string
	shape []int
	vals  []float32
}

// writeSafetensors writes a minimal safetensors file for tests. The payload is
// not force-aligned, which also exercises the unaligned tensor copy path.
func writeSafetensors(t *testing.T, path string, entries []stEntry, dtype string) {
	t.Helper()
	header := make(map[string]any, len(entries))
	var payload bytes.Buffer
	for _, e := range entries {
		start := payload.Len()
		for _, v := range e.vals {
			switch dtype {
			case "F32":
				_ = binary.Write(&payload, binary.LittleEndian, math.Float32bits(v))
			case "BF16":
				_ = binary.Write(&payload, binary.LittleEndian, uint16(math.Float32bits(v)>>16))
			default:
				t.Fatalf("unsupported test dtype %q", dtype)
			}
		}
		end := payload.Len()
		header[e.name] = map[string]any{
			"dtype":        dtype,
			"shape":        e.shape,
			"data_offsets": []int{start, end},
		}
	}
	hb, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(hb)))
	buf.Write(hb)
	buf.Write(payload.Bytes())
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

const (
	synthVocab  = 320
	synthHidden = 32
	synthInter  = 48
	synthLayers = 2
	synthHeads  = 2
	synthKV     = 1
	synthMaxPos = 64
)

// writeSyntheticTokenizer writes a byte-level tokenizer (one token per UTF-8
// byte) with a few added special tokens and a simple chat template.
func writeSyntheticTokenizer(t *testing.T, dir string) {
	t.Helper()
	vocab := make(map[string]int, 256)
	for b := 0; b < 256; b++ {
		vocab[string(byteLevelEncodeTable[b])] = b
	}
	tokJSON := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 256, "content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
			{"id": 257, "content": "<|im_end|>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
			{"id": 258, "content": "<|bos|>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
		},
		"normalizer": nil,
		"pre_tokenizer": map[string]any{
			"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
		},
		"post_processor": map[string]any{
			"type": "TemplateProcessing",
			"single": []any{
				map[string]any{"SpecialToken": map[string]any{"id": "<|bos|>", "type_id": 0}},
				map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}},
			},
			"pair": []any{},
			"special_tokens": map[string]any{
				"<|bos|>": map[string]any{"id": "<|bos|>", "ids": []int{258}, "tokens": []string{"<|bos|>"}},
			},
		},
		"decoder": map[string]any{
			"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
		},
		"model": map[string]any{
			"type": "BPE", "vocab": vocab, "merges": []any{},
		},
	}
	writeJSON(t, filepath.Join(dir, "tokenizer.json"), tokJSON)
	tokCfg := map[string]any{
		"bos_token":                    "<|bos|>",
		"eos_token":                    "<|im_end|>",
		"added_tokens_decoder":         map[string]any{},
		"clean_up_tokenization_spaces": false,
		"chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}" +
			"{% if add_generation_prompt %}assistant: {% endif %}",
	}
	writeJSON(t, filepath.Join(dir, "tokenizer_config.json"), tokCfg)
}

// writeSyntheticModelDir creates a small but complete model directory for the
// given architecture family ("qwen2", "llama", "qwen3", "gemma2", "gemma3cg",
// "mistral" or "phi3") with deterministic random weights in the given
// safetensors dtype.
func writeSyntheticModelDir(t *testing.T, family, dtype string) string {
	t.Helper()
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(7, 11))
	randMat := func(rows, cols int, scale float64) []float32 {
		out := make([]float32, rows*cols)
		for i := range out {
			out[i] = float32(rng.NormFloat64() * scale)
		}
		return out
	}
	randVec := func(n int, center float64, scale float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(center + rng.NormFloat64()*scale)
		}
		return out
	}

	headDim := 12
	isGemma := family == "gemma2" || family == "gemma3cg"
	if family == "qwen3" || family == "qwen3_moe" || family == "nanbeige" || family == "minimax_m2" || family == "muse_glimmer" || family == "gemma3cg" || family == "phi3" {
		headDim = 16 // deliberately differs from hidden_size/num_attention_heads
	}
	const moeExperts = 4
	const moeTopK = 2
	const moeInter = 24
	qDim := synthHeads * headDim
	kvDim := synthKV * headDim

	prefix := "model."
	if family == "gemma3cg" {
		prefix = "language_model.model."
	}
	if family == "muse_glimmer" {
		prefix = "model.language_model."
	}
	var entries []stEntry
	add := func(suffix string, shape []int, vals []float32) {
		entries = append(entries, stEntry{name: prefix + suffix, shape: shape, vals: vals})
	}
	normVec := func(n int) []float32 {
		if isGemma {
			return randVec(n, 0, 0.1) // Gemma norms use (1 + weight)
		}
		return randVec(n, 1, 0.1)
	}
	layerNormVec := func(n int) []float32 {
		if isGemma || family == "muse_glimmer" {
			return randVec(n, 0, 0.1) // centered norms use (1 + weight)
		}
		return randVec(n, 1, 0.1)
	}

	add("embed_tokens.weight", []int{synthVocab, synthHidden}, randMat(synthVocab, synthHidden, 0.08))
	add("norm.weight", []int{synthHidden}, normVec(synthHidden))
	for i := 0; i < synthLayers; i++ {
		p := "layers." + itoa(i) + "."
		if family != "olmo2" {
			add(p+"input_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
		}
		add(p+"post_attention_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
		if family == "olmo2" {
			add(p+"post_feedforward_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
		}
		if family == "muse_glimmer" {
			add(p+"pre_feedforward_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
			add(p+"post_feedforward_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
		}
		if isGemma {
			add(p+"pre_feedforward_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
			add(p+"post_feedforward_layernorm.weight", []int{synthHidden}, layerNormVec(synthHidden))
		}
		if family == "phi3" {
			// Phi-3/Phi-4 use fused qkv_proj and gate_up_proj weights.
			add(p+"self_attn.qkv_proj.weight", []int{qDim + 2*kvDim, synthHidden}, randMat(qDim+2*kvDim, synthHidden, 0.06))
			add(p+"self_attn.o_proj.weight", []int{synthHidden, qDim}, randMat(synthHidden, qDim, 0.06))
			add(p+"mlp.gate_up_proj.weight", []int{2 * synthInter, synthHidden}, randMat(2*synthInter, synthHidden, 0.06))
			add(p+"mlp.down_proj.weight", []int{synthHidden, synthInter}, randMat(synthHidden, synthInter, 0.06))
		} else {
			add(p+"self_attn.q_proj.weight", []int{qDim, synthHidden}, randMat(qDim, synthHidden, 0.06))
			add(p+"self_attn.k_proj.weight", []int{kvDim, synthHidden}, randMat(kvDim, synthHidden, 0.06))
			add(p+"self_attn.v_proj.weight", []int{kvDim, synthHidden}, randMat(kvDim, synthHidden, 0.06))
			add(p+"self_attn.o_proj.weight", []int{synthHidden, qDim}, randMat(synthHidden, qDim, 0.06))
			if family == "qwen2" {
				add(p+"self_attn.q_proj.bias", []int{qDim}, randVec(qDim, 0, 0.02))
				add(p+"self_attn.k_proj.bias", []int{kvDim}, randVec(kvDim, 0, 0.02))
				add(p+"self_attn.v_proj.bias", []int{kvDim}, randVec(kvDim, 0, 0.02))
			}
			if family == "qwen3" || family == "qwen3_moe" || family == "gemma3cg" {
				add(p+"self_attn.q_norm.weight", []int{headDim}, normVec(headDim))
				add(p+"self_attn.k_norm.weight", []int{headDim}, normVec(headDim))
			} else if family == "olmo2" {
				add(p+"self_attn.q_norm.weight", []int{qDim}, normVec(qDim))
				add(p+"self_attn.k_norm.weight", []int{kvDim}, normVec(kvDim))
			} else if family == "minimax_m2" {
				// MiniMax-M2 uses full-width Q/K RMSNorm weights.
				add(p+"self_attn.q_norm.weight", []int{qDim}, normVec(qDim))
				add(p+"self_attn.k_norm.weight", []int{kvDim}, normVec(kvDim))
			}
			if family == "muse_glimmer" {
				add(p+"self_attn.gate_proj.weight", []int{qDim, synthHidden}, randMat(qDim, synthHidden, 0.06))
			}
			if family == "qwen3_moe" {
				add(p+"mlp.gate.weight", []int{moeExperts, synthHidden}, randMat(moeExperts, synthHidden, 0.1))
				for e := 0; e < moeExperts; e++ {
					ep := p + "mlp.experts." + itoa(e) + "."
					add(ep+"gate_proj.weight", []int{moeInter, synthHidden}, randMat(moeInter, synthHidden, 0.06))
					add(ep+"up_proj.weight", []int{moeInter, synthHidden}, randMat(moeInter, synthHidden, 0.06))
					add(ep+"down_proj.weight", []int{synthHidden, moeInter}, randMat(synthHidden, moeInter, 0.06))
				}
			} else if family == "minimax_m2" {
				// Official MiniMax-M2 safetensors layout (BF16/FP32 variant).
				add(p+"block_sparse_moe.gate.weight", []int{moeExperts, synthHidden}, randMat(moeExperts, synthHidden, 0.1))
				add(p+"block_sparse_moe.e_score_correction_bias", []int{moeExperts}, randVec(moeExperts, 0, 0.05))
				for e := 0; e < moeExperts; e++ {
					ep := p + "block_sparse_moe.experts." + itoa(e) + "."
					add(ep+"w1.weight", []int{moeInter, synthHidden}, randMat(moeInter, synthHidden, 0.06))
					add(ep+"w3.weight", []int{moeInter, synthHidden}, randMat(moeInter, synthHidden, 0.06))
					add(ep+"w2.weight", []int{synthHidden, moeInter}, randMat(synthHidden, moeInter, 0.06))
				}
			} else {
				add(p+"mlp.gate_proj.weight", []int{synthInter, synthHidden}, randMat(synthInter, synthHidden, 0.06))
				add(p+"mlp.up_proj.weight", []int{synthInter, synthHidden}, randMat(synthInter, synthHidden, 0.06))
				add(p+"mlp.down_proj.weight", []int{synthHidden, synthInter}, randMat(synthHidden, synthInter, 0.06))
			}
		}
	}
	textConfig := map[string]any{
		"hidden_size":             synthHidden,
		"intermediate_size":       synthInter,
		"num_hidden_layers":       synthLayers,
		"num_attention_heads":     synthHeads,
		"num_key_value_heads":     synthKV,
		"head_dim":                headDim,
		"vocab_size":              synthVocab,
		"max_position_embeddings": synthMaxPos,
		"rms_norm_eps":            1e-5,
		"rope_theta":              10000.0,
		"tie_word_embeddings":     true,
		"attention_bias":          family == "qwen2",
		"bos_token_id":            258,
		"eos_token_id":            319,
		"pad_token_id":            0,
	}
	var config map[string]any
	switch family {
	case "qwen2":
		textConfig["architectures"] = []string{"Qwen2ForCausalLM"}
		textConfig["model_type"] = "qwen2"
		config = textConfig
	case "llama":
		textConfig["architectures"] = []string{"LlamaForCausalLM"}
		textConfig["model_type"] = "llama"
		textConfig["tie_word_embeddings"] = false
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "qwen3":
		textConfig["architectures"] = []string{"Qwen3ForCausalLM"}
		textConfig["model_type"] = "qwen3"
		textConfig["rope_theta"] = 1000000.0
		config = textConfig
	case "qwen3_moe":
		textConfig["architectures"] = []string{"Qwen3MoeForCausalLM"}
		textConfig["model_type"] = "qwen3_moe"
		textConfig["rope_theta"] = 1000000.0
		textConfig["tie_word_embeddings"] = false
		textConfig["num_experts"] = moeExperts
		textConfig["num_experts_per_tok"] = moeTopK
		textConfig["moe_intermediate_size"] = moeInter
		textConfig["decoder_sparse_step"] = 1
		textConfig["mlp_only_layers"] = []int{}
		textConfig["norm_topk_prob"] = true
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "nanbeige":
		textConfig["architectures"] = []string{"NanbeigeForCausalLM"}
		textConfig["model_type"] = "nanbeige"
		textConfig["tie_word_embeddings"] = false
		textConfig["rope_theta"] = 120000000.0
		textConfig["num_loops"] = 2
		textConfig["skip_loop_final_norm"] = false
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "minimax_m2":
		textConfig["architectures"] = []string{"MiniMaxM2ForCausalLM"}
		textConfig["model_type"] = "minimax_m2"
		textConfig["tie_word_embeddings"] = false
		textConfig["rope_theta"] = 5000000.0
		textConfig["intermediate_size"] = moeInter
		textConfig["rotary_dim"] = headDim / 2
		textConfig["num_local_experts"] = moeExperts
		textConfig["num_experts_per_tok"] = moeTopK
		textConfig["scoring_func"] = "sigmoid"
		textConfig["use_routing_bias"] = true
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "muse_glimmer":
		textCfg := map[string]any{
			"model_type":              "muse_glimmer_text",
			"hidden_size":             synthHidden,
			"intermediate_size":       synthInter,
			"num_hidden_layers":       synthLayers,
			"num_attention_heads":     synthHeads,
			"num_key_value_heads":     synthKV,
			"head_dim":                headDim,
			"vocab_size":              synthVocab,
			"max_position_embeddings": synthMaxPos,
			"rms_norm_eps":            1e-5,
			"post_norm_eps":           1e-8,
			"rope_parameters":         map[string]any{"rope_theta": 500000.0, "rope_type": "default"},
			"sliding_window":          4,
			"layer_types":             []string{"sliding_attention", "full_attention"},
			"layer_rope_theta":        []float64{500000, 0},
			"qk_scale_factor":         3.87,
			"output_multiplier":       0.5,
			"final_logit_softcapping": 20.0,
			"hidden_activation":       "silu",
			"tie_word_embeddings":     false,
			"attention_bias":          false,
		}
		config = map[string]any{
			"architectures": []string{"MuseGlimmerForConditionalGeneration"},
			"model_type":    "muse_glimmer",
			"bos_token_id":  258,
			"eos_token_id":  319,
			"pad_token_id":  0,
			"text_config":   textCfg,
		}
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
		entries = append(entries, stEntry{name: "model.vision_tower.dummy.weight", shape: []int{2, 2}, vals: []float32{1, 2, 3, 4}})
	case "gemma2":
		textConfig["architectures"] = []string{"Gemma2ForCausalLM"}
		textConfig["model_type"] = "gemma2"
		textConfig["hidden_activation"] = "gelu_pytorch_tanh"
		textConfig["query_pre_attn_scalar"] = 16.0
		textConfig["attn_logit_softcapping"] = 50.0
		textConfig["final_logit_softcapping"] = 30.0
		textConfig["sliding_window"] = 4
		config = textConfig
	case "mistral":
		textConfig["architectures"] = []string{"MistralForCausalLM"}
		textConfig["model_type"] = "mistral"
		textConfig["tie_word_embeddings"] = false
		textConfig["rope_theta"] = 1000000.0
		textConfig["sliding_window"] = 4
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "phi3":
		textConfig["architectures"] = []string{"Phi3ForCausalLM"}
		textConfig["model_type"] = "phi3"
		textConfig["tie_word_embeddings"] = false
		textConfig["hidden_act"] = "silu"
		textConfig["partial_rotary_factor"] = 0.75 // rotary dim 12 = 3/4 of head_dim 16
		textConfig["sliding_window"] = 4
		textConfig["original_max_position_embeddings"] = 16
		textConfig["rope_scaling"] = map[string]any{
			"type":         "longrope",
			"short_factor": []float64{1.0, 1.02, 1.04, 1.06, 1.08, 1.1},
			"long_factor":  []float64{1.0, 1.5, 2.0, 2.5, 3.0, 3.5},
		}
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "olmo2":
		textConfig["architectures"] = []string{"Olmo2ForCausalLM"}
		textConfig["model_type"] = "olmo2"
		textConfig["tie_word_embeddings"] = false
		textConfig["rope_theta"] = 500000.0
		config = textConfig
		entries = append(entries, stEntry{name: "lm_head.weight", shape: []int{synthVocab, synthHidden}, vals: randMat(synthVocab, synthHidden, 0.06)})
	case "granite":
		textConfig["architectures"] = []string{"GraniteForCausalLM"}
		textConfig["model_type"] = "granite"
		textConfig["embedding_multiplier"] = 2.0
		textConfig["residual_multiplier"] = 0.5
		textConfig["attention_multiplier"] = 0.0625
		textConfig["logits_scaling"] = 4.0
		textConfig["rope_theta"] = 5000000.0
		config = textConfig
	case "smollm3":
		textConfig["architectures"] = []string{"SmolLM3ForCausalLM"}
		textConfig["model_type"] = "smollm3"
		textConfig["no_rope_layers"] = []int{1, 0}
		textConfig["rope_theta"] = 5000000.0
		config = textConfig
	case "gemma3cg":
		textCfg := map[string]any{
			"model_type":              "gemma3_text",
			"hidden_size":             synthHidden,
			"intermediate_size":       synthInter,
			"num_hidden_layers":       synthLayers,
			"num_attention_heads":     synthHeads,
			"num_key_value_heads":     synthKV,
			"head_dim":                headDim,
			"vocab_size":              synthVocab,
			"max_position_embeddings": synthMaxPos,
			"rms_norm_eps":            1e-5,
			"rope_theta":              1000000.0,
			"rope_local_base_freq":    10000.0,
			"rope_scaling":            map[string]any{"rope_type": "linear", "factor": 2.0},
			"hidden_activation":       "gelu_pytorch_tanh",
			"query_pre_attn_scalar":   16.0,
			"sliding_window":          4,
			"sliding_window_pattern":  2,
			"tie_word_embeddings":     true,
			"attention_bias":          false,
		}
		config = map[string]any{
			"architectures": []string{"Gemma3ForConditionalGeneration"},
			"model_type":    "gemma3",
			"bos_token_id":  258,
			"eos_token_id":  319,
			"pad_token_id":  0,
			"text_config":   textCfg,
		}
		// Unrelated vision weights must simply be ignored.
		entries = append(entries, stEntry{name: "vision_tower.dummy.weight", shape: []int{2, 2}, vals: []float32{1, 2, 3, 4}})
	}

	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), entries, dtype)
	writeJSON(t, filepath.Join(dir, "config.json"), config)
	writeJSON(t, filepath.Join(dir, "generation_config.json"), map[string]any{
		"eos_token_id": 319,
		"pad_token_id": 0,
		"do_sample":    false,
	})
	writeSyntheticTokenizer(t, dir)
	return dir
}

func itoa(n int) string {
	if n < 10 {
		return string(rune('0' + n))
	}
	return string(rune('0'+n/10)) + string(rune('0'+n%10))
}
