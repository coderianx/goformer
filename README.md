# Goformer

[![Go Reference](https://pkg.go.dev/badge/github.com/coderianx/goformer.svg)](https://pkg.go.dev/github.com/coderianx/goformer)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Goformer is a pure Go inference library that runs Hugging Face language models directly, without Python and without CGO. Choose the CPU (always available) or an optional CUDA GPU, and load any supported model by its Hugging Face ID. Goformer downloads the files from the Hugging Face Hub (or reads them from its cache), loads the tokenizer and the model on the requested device, applies the chat template and generates text.

```go
tokenizer, err := goformer.AutoTokenizer.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")
model, err := goformer.AutoModelForCausalLM.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")

// Or run the same model on an NVIDIA GPU:
model, err = goformer.AutoModelForCausalLM.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct",
	goformer.WithDevice("cuda"))
```

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Devices: CPU and CUDA GPU](#devices-cpu-and-cuda-gpu)
- [Supported Models](#supported-models)
- [Verified Models and Performance](#verified-models-and-performance)
- [Generation Options](#generation-options)
- [Continuous Batching Engine (Paged KV Cache)](#continuous-batching-engine-paged-kv-cache)
- [Loading Options](#loading-options)
- [API Summary](#api-summary)
- [Runtime and Architecture Notes](#runtime-and-architecture-notes)
- [Limitations](#limitations)
- [Testing](#testing)
- [Examples](#examples)
- [Contributing and Architecture](#contributing-and-architecture)
- [License](#license)

## Features

- **Pure Go, no CGO**: builds with a single `go build`; no Python, PyTorch, CUDA toolkit or C compiler required. CPU inference works everywhere; CUDA is loaded dynamically at runtime through the NVIDIA driver.
- **Transformers-style API**: `AutoTokenizer.FromPretrained`, `AutoModelForCausalLM.FromPretrained`, `ApplyChatTemplate`, `Generate`, `Decode`, plus an optional `Engine` for continuous batching over a paged KV cache.
- **CPU or GPU, your choice**: `WithDevice("cpu" | "cuda" | "cuda:N" | "auto")`. The same model code runs on both backends; CPU is the default.
- **Hugging Face Hub integration**: automatic download by model ID, caching, reuse, sharded (`model.safetensors.index.json`) and single-file `safetensors` support, GGUF files via `WithGGUFFile` (or a direct local `.gguf` path), and resumable downloads using HTTP Range.
- **Quantized weights and GGUF loading**: read GGUF v2/v3 files directly with memory-mapped weights. Supported quant formats: **Q4_0, Q4_1, Q5_0, Q5_1, Q8_0** (32-element blocks) and **Q4_K, Q5_K, Q6_K** (256-element super-blocks), plus F32/F16/BF16. This covers common **Q4_K_M, Q5_K_M, Q6_K and Q8_0** GGUF files from Qwen, Qwen3-MoE, Nanbeige, MiniMax-M2, Muse Glimmer, Llama, Mistral, Gemma, Phi-3/3.5/Phi-4-mini/Phi-4, OLMo 2, Granite 3.x, SmolLM3 and their quantized derivatives. Quantized weights stay compressed in RAM and VRAM; CPU and CUDA linear/embedding kernels dequantize on the fly.
- **Supported architectures**:
  - Qwen2 / Qwen2.5 (`Qwen2ForCausalLM`)
  - Llama 3.x / 3.2 (`LlamaForCausalLM`; `llama3`, `linear` and `yarn` RoPE scaling)
  - Qwen3 (`Qwen3ForCausalLM`; thinking mode can be disabled through a template variable)
  - Qwen3-MoE (`Qwen3MoeForCausalLM`; sparse mixture-of-experts with 128 routed experts, top-8 routing, normalized router weights and optional dense layers via `mlp_only_layers`/`decoder_sparse_step`)
  - Nanbeige 4.3 (`NanbeigeForCausalLM`; looped decoder reusing physical layer weights across `num_loops` passes, with an optional norm between loops and separate KV slots per loop)
  - MiniMax-M2 (`MiniMaxM2ForCausalLM`; sparse MoE with sigmoid routing and `e_score_correction_bias`, full-width Q/K RMSNorm and partial RoPE)
  - Muse Glimmer (`MuseGlimmerForConditionalGeneration`; text decoder of the multimodal checkpoint: centered pre/post norms, weightless QK norm with Q scale factor, attention output gate, sliding/RoPE vs full/NoPE layers, logit multiplier and tanh softcap)
  - Gemma 2 (`Gemma2ForCausalLM`)
  - Gemma 3 (`Gemma3ForCausalLM`, and the language-model part of `Gemma3ForConditionalGeneration` for 4B+ multimodal checkpoints)
  - Mistral / Ministral (`MistralForCausalLM`; sliding-window attention and GQA)
  - Phi-3 / Phi-3.5 / Phi-4-mini / Phi-4 (`Phi3ForCausalLM`; fused QKV and gate/up projections, sliding-window attention, partial rotary embeddings and LongRoPE short/long context switching with automatic KV-cache rebuild)
  - OLMo 2 (`Olmo2ForCausalLM`; full-width Q/K RMSNorm, post-attention and post-FFN RMSNorm, no pre-norm)
  - Granite 3.x (`GraniteForCausalLM`; embedding, attention, residual and logits multipliers)
  - SmolLM3 (`SmolLM3ForCausalLM`; per-layer RoPE / NoPE selection via `no_rope_layers`)
- **Batched prefill**: prompt tokens are processed in chunks on both backends. The CPU chunked path reuses every weight row across tokens; the CUDA path uses tiled bf16 GEMM kernels (up to 16 tokens per chunk).
- **Continuous batching with paged KV cache**: `model.NewEngine(...)` (or `goformer.NewEngine(model, ...)`) schedules concurrent requests on one scheduler goroutine. Prompt prefill chunks and single-token decode steps are batched together across active sequences; each sequence has a block table backed by an on-demand physical page allocator, so finished sequences return pages to the shared pool immediately. Works on CPU and CUDA (including quantized GGUF weights) with clear `KV cache exhausted` errors and LongRoPE boundary rebuilds.
- **Fast tokenizer**: `tokenizer.json` (BPE) support; byte-level (Qwen/Qwen3-MoE/Llama/Gemma/Phi-4/Phi-4-mini/Ministral/OLMo 2/Granite/SmolLM3/MiniMax-M2/Muse Glimmer), SentencePiece-style `Metaspace` with byte fallback and `Strip` decoding (Mistral/Phi-3/Phi-3.5/Nanbeige), `Split` with `invert`/`Removed`, lookahead patterns through a pure-Go backtracking regex fallback, `Digits`, added/special tokens, BOS/EOS post-processors. For GGUF files without a sibling `tokenizer.json`, the tokenizer can be reconstructed from GGUF metadata (vocabulary, merges, token scores, token types, BOS/EOS, chat template) for GPT-2-style and SentencePiece-style BPE checkpoints, including the OLMo 2 (`dbrx`), Granite (`refact`), SmolLM3 (`smaug-bpe`), MiniMax-M2 (`minimax-m2`) and Muse Glimmer (`inkling2`) pre-tokenizer presets.
- **Jinja chat template engine**: dependency-free subset that matches the Qwen2.5, Qwen3, Llama 3.2, Gemma 2, Gemma 3, Mistral v0.3, Ministral, Phi-3, Phi-3.5, Phi-4, Phi-4-mini, OLMo 2, Granite, SmolLM3, Nanbeige 4.3, MiniMax-M2 and Muse Glimmer templates, including `macro` definitions/calls, `selectattr`/`rejectattr`, loop filters, `sameas`/`equalto` tests with arguments, `sort`/`unique` filters, `~` string concatenation, transparent `{% generation %}` markers and undefined-value handling.
- **Generation options**: `max_new_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `do_sample`, `seed`, token callbacks and streaming text output.
- **Cancellation, timeouts and backpressure**: `Generate`, `Chat` and `GenerateBatch` accept a `context.Context` (via `WithContext` or the `...Context` helpers) and return the context error when canceled. `Engine` supports a bounded pending queue (`WithMaxQueueSize` → `ErrEngineQueueFull`), per-request scheduling priority (`WithPriority`), default request timeouts (`WithRequestTimeout`) and releases KV pages cleanly when a request is canceled or times out.
- **Memory friendly**: CPU weights are `mmap`-ed from disk without copying; quantized GGUF weights are consumed directly in their compressed block format on CPU and CUDA; the KV cache grows on demand on both backends.
- **Concurrency-safe**: multiple `Generate`/`Chat` calls can run concurrently on the same model, on CPU or GPU (each call gets its own KV cache and CUDA stream), or share one batched `Engine` with a paged KV cache.

## Installation

```bash
go get github.com/coderianx/goformer
```

Requires Go 1.25+ and a Hugging Face model that ships a `tokenizer.json` (or a GGUF file, whose tokenizer metadata covers most supported families).

## Quick Start

The Go equivalent of the following Python code:

```python
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
messages = [{"role": "user", "content": "What is the Go programming language?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
outputs = model.generate(inputs, max_new_tokens=200, temperature=0.7, do_sample=True)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

```go
package main

import (
	"fmt"
	"log"

	"github.com/coderianx/goformer"
)

func main() {
	modelID := "Qwen/Qwen2.5-0.5B-Instruct"

	tokenizer, err := goformer.AutoTokenizer.FromPretrained(modelID)
	if err != nil {
		log.Fatal(err)
	}
	// Pass goformer.WithDevice("cuda") (or "auto") to run on an NVIDIA GPU.
	model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	messages := []goformer.Message{
		{Role: "user", Content: "What is the Go programming language?"},
	}

	inputs, err := tokenizer.ApplyChatTemplate(messages, goformer.WithAddGenerationPrompt(true))
	if err != nil {
		log.Fatal(err)
	}

	outputs, err := model.Generate(inputs,
		goformer.WithMaxNewTokens(200),
		goformer.WithTemperature(0.7),
		goformer.WithDoSample(true),
	)
	if err != nil {
		log.Fatal(err)
	}

	// Like transformers, Generate returns the prompt tokens followed by the
	// newly generated tokens.
	generated := outputs[len(inputs):]
	fmt.Println(tokenizer.Decode(generated, goformer.WithSkipSpecialTokens(true)))
}
```

The first run downloads roughly 1 GB of model files into the cache. To run it directly:

```bash
go run ./examples/quickstart
```

### One-line chat with streaming output

```go
answer, err := model.Chat(tokenizer, messages,
	goformer.WithMaxNewTokens(200),
	goformer.WithTemperature(0.7),
	goformer.WithDoSample(true),
	goformer.WithStream(func(text string) bool {
		fmt.Print(text) // print as the tokens are produced
		return true     // return false to stop generation
	}),
)
```

`Chat` combines `ApplyChatTemplate(..., WithAddGenerationPrompt(true))`, `Generate` and decoding only the newly generated tokens. It accepts both `GenerateOption` and `ChatTemplateOption` values. For example, to disable thinking mode on Qwen3:

```go
answer, err := model.Chat(tokenizer, messages,
	goformer.WithEnableThinking(false),
	goformer.WithMaxNewTokens(200),
)
```

### Quantized models with GGUF

GGUF checkpoints can be used from the Hub with `WithGGUFFile`, or directly from a local `.gguf` file path (or a directory containing one `.gguf` file):

```go
const repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
const file = "qwen2.5-0.5b-instruct-q4_k_m.gguf"

tokenizer, err := goformer.AutoTokenizer.FromPretrained(repo, goformer.WithGGUFFile(file))
// ... or AutoTokenizer.FromPretrained("/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
model, err := goformer.AutoModelForCausalLM.FromPretrained(repo,
	goformer.WithGGUFFile(file),
	goformer.WithDevice("cuda"), // optional; CPU is the default
)
defer model.Close()

answer, err := model.Chat(tokenizer, []goformer.Message{
	{Role: "user", Content: "What is the capital of France?"},
}, goformer.WithMaxNewTokens(64), goformer.WithDoSample(false))
```

The model configuration comes from GGUF metadata; tokenizer metadata reconstruction works for GPT-2-style tokenizers (Qwen2/2.5, Qwen3, Llama 3.x, Phi-4/Phi-4-mini, OLMo 2, Granite, SmolLM3) and SentencePiece-style BPE tokenizers (Mistral/Ministral, Phi-3/Phi-3.5). For Gemma GGUF files, place the original `tokenizer.json` next to the `.gguf` file (or load the tokenizer from the original repository) because Gemma's SentencePiece metadata uses a different whitespace representation. `GOFORMER_TEST_MODEL=/path/to/file.gguf go test -run TestIntegrationRealModel -v` runs the real-model integration test against a local GGUF file.

## Devices: CPU and CUDA GPU

CPU inference is the default and works on every platform. To use an NVIDIA GPU, pass `WithDevice` to `LoadModel` / `AutoModelForCausalLM.FromPretrained`:

```go
// Default: CPU
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID)

// CUDA device 0
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID, goformer.WithDevice("cuda"))
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID, goformer.WithDevice("cuda:0"))

// CUDA if available and the model fits, otherwise CPU
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID, goformer.WithDevice("auto"))

fmt.Println(model.Device()) // "cpu", "cuda:0", ...
```

You can inspect the available GPUs at runtime:

```go
for _, d := range goformer.AvailableDevices() {
	fmt.Printf("%s:%d %s cc %d.%d %.1f GiB\n",
		d.Type, d.ID, d.Name, d.ComputeMajor, d.ComputeMinor, float64(d.MemoryBytes)/(1<<30))
}
```

### CUDA backend details

- **No CGO, no CUDA toolkit at build time**: kernels are written in CUDA C (`cuda_kernels.cu`), compiled to PTX ahead of time and embedded in the Go binary. At runtime the NVIDIA driver library (`libcuda.so.1`) is loaded through `purego`; only the regular NVIDIA driver is required on the machine.
- **Requirements**: Linux, an NVIDIA GPU with compute capability 8.0 or newer (Ampere, Ada, Hopper, Blackwell) and a current NVIDIA driver. Other platforms fall back to CPU under `WithDevice("auto")`, or return a clear error under `WithDevice("cuda")`.
- **Weights**: copied to VRAM as bf16 at load time (F32/F16 checkpoints are converted during upload); quantized GGUF weights are uploaded in their compressed block format. Activations are f32 and attention/KV cache are f32, so results stay very close to the CPU/PyTorch reference.
- **Quantized kernels**: fused linear kernels dequantize Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K weights in registers on the fly for both decode (1 token) and batched prefill (up to 16 tokens); a separate kernel handles quantized embedding lookups. No expanded float weight copies are kept in VRAM.
- **Batched prefill**: prompt tokens are processed in chunks of up to 16 using shared-memory tiled GEMM kernels; decode uses warp-per-row GEMV kernels.
- **Memory checks**: the weight memory requirement is checked before uploading and reported clearly if the GPU has not enough free VRAM. Generation states (KV cache and scratch) are allocated per call and freed by `Generate`/`Chat` or when the model is closed.
- **Multi-GPU**: choose a device with `WithDevice("cuda:N")`. A single model lives on one device.

## Supported Models

| Family | `config.json` architecture | Example model IDs |
|---|---|---|
| Qwen2 / Qwen2.5 | `Qwen2ForCausalLM` | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` |
| Llama 3.x / 3.2 | `LlamaForCausalLM` | `meta-llama/Llama-3.2-1B-Instruct`, `unsloth/Llama-3.2-1B-Instruct`, `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Qwen3 | `Qwen3ForCausalLM` | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` |
| Qwen3-MoE | `Qwen3MoeForCausalLM` | `Qwen/Qwen3-Coder-30B-A3B-Instruct`, `Qwen/Qwen3-30B-A3B-Instruct-2507`, `Qwen/Qwen3-30B-A3B` |
| Nanbeige 4.3 | `NanbeigeForCausalLM` | `Nanbeige/Nanbeige4.3-3B` |
| MiniMax-M2 | `MiniMaxM2ForCausalLM` | `MiniMaxAI/MiniMax-M2` |
| Muse Glimmer | `MuseGlimmerForConditionalGeneration` | `meta-models/Muse-Glimmer-1.5-30B` (text part only) |
| Gemma 2 | `Gemma2ForCausalLM` | `google/gemma-2-2b-it`, `unsloth/gemma-2-2b-it` |
| Gemma 3 | `Gemma3ForCausalLM`, `Gemma3ForConditionalGeneration` | `google/gemma-3-1b-it`, `google/gemma-3-4b-it`, `unsloth/gemma-3-4b-it` |
| Mistral / Ministral | `MistralForCausalLM` | `mistralai/Mistral-7B-Instruct-v0.3`, `mistralai/Ministral-8B-Instruct-2410` |
| Phi-3 / Phi-3.5 / Phi-4-mini / Phi-4 | `Phi3ForCausalLM` | `microsoft/Phi-3-mini-4k-instruct`, `microsoft/Phi-3.5-mini-instruct`, `microsoft/Phi-4-mini-instruct`, `microsoft/Phi-4` |
| OLMo 2 | `Olmo2ForCausalLM` | `allenai/OLMo-2-0425-1B-Instruct`, `allenai/OLMo-2-1124-7B-Instruct` |
| Granite 3.x | `GraniteForCausalLM` | `ibm-granite/granite-3.1-2b-instruct`, `ibm-granite/granite-3.1-8b-instruct` |
| SmolLM3 | `SmolLM3ForCausalLM` | `HuggingFaceTB/SmolLM3-3B` |

All supported families run on both the CPU and CUDA backends.

Notes:

- Gated repositories such as `meta-llama/*` and `google/gemma*` require accepting the license on Hugging Face and using the `HF_TOKEN` environment variable or the `goformer.WithToken("hf_...")` option. Open mirrors of the same models (for example `unsloth/*`) work without a token.
- Gemma 3 4B+ checkpoints are multimodal, but Goformer loads only the language-model part; image input is not supported.
- Phi-3.5 and Phi-4-mini use LongRoPE. Within the original context length (`original_max_position_embeddings`, 4096) the short factors are used; when generation crosses that length, Goformer rebuilds the KV cache once with the long-context factors (matching `Phi3ForCausalLM` in `transformers`).
- OLMo 2 has no input/pre-FF RMSNorm: attention and MLP read the residual stream directly, Q/K RMSNorm covers the full projection width, and post-attention/post-FFN RMSNorm is applied to sublayer outputs before the residual add.
- Granite 3.x applies `embedding_multiplier` to embeddings, `attention_multiplier` as the attention score scale, `residual_multiplier` to both sublayer outputs before residual adds, and divides logits by `logits_scaling` (read from `config.json` or `granite.*` GGUF metadata keys `granite.embedding_scale`, `granite.attention.scale`, `granite.residual_scale`, `granite.logit_scale`).
- SmolLM3 applies RoPE only on layers selected by `no_rope_layers` (`1` = RoPE, `0` = NoPE; default is NoPE every 4th layer); GGUF `smollm3` uses the same default pattern.
- Qwen3-MoE routes each token to `num_experts_per_tok` of `num_experts` SwiGLU experts (`model.layers.N.mlp.experts.E.*`) using a softmax router (`model.layers.N.mlp.gate.weight`); selected weights are normalized when `norm_topk_prob` is true. `decoder_sparse_step` and `mlp_only_layers` select layers that keep the dense MLP instead. GGUF `qwen3moe` files pack experts into 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` tensors, which are split into zero-copy per-expert views at load time. The router and experts run on CPU and CUDA, including quantized GGUF weights and the continuous-batching `Engine`.
- Nanbeige 4.3 loops its physical layers `num_loops` times (or `len(loop_loss_weights)+1` when that list is non-empty); each logical step has its own KV cache slot, and the final norm is applied between loops unless `skip_loop_final_norm` is true. GGUF `nanbeige` reads `num_loops` and `skip_loop_final_norm`; Q/K rows are un-permuted from llama.cpp's NORM-RoPE layout.
- MiniMax-M2 uses all-MoE layers: router logits are passed through sigmoid, top-k selection uses `scores + e_score_correction_bias`, and the selected sigmoid scores are normalized to sum to one. Attention uses full-width Q/K RMSNorm (`q_norm`/`k_norm` over the whole projection) and partial RoPE (`rotary_dim`, e.g. 64 of 128). Both the official `block_sparse_moe.*` safetensors naming (`experts.E.w1/w3/w2`, `e_score_correction_bias`) and GGUF `minimax-m2` naming (`ffn_gate_inp`, `ffn_*_exps`, `exp_probs_b.bias`) are supported; official FP8 safetensors with `weight_scale_inv` are not loaded yet (use GGUF or BF16/FP32 weights).
- Muse Glimmer loads only the language-model part of `MuseGlimmerForConditionalGeneration` (`model.language_model.*` plus `lm_head`); vision weights are ignored. Text layers use centered norms (`1 + weight` for `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`; GGUF folds the `+1` at conversion), post-attention/post-FFN norms with `post_norm_eps`, a weightless embedding RMSNorm, weightless per-head QK RMSNorm with `qk_scale_factor` folded into Q (GGUF synthesizes `attn_q_norm`/`attn_k_norm` weights), a sigmoid attention output gate (`self_attn.gate_proj`), sliding-window layers with RoPE and full-attention NoPE layers (`layer_types`/`layer_rope_theta`), and logits scaled by `output_multiplier` before the final tanh softcap.
- Mistral and Phi-3/Phi-4 checkpoints set `sliding_window`; attention is windowed on every layer when configured (Mistral and Phi-3 default to enabling it, and an explicit `use_sliding_window: false` disables it).
- **Weights**: `safetensors` (`F32`, `F16`, `BF16`) and **GGUF** (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) are supported. Legacy `.bin`, GGUF formats outside this list (for example Q2_K, Q3_K, IQ*, TQ*, MXFP4) and AWQ/GPTQ/MLX quantized formats are not supported. Goformer loads existing GGUF files; it does not quantize or write GGUF files itself.
- **GGUF configs**: model hyperparameters (`block_count`, `embedding_length`, context length, GQA heads, RoPE settings, LongRoPE factor tensors, Norm epsilon, softcaps, sliding window, Granite multipliers/logit scale, tied output detection, Qwen3-MoE/MiniMax-M2 expert metadata, Nanbeige loop settings and Muse Glimmer sliding pattern/logit scale) are read from GGUF metadata. Llama/Mistral/Granite/SmolLM3/Nanbeige/Muse Glimmer Q/K row un-permutation, Phi-3 fused `attn_qkv`/`ffn_up` weights, Gemma's pre-added norm weights, OLMo 2 post-attention/post-FFN plus full-width Q/K norms, Qwen3-MoE/MiniMax-M2 packed 3D expert tensors (`ffn_gate_inp` → router, `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` → per-expert views, `exp_probs_b` → MiniMax routing bias) and Muse Glimmer attention gates are handled when mapping GGUF tensors to the model.
- **Tokenizers**: "fast" tokenizers with a `tokenizer.json` are supported. GGUF metadata tokenizer reconstruction covers GPT-2-style tokenizers (Qwen2/2.5, Qwen3, Qwen3-MoE, MiniMax-M2, Muse Glimmer, Llama 3.x, Phi-4/Phi-4-mini, OLMo 2, Granite, SmolLM3) and SentencePiece-style BPE (Mistral/Ministral, Phi-3/Phi-3.5, Nanbeige); Gemma GGUF files need the original `tokenizer.json` alongside the `.gguf`. Legacy slow tokenizers that only ship `tokenizer.model` / `vocab.json` are not supported.
- Fine-tunes that use the same architecture (for example Qwen2.5-Coder/Math, Llama/Gemma derivatives) work without any extra code as long as their configs are compatible.

## Verified Models and Performance

The following models were verified against Python `transformers` (PyTorch, float32, CPU) outputs. CPU and CUDA logits/argmax were compared on the same prompts:

| Model | Logit agreement (CPU / CUDA vs PyTorch) | Greedy tokens |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | ~4e-5 / ~3e-5 | exact |
| `Qwen/Qwen3-0.6B` | ~7e-5 / ~5e-5 | exact |
| `unsloth/Llama-3.2-1B-Instruct` | ~4e-5 / ~2e-5 | exact |
| `unsloth/gemma-2-2b-it` | ~0.076 / ~0.076 (softcap amplification) | exact |
| `unsloth/gemma-3-1b-it` | ~5e-5 / ~4e-5 | exact |
| `unsloth/gemma-3-1b-it` (569-token context) | ~4.5e-4 / ~4.6e-4 | exact |
| `unsloth/gemma-3-4b-it` | coherent output on CPU and CUDA | — |
| `microsoft/Phi-4-mini-instruct` | ~5.3e-5 / ~3.7e-5 | exact (12 tokens) |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Hub download, tokenizer parity, chat and cache reload verified | — |

OLMo 2, Granite 3.1 and SmolLM3 were verified against PyTorch `transformers` 5.24 using synthetic safetensors checkpoints (float32): last-token logits match to maximum absolute difference ~5e-7 (OLMo 2), ~1e-7 (Granite) and ~5e-7 (SmolLM3), with identical argmax and CPU/CUDA parity. Their `tokenizer.json` tokenizers match Python `tokenizers` 0.23.3 on mixed English/Unicode/digit/whitespace/special-token strings with zero encode differences, and their rendered chat templates (including Granite's date/system header and SmolLM3's thinking-mode header) match `transformers` byte-for-byte. GGUF metadata tokenizers reconstructed from the real `OLMo-2-0425-1B-Instruct` Q4_K_M (`dbrx`), `granite-3.1-2b-instruct` Q4_K_M (`refact`) and `SmolLM3-3B` Q4_K_M (`smaug-bpe`) files match the original `tokenizer.json` tokenizers with zero encode/decode mismatches, and their embedded GGUF chat templates render successfully.

In addition, the tokenizer was compared against 9 real tokenizers through Python `tokenizers` (Mistral 7B v0.3, Ministral 8B, Phi-3-mini, Phi-3.5-mini, Phi-4, Phi-4-mini, Qwen2.5, Llama 3.2 and Gemma 3) on 175 mixed English/Turkish/Unicode/whitespace strings: zero encode/decode differences, including streaming decode. Their chat templates were compared against `transformers` rendering and tokenization. Synthetic Mistral and Phi-3 models (fused weights, partial rotary, sliding window and the LongRoPE short/long switch) match PyTorch float32 logits to ~2e-7 on CPU and CUDA. Synthetic tests also verify that GPU logits match CPU logits within ~1e-6 for all supported architecture families.

Qwen3-MoE (`Qwen3MoeForCausalLM`) is covered by synthetic safetensors (untied embeddings, 4 experts top-2, normalized router weights) and synthetic GGUF (packed 3D quantized experts, mixed Q4_K/Q8_0) tests on CPU and CUDA, including generation, chat, the continuous-batching `Engine` and CPU/CUDA logit parity. The router/expert math follows `transformers` `Qwen3MoeTopKRouter` + `Qwen3MoeExperts`.

Nanbeige 4.3 (2 loops sharing physical weights), MiniMax-M2 (sigmoid routing with correction bias, full-width Q/K norm, partial RoPE, official `block_sparse_moe` tensor aliases) and Muse Glimmer (text part, centered norms, attention gate, sliding/NoPE layers, logit multiplier) are covered by synthetic safetensors and synthetic GGUF tests (packed quantized experts for MiniMax, folded norms/synthesized QK norms for Muse, Q/K NORM-layout un-permutation for Nanbeige/Muse) on CPU and CUDA, including the `Engine`. Their real tokenizer files and chat templates (including Jinja macros) were smoke-tested against the Hugging Face repositories. Full real-model logits for these three large checkpoints were not benchmarked in this repository's test environment.

### Quantized GGUF verification

Real quantized GGUF checkpoints were loaded on CPU and CUDA and compared against PyTorch `transformers` (loading the same GGUF file) where marked, and CPU vs CUDA parity was checked for every file:

| GGUF file | Quant types present | Agreement | Greedy tokens |
|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF` `q4_k_m` | Q4_K, Q6_K, Q5_0, Q8_0 | CPU vs PyTorch ~6.6e-5, CUDA ~3.7e-5 | exact vs PyTorch (8 tokens) |
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF` `q5_k_m` / `q8_0` | Q5_K, Q6_K, Q5_1, Q8_0 | CPU vs CUDA ~4e-5 | identical CPU/CUDA |
| `unsloth/Qwen3-0.6B-GGUF` `q8_0` | Q8_0 | CPU vs CUDA ~4.7e-5 | identical CPU/CUDA |
| `bartowski/Llama-3.2-1B-Instruct-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs PyTorch ~4.2e-5; CPU vs CUDA ~3.9e-5 | exact vs PyTorch |
| `bartowski/gemma-2-2b-it-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs PyTorch ~4.3e-5; CPU vs CUDA ~3.3e-5 | exact vs PyTorch |
| `bartowski/Phi-3.5-mini-instruct-GGUF` `q4_k_m` | Q4_K, Q5_K, Q6_K | CPU vs PyTorch ~1.3e-4; CPU vs CUDA ~1.3e-4 | exact vs PyTorch |
| `unsloth/gemma-3-1b-it-GGUF` `q4_k_m` | Q4_K, Q5_0, Q6_K, Q8_0 | CPU vs CUDA ~7.4e-5 | identical CPU/CUDA |
| `unsloth/Phi-4-mini-instruct-GGUF` `q4_k_m` | Q4_K, Q5_K, Q6_K | CPU vs CUDA ~6.5e-5 | identical CPU/CUDA |
| `bartowski/Mistral-7B-Instruct-v0.3-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs CUDA ~3.1e-5 | identical CPU/CUDA |
| `allenai/OLMo-2-0425-1B-Instruct-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs PyTorch ~2.2e-5; CUDA vs PyTorch ~1.0e-5; CPU vs CUDA ~2.3e-5 | exact vs PyTorch (8 tokens) |
| `bartowski/granite-3.1-2b-instruct-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs PyTorch ~3.9e-5; CUDA vs PyTorch ~1.3e-5; CPU vs CUDA ~3.7e-5 | exact vs PyTorch (8 tokens) |
| `unsloth/SmolLM3-3B-GGUF` `q4_k_m` | Q4_K, Q6_K | CPU vs PyTorch ~4.7e-5; CUDA vs PyTorch ~3.1e-5; CPU vs CUDA ~3.4e-5 | exact vs PyTorch (8 tokens) |

GGUF tokenizers reconstructed from metadata were checked against the original `tokenizer.json` tokenizers for Qwen2.5, Qwen3, Llama 3.2, Phi-4-mini, Mistral 7B v0.3, Phi-3.5-mini, OLMo 2 1B, Granite 3.1 2B and SmolLM3 3B on mixed text (zero encode/decode mismatches); Phi-3.5/Phi-4-mini chat-template tokenization also matched exactly. Chat templates embedded in each GGUF are used as-is (for example Mistral 7B v0.3's GGUF carries a different, shorter template than the current Hub tokenizer_config). On the three new-family GGUF checkpoints, the continuous-batching `Engine` matched `CausalLM.Generate` on CPU and CUDA, GPU `GenerateBatch` matched serial generation, and Engine streaming `Chat` matched non-streaming `Chat`.

Measured on this development machine (Intel i7-13650HX, 20 threads; NVIDIA RTX 4060 Laptop GPU 8 GB, compute capability 8.9):

| Model | CPU decode | CUDA decode | CUDA prefill (569–590 tokens) |
|---|---|---|---|
| `Qwen2.5-0.5B-Instruct` | ~11 tok/s | ~170 tok/s | ~0.8 s |
| `Qwen3-0.6B` | — | ~145 tok/s | ~1.0 s |
| `Llama-3.2-1B-Instruct` | — | ~85 tok/s | ~1.7 s |
| `Gemma-3-1B-it` | — | ~93 tok/s | ~1.3 s (~20× faster than CPU) |
| `Gemma-2-2B-it` | — | ~30 tok/s | ~3.4 s |
| `Gemma-3-4B-it` | — | ~25 tok/s (short context, 8 GB GPU) | — |
| `Phi-4-mini-instruct` | ~3.2 tok/s | ~13 tok/s | — |
| `Qwen2.5-0.5B-Instruct` (GGUF Q4_K_M) | ~16 tok/s | ~116 tok/s | — |
| `Qwen2.5-0.5B-Instruct` (GGUF Q8_0) | ~20 tok/s | ~104 tok/s | — |
| `Qwen3-0.6B` (GGUF Q8_0) | — | ~73 tok/s | — |
| `Llama-3.2-1B-Instruct` (GGUF Q4_K_M) | — | ~49 tok/s | — |
| `Gemma-2-2B-it` (GGUF Q4_K_M) | — | ~19 tok/s | — |
| `Gemma-3-1B-it` (GGUF Q4_K_M) | — | ~41 tok/s | — |
| `Phi-3.5-mini-instruct` (GGUF Q4_K_M) | — | ~19 tok/s | — |
| `Phi-4-mini-instruct` (GGUF Q4_K_M) | — | ~20 tok/s | — |
| `Mistral-7B-Instruct-v0.3` (GGUF Q4_K_M) | ~0.8 tok/s | ~10.5 tok/s | — |

Decode figures are measured from short-prompt greedy generation after a warmup call (the timed call includes the short prompt prefill, so steady-state decode rates are slightly higher). Numbers depend heavily on CPU, GPU and memory bandwidth. On CPU, quantized matvec works directly on compressed blocks with scalar Go loops and is slower per token than the AVX2 bf16 path for small models, but its much smaller memory footprint enables larger models and lower RAM use.

**VRAM note:** `gemma-3-4b-it` and `Phi-4-mini-instruct` bf16 weights take roughly 7.7 GB. Quantized GGUF checkpoints are much smaller: `Mistral-7B-Instruct-v0.3` Q4_K_M (~4.1 GB), `Phi-3.5-mini-instruct` Q4_K_M (~2.4 GB), `Phi-4-mini-instruct` Q4_K_M (~2.4 GB) and `Gemma-2-2B-it` Q4_K_M (~1.7 GB) all load and run on an 8 GB RTX 4060 Laptop GPU; `Gemma-3-1B-it` Q4_K_M (~0.8 GB) leaves ample room for context. For bf16 4B models and long contexts, prefer a 12 GB+ GPU.

## Generation Options

`Generate` and `Chat` accept the following options:

| Option | Default | Description |
|---|---|---|
| `WithMaxNewTokens(n)` | `generation_config.json` → `max_new_tokens`, else `128` | Maximum number of new tokens to generate. Clamped to the context limit. |
| `WithDoSample(bool)` | `generation_config.json` → `do_sample`, else `false` | When `false`, decoding is greedy. |
| `WithTemperature(t)` | `generation_config.json` → `temperature`, else `1.0` | Sampling temperature. `0` or a negative value makes generation greedy. |
| `WithTopP(p)` | `generation_config.json` → `top_p`, else `1.0` | Nucleus (top-p) sampling. `1.0` disables it. |
| `WithTopK(k)` | `generation_config.json` → `top_k`, else `0` | Limit sampling to the `k` most likely tokens. `0` disables it. |
| `WithRepetitionPenalty(p)` | `generation_config.json` → `repetition_penalty`, else `1.0` | Repetition penalty. `1.0` disables it; it is applied to greedy decoding as well. |
| `WithSeed(seed)` | time-based | Deterministic seed for sampling. |
| `WithOnToken(func(id int) bool)` | none | Called for every generated token; returning `false` stops generation. |
| `WithStream(func(text string) bool)` | none | Called with decoded text pieces inside `Chat`; returning `false` stops generation. |
| `WithContext(ctx)` | background | Cancels generation when `ctx` is done and returns `ctx.Err()`. `GenerateContext`, `ChatContext` and `GenerateBatchContext` are shorthand for appending this option. |
| `WithPriority(p)` | `0` | Engine scheduling priority: higher values are admitted before lower ones (FIFO within equal priority). Ignored by `CausalLM.Generate`/`Chat`. |

`Generate` returns the input tokens followed by the newly generated tokens (including EOS), matching `transformers`. Defaults are read from `generation_config.json` at load time; options you pass explicitly override those defaults. Context cancellation is cooperative: generation stops at the next token boundary, and a canceled Engine request stops at the next scheduler/token boundary (after an in-flight model forward step finishes).

```go
ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
defer cancel()
answer, err := model.ChatContext(ctx, tokenizer, messages, goformer.WithMaxNewTokens(200))
```

## Continuous Batching Engine (Paged KV Cache)

`CausalLM.Generate`/`Chat` are simple per-call APIs. For serving many prompts concurrently, create an `Engine` that owns a paged KV cache and schedules requests continuously:

```go
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID) // CPU or WithDevice("cuda")
if err != nil {
	log.Fatal(err)
}
defer model.Close()

engine, err := model.NewEngine(
	goformer.WithMaxBatchSize(8),         // concurrent sequences (CUDA: up to 16)
	goformer.WithKVPageSize(16),          // token positions per physical KV page
	goformer.WithMaxKVBlocks(256),        // total physical pages shared by all requests
	goformer.WithMaxQueueSize(64),        // pending request limit; 0 = unbounded
	goformer.WithRequestTimeout(2*time.Minute), // optional default per-request deadline
)
if err != nil {
	log.Fatal(err)
}
defer engine.Close()

// One request:
out, err := engine.Generate(promptIDs, goformer.WithMaxNewTokens(128))

// Several prompts batched together, results in input order:
batch, err := engine.GenerateBatch([][]int{prompt1, prompt2}, goformer.WithMaxNewTokens(128))

// Chat with streaming uses the same scheduler and options as CausalLM.Chat:
answer, err := engine.Chat(tokenizer, messages,
	goformer.WithMaxNewTokens(128),
	goformer.WithStream(func(text string) bool { fmt.Print(text); return true }),
)

// Context-aware request with priority (higher runs first):
ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
defer cancel()
out, err = engine.GenerateContext(ctx, promptIDs,
	goformer.WithMaxNewTokens(128),
	goformer.WithPriority(10),
)
```

Multiple goroutines may call `Generate`, `Chat`, `GenerateBatch` and their `...Context`/`WithContext` variants on the same `Engine` concurrently. A single scheduler goroutine drains the request queue, admits sequences while batch slots and KV pages are available, prefills prompts in chunks, and then batches decode steps across all active sequences. Sequence state is stored in a block table (`[]int32` of physical page indices) per request; pages are allocated on demand as a sequence grows and returned to the shared pool as soon as it finishes, so memory is reused by later requests.

- **Cancellation and timeouts**: `GenerateContext`, `GenerateBatchContext` and `ChatContext` (or `WithContext(ctx)`) attach a context; `WithRequestTimeout(d)` adds a default per-request timeout (a shorter caller deadline still wins). Canceling a queued request removes it from the pending queue and returns `ctx.Err()`. Canceling an active request stops it at the next scheduler/token boundary, releases its KV pages and returns the context error; `GenerateBatch` returns the context error promptly after cancellation instead of waiting for canceled siblings. Canceled requests are cleaned up by the scheduler even if the caller has already returned.
- **Backpressure**: `WithMaxQueueSize(n)` caps the number of pending (not yet active) requests. When the queue is full, `Generate`/`GenerateBatch` fail immediately with `ErrEngineQueueFull`. The default `0` keeps the pending queue unbounded.
- **Priority**: `WithPriority(p)` orders queued requests; higher values are admitted first with FIFO order among equal priorities. Active sequences are not preempted. Admission skips a queued request that does not currently fit in free KV pages so smaller requests behind it can still be admitted.
- `engine.Stats()` returns an `EngineStats` value with `MaxBatch`, `PageSize`, `MaxKVBlocks`, `MaxQueueSize`, `FreeKVBlocks`, `ActiveRequests` and `PendingRequests`.
- Submitting a request to a closed Engine returns `ErrEngineClosed`. If a prompt cannot fit in the page pool (or no other active sequences exist to free pages), or a growing sequence needs another page when none are free, the request fails with an error containing `KV cache exhausted` and its pages are released. Increase `WithMaxKVBlocks` (or use a larger `WithKVPageSize`) to raise capacity.
- LongRoPE models (Phi-3.5/Phi-4-mini) rebuild only the crossing sequence's paged KV cache at the `original_max_position_embeddings` boundary; other sequences in the same batch may stay on short-context RoPE frequencies, because RoPE cos/sin tables are prepared per batch item.
- Generation options, EOS/max-token handling, repetition penalty, `WithOnToken`, `WithStream` and `Chat` template behavior match `CausalLM.Generate`/`Chat`. `GenerateBatch` results use options captured at call time and return in input order, and return an error if any request fails (after waiting for the other requests to finish, unless the context is canceled).
- `WithOnToken`/`WithStream` callbacks run on the Engine's scheduler goroutine and must not call back into the Engine (`Generate`, `Chat`, `GenerateBatch`, `Close`); doing so would deadlock. They may call other goroutines or signal channels and return immediately; `Stats()` only reads atomic counters and is safe. Context cancellation signals wake the scheduler asynchronously, so a blocked callback delays cleanup until it returns.
- The CUDA Engine processes up to 16 tokens per forward step (`WithMaxBatchSize` on CUDA is limited to 16; prompts longer than the prefill chunk are processed in multiple paged prefill chunks). CPU supports larger batches (subject to the KV page pool size and memory).
- Call `engine.Close()` before `model.Close()`. Closing the Engine fails outstanding requests with `ErrEngineClosed` and frees its device/host KV cache.

## Loading Options

`LoadTokenizer`, `LoadModel`, `AutoTokenizer.FromPretrained` and `AutoModelForCausalLM.FromPretrained` accept the following `LoadOption` values:

| Option | Description |
|---|---|
| `WithDevice(device)` | Compute device for `LoadModel`: `"cpu"` (default), `"cuda"`, `"cuda:N"` or `"auto"`. |
| `WithGGUFFile(name)` | Load a GGUF weights file from a Hub repository or local model directory (for example `"model-q4_k_m.gguf"`). `WithGGUFFile` can be passed to both `AutoTokenizer.FromPretrained` and `AutoModelForCausalLM.FromPretrained`. A local `.gguf` file path or a directory containing a single `.gguf` file works without this option. |
| `WithCacheDir(dir)` | Cache directory for downloaded files. Default: `$GOFORMER_CACHE`, or `<user cache dir>/goformer`. |
| `WithRevision(rev)` | Hub revision (branch, tag or commit). Default `main`. |
| `WithToken(token)` | Access token for gated/private repositories. Default: `$HF_TOKEN` or `$HUGGING_FACE_HUB_TOKEN`. |
| `WithEndpoint(url)` | Hub endpoint (for mirrors). Default: `$HF_ENDPOINT` or `https://huggingface.co`. |
| `WithLocalFilesOnly()` | Disables network access; files must already be cached or available locally. |
| `WithProgress(fn)` | Download progress via a `func(file string, downloaded, total int64)` callback. |
| `WithHTTPClient(c)` | Custom `*http.Client`. |

A local model directory or GGUF file can also be passed directly:

```go
model, err := goformer.AutoModelForCausalLM.FromPretrained("./models/qwen2.5-0.5b", goformer.WithDevice("auto"))
model, err = goformer.AutoModelForCausalLM.FromPretrained("./models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
```

A local `safetensors` directory must contain `config.json`, `tokenizer.json` and `model.safetensors` (or `model.safetensors.index.json` plus its shards). A local `.gguf` file contains model weights and configuration metadata; its tokenizer can come from GGUF metadata, or from a sibling `tokenizer.json` when needed (for example Gemma).

## API Summary

### Devices

- `WithDevice(device string) LoadOption`, `model.Device() string`
- `AvailableDevices() []DeviceInfo` — `DeviceInfo{Type, ID, Name, MemoryBytes, ComputeMajor, ComputeMinor}`

### Tokenizer

```go
tokenizer, err := goformer.AutoTokenizer.FromPretrained(modelID) // or goformer.LoadTokenizer(modelID)
```

- `Encode(text string, opts ...EncodeOption) []int` — adds post-processor special tokens (e.g. BOS) by default; disable with `WithAddSpecialTokens(false)`.
- `Decode(ids []int, opts ...DecodeOption) string` — `WithSkipSpecialTokens(true)` omits special tokens.
- `RenderChatTemplate(messages []Message, opts ...ChatTemplateOption) (string, error)` — renders the template to text.
- `ApplyChatTemplate(messages []Message, opts ...ChatTemplateOption) ([]int, error)` — renders and tokenizes the template (without adding extra special tokens).
  - `WithAddGenerationPrompt(bool)` — adds the assistant turn header (default `false`, as in Python).
  - `WithTemplateVariable(name, value)` — passes a variable to the template (e.g. `enable_thinking`).
  - `WithEnableThinking(bool)` — shorthand for the `enable_thinking` variable.
- `ChatTemplate() string`, `VocabSize() int`, `BOSTokenID() int`, `EOSTokenID() int`, `EOSIDs() []int`.
- `TokenToID(token string) (int, bool)`, `IDToToken(id int) (string, bool)`.

### Model

```go
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID, goformer.WithDevice("auto"))
defer model.Close()
```

- `Generate(inputIDs []int, opts ...GenerateOption) ([]int, error)`
- `GenerateContext(ctx context.Context, inputIDs []int, opts ...GenerateOption) ([]int, error)`
- `Chat(tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error)`
- `ChatContext(ctx context.Context, tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error)`
- `Close() error` — releases the `mmap`-ed files and any GPU memory; do not use the model after closing it.
- `ModelType() string`, `Device() string`, `VocabSize() int`, `MaxPosition() int`

`CausalLM` is safe for concurrent use: every `Generate`/`Chat` call allocates its own KV cache, scratch buffers and (on CUDA) its own stream. Do not call `Close` concurrently with generation.

### Continuous Batching Engine

```go
engine, err := model.NewEngine(opts...) // or goformer.NewEngine(model, opts...)
defer engine.Close()
```

- `Generate(inputIDs []int, opts ...GenerateOption) ([]int, error)`
- `GenerateContext(ctx context.Context, inputIDs []int, opts ...GenerateOption) ([]int, error)`
- `GenerateBatch(inputs [][]int, opts ...GenerateOption) ([][]int, error)` — returns one output per input in order, sharing the same options; returns an error if any request fails.
- `GenerateBatchContext(ctx context.Context, inputs [][]int, opts ...GenerateOption) ([][]int, error)`
- `Chat(tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error)`
- `ChatContext(ctx context.Context, tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error)`
- `Stats() EngineStats` — `EngineStats{MaxBatch, PageSize, MaxKVBlocks, MaxQueueSize, FreeKVBlocks, ActiveRequests, PendingRequests}`
- `Close() error` — stops the scheduler and releases the paged KV cache (close before `model.Close()`).
- Engine options: `WithMaxBatchSize(n)`, `WithKVPageSize(n)`, `WithMaxKVBlocks(n)`, `WithMaxQueueSize(n)`, `WithRequestTimeout(d)`; defaults are `4` concurrent sequences, `16` tokens per page, `128` total pages, unbounded pending queue and no default request timeout.
- Request options: `WithContext(ctx)` and `WithPriority(p)` (plus all generation options).
- Sentinel errors: `ErrEngineClosed`, `ErrEngineQueueFull`.

`Engine` supports the same dense, MoE and Gemma families as `CausalLM`, on CPU and CUDA, including quantized GGUF weights.

## Runtime and Architecture Notes

- Every model has a shared front end (config parsing, weight validation, architecture registry) and a device backend selected at load time. CPU and CUDA backends implement the same internal `causalModel` interface, so generation, sampling, chat templates and the public API are device-independent.
- **CPU backend**: `mmap`-ed weights in bf16/f16/f32 or quantized GGUF blocks; AVX2+FMA bf16 dot products on amd64; direct blockwise quantized dot products (no full-row dequantization in the decode path) and tiled batched prefill that reuses weight rows across up to 8 tokens; pure Go fallback on other platforms.
- **CUDA backend**: non-quantized weights uploaded to VRAM as bf16; quantized GGUF weights uploaded in compressed block form and dequantized on the fly by fused linear/embedding kernels; f32 activations and KV cache; dynamically loaded driver API via `purego`; custom PTX kernels for GEMV, tiled shared-memory GEMM, quantized GEMV/GEMM, RMSNorm, RoPE, GQA causal attention with sliding window/online softmax, paged KV append/attention/gather (continuous batching), SiLU/GELU and elementwise ops.
- **Engine and paged KV cache**: `engine.go` implements the request queue, page allocator, block tables and continuous-batching scheduler; `paged_kv.go` implements CPU paged forward passes for dense and Gemma models; `cuda_paged.go` implements the CUDA paged cache, per-item RoPE tables and paged forward pass. Physical pages are shared across all requests and reused immediately after completion. The scheduler batches prompt prefill chunks with decode tokens from other sequences in one forward call (`tokens`, `positions` and page tables are indexed per token).
- **GGUF loader**: `gguf.go` parses GGUF v2/v3 headers, metadata and tensor infos with `mmap`-backed tensor views; `quant.go` implements the GGML block layouts and dequantization; `gguf_model.go` derives `modelConfig`, canonicalizes tensor names (including Llama/Mistral QK un-permutation, Phi-3 fused projections, Gemma norm offsets and Qwen3-MoE packed expert splitting), and maps GGUF metadata tokenizers/chat templates in `gguf_tokenizer.go`.
- Quantized GGUF weights stay compressed in RAM and VRAM; only small per-row/per-block dequantized values are produced on the fly during computation. F32/F16/BF16 safetensors and GGUF tensors can be mixed in the same model (for example F32 norms alongside Q4_K weights).
- **Dense families share one implementation**: Phi-3/Phi-3.5/Phi-4-mini/Phi-4 fuse `qkv_proj` and `gate_up_proj`; the loader exposes zero-copy row views as separate Q/K/V and gate/up tensors, so the same forward path serves all dense models. OLMo 2 branches to full-width Q/K RMSNorm plus post-attention/post-FFN norms; Granite applies embedding/attention/residual/logits multipliers; SmolLM3 skips RoPE on layers marked NoPE; Nanbeige loops logical layers over shared physical weights; MiniMax-M2 uses full-width Q/K RMSNorm, partial RoPE and sigmoid+bias MoE routing; Muse Glimmer applies centered pre/post norms, embedding/QK weightless norms, an attention output gate, sliding/NoPE layers and a logits multiplier; Qwen3-MoE replaces the dense MLP with a sparse router + per-expert SwiGLU block (CPU grouped by expert, CUDA grouped gather/GEMM/scatter with host routing) and falls back to the dense MLP on `mlp_only_layers`.
- **LongRoPE**: models with `longrope` rope scaling keep short and long inverse-frequency tables. Prompt prefill and generation select the table from the sequence length; `Generate` rebuilds the KV cache once when the sequence grows past `original_max_position_embeddings`.
- Prompt tokens are pre-filled in chunks (CPU: 8 tokens, CUDA: 16 tokens); generated tokens are decoded one at a time with the KV cache.
- The per-call KV cache starts small and grows geometrically up to the maximum sequence length needed for the call, on both backends. The `Engine` instead allocates a fixed pool of physical pages up front and allocates them to sequences on demand.
- The Engine's single scheduler goroutine batches prefill chunks and decode tokens across active sequences; on CUDA, paged attention runs one warp per (query token, head) over the page table and returns logits only for sequences that sampled a token.

## Limitations

- **CUDA backend**: Linux only in this release, NVIDIA GPUs with compute capability 8.0+ (Ampere or newer), and an installed NVIDIA driver. No CUDA toolkit or cuBLAS is needed. macOS/Metal, Windows CUDA, AMD ROCm and Vulkan are not supported yet.
- **Quantization formats**: GGUF `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` (plus F32/F16/BF16) are supported. `Q2_K`, `Q3_K`, IQ*, TQ*, MXFP4, AWQ/GPTQ/MLX and in-place quantization/export are not implemented. CPU quantized decode is scalar Go and slower per token than the AVX2 bf16 path on small models; it mainly trades throughput for a much smaller memory footprint.
- **CPU inference** is available everywhere but slower than GPU; single-token decode is bound by memory bandwidth.
- **Per-call single sequence vs. Engine batching**: `CausalLM.Generate`/`Chat` process one sequence per call (multiple calls can still run concurrently, each with its own KV cache/stream). Use `Engine` for continuous batching of many sequences over a shared paged KV cache. On CUDA, an Engine batch can contain at most 16 tokens per forward step (`WithMaxBatchSize` up to 16); on CPU there is no fixed small cap beyond the page pool and memory.
- **Mixture-of-experts**: the sparse MoE path currently supports Qwen3-MoE (`qwen3_moe`) and MiniMax-M2 (`minimax_m2`); other MoE/MLA/SSM architectures are not implemented yet. CUDA MoE routing is performed on the host after each layer's router projection (one stream sync per MoE layer), prioritizing correctness over latency for this initial implementation.
- Context cancellation is cooperative: it is observed at token boundaries in `Generate`/`Chat` and at scheduler/token boundaries in the `Engine`; an in-flight prefill or model forward step completes before cancellation takes effect. There is no way to interrupt a running CUDA kernel mid-step.
- No tool calling, image/audio input or multimodal inference (Gemma 3 and Muse Glimmer run their text part only). MiniMax-M2's official FP8 safetensors with `weight_scale_inv` are not loaded; use a GGUF conversion or BF16/FP32 weights.
- Chat templates support a commonly used subset of Jinja: `if/elif/else`, `for/else` (including loop filters such as `for x in items if cond`), `loop.*`, `set`, `namespace`, slicing, `~` string concatenation, transparent `{% generation %}`/`{% endgeneration %}` markers, common filters (`trim`, `length`, `tojson`, `default`, `join`, `selectattr`, `rejectattr`, ...), tests (`defined`, `string`, `iterable`, `mapping`, `none`, `equalto`/`eq`, `ne`, `in`, ...), `strftime_now` and `raise_exception`. Advanced Jinja features outside this subset (macros, imports) are not supported.
- `Chat` works with text-only `Message` values; extra template variables can be passed with `WithTemplateVariable`.
- Custom Python code requiring `trust_remote_code` is not executed.

## Testing

```bash
go test ./...
go test -race ./...
```

The repository tests require no network access: they cover synthetic tokenizers (Metaspace/byte-fallback/Strip, Split invert+Removed, lookahead patterns, streaming parity), GGUF metadata tokenizers (GPT-2 presets including `dbrx`/`refact`/`smaug-bpe`/`minimax-m2`/`inkling2` and SentencePiece score-based BPE), GGUF v2/v3 parsing/config/canonicalization for all families, GGML quantization dequantization against reference golden blocks, end-to-end generation with tiny synthetic safetensors and quantized GGUF models (including mixed Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K weights, OLMo 2/Granite/SmolLM3, Qwen3-MoE, Nanbeige, MiniMax-M2 and Muse Glimmer with packed 3D quantized experts) on CPU and (when a CUDA GPU is present) CUDA, the continuous-batching Engine (CPU/CUDA parity with `Generate`, multi-prompt `GenerateBatch`, concurrent requests, page reuse, KV exhaustion, LongRoPE boundary rebuilds, streaming `Chat`), Jinja macros/tests/filters, safetensors parsing, configuration, RoPE/LongRoPE math and boundary switching, sampling, the chat template engine, concurrency, batched prefill parity and the download logic (against a local test server). CUDA tests skip automatically on machines without an NVIDIA GPU.

Smoke test with a real model (CPU by default, or set `GOFORMER_TEST_DEVICE`):

```bash
GOFORMER_TEST_MODEL=/path/to/model-dir go test -run TestIntegrationRealModel -v
GOFORMER_TEST_MODEL=/path/to/model-dir GOFORMER_TEST_DEVICE=cuda go test -run TestIntegrationRealModel -v
```

To regenerate the embedded PTX after changing `cuda_kernels.cu` (not needed for normal builds; see `scripts/gen-cuda-ptx.sh`):

```bash
CUDA_PATH=/path/to/cuda ./scripts/gen-cuda-ptx.sh
```

## Examples

- [`examples/quickstart`](examples/quickstart/main.go) — the complete `AutoTokenizer` / `AutoModelForCausalLM` / `Generate` flow shown above.
- [`examples/chat`](examples/chat/main.go) — configurable streaming `Chat` example with a `-device` flag:

```bash
go run ./examples/chat -model "Qwen/Qwen2.5-0.5B-Instruct" "What is the Go programming language?"
go run ./examples/chat -model "Qwen/Qwen2.5-0.5B-Instruct" -device cuda "What is the Go programming language?"
```

- [`examples/gpu`](examples/gpu/main.go) — GPU-focused example: lists the CUDA devices reported by the driver, loads the model on CUDA with `WithDevice`, streams the answer and reports time-to-first-token and decode tokens/s (also supports `-device auto` and `-device cpu`):

```bash
go run ./examples/gpu -model "Qwen/Qwen2.5-0.5B-Instruct" "What is the Go programming language?"
go run ./examples/gpu -model "Qwen/Qwen2.5-0.5B-Instruct" -greedy -max-new-tokens 64 "What is 2+2?"
```

## Contributing and Architecture

- Contribution guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Architecture and file map: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Steps for adding a new model family are documented in `docs/ARCHITECTURE.md`; families are added through the `registerArchitecture` registry.

## License

This project is distributed under the [MIT License](LICENSE). You are responsible for complying with the licenses of the models you download (e.g. Llama, Gemma).
