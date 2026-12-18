# Goformer

[![Go Reference](https://pkg.go.dev/badge/github.com/coderianx/goformer.svg)](https://pkg.go.dev/github.com/coderianx/goformer)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Goformer is a pure Go inference library that runs Hugging Face language models directly, without Python and without CGO. Its API is inspired by the Python `transformers` library: you give it a model name, Goformer downloads the files from the Hugging Face Hub (or reads them from its cache), loads the tokenizer and the model, applies the chat template and generates text.

```go
tokenizer, err := goformer.AutoTokenizer.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")
model, err := goformer.AutoModelForCausalLM.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")
```

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Supported Models](#supported-models)
- [Verified Models](#verified-models)
- [Generation Options](#generation-options)
- [Loading Options](#loading-options)
- [API Summary](#api-summary)
- [Runtime and Performance](#runtime-and-performance)
- [Limitations](#limitations)
- [Testing](#testing)
- [Examples](#examples)
- [Contributing and Architecture](#contributing-and-architecture)
- [License](#license)

## Features

- **Pure Go, no CGO**: builds with a single `go build`; no Python, PyTorch or external runtime required.
- **Transformers-style API**: `AutoTokenizer.FromPretrained`, `AutoModelForCausalLM.FromPretrained`, `ApplyChatTemplate`, `Generate`, `Decode`.
- **Hugging Face Hub integration**: automatic download by model ID, caching, reuse, sharded (`model.safetensors.index.json`) and single-file `safetensors` support, and resumable downloads using HTTP Range.
- **Supported architectures**:
  - Qwen2 / Qwen2.5 (`Qwen2ForCausalLM`)
  - Llama 3.x / 3.2 (`LlamaForCausalLM`; `llama3`, `linear` and `yarn` RoPE scaling)
  - Qwen3 (`Qwen3ForCausalLM`; thinking mode can be disabled through a template variable)
  - Gemma 2 (`Gemma2ForCausalLM`)
  - Gemma 3 (`Gemma3ForCausalLM`, and the language-model part of `Gemma3ForConditionalGeneration` for 4B+ multimodal checkpoints)
- **Fast tokenizer**: `tokenizer.json` (BPE) support; byte-level (Qwen/Llama), SentencePiece-style byte-fallback (Gemma), `Digits`, added/special tokens, BOS/EOS post-processors.
- **Jinja chat template engine**: dependency-free subset that matches the Qwen2.5, Qwen3, Llama 3.2, Gemma 2 and Gemma 3 templates.
- **Generation options**: `max_new_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `do_sample`, `seed`, token callbacks and streaming text output.
- **Accelerated kernels**: bf16 matrix-vector products with AVX2+FMA on amd64; portable pure Go fallback on other platforms.
- **Memory friendly**: weights are `mmap`-ed from disk without copying; the KV cache grows on demand.
- **Concurrency-safe**: multiple `Generate`/`Chat` calls can run concurrently on the same model.

## Installation

```bash
go get github.com/coderianx/goformer
```

Requires Go 1.24+ and a Hugging Face model that ships a `tokenizer.json`.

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

## Supported Models

| Family | `config.json` architecture | Example model IDs |
|---|---|---|
| Qwen2 / Qwen2.5 | `Qwen2ForCausalLM` | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct` |
| Llama 3.x / 3.2 | `LlamaForCausalLM` | `meta-llama/Llama-3.2-1B-Instruct`, `unsloth/Llama-3.2-1B-Instruct`, `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Qwen3 | `Qwen3ForCausalLM` | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` |
| Gemma 2 | `Gemma2ForCausalLM` | `google/gemma-2-2b-it`, `unsloth/gemma-2-2b-it` |
| Gemma 3 | `Gemma3ForCausalLM`, `Gemma3ForConditionalGeneration` | `google/gemma-3-1b-it`, `google/gemma-3-4b-it`, `unsloth/gemma-3-4b-it` |

Notes:

- Gated repositories such as `meta-llama/*` and `google/gemma*` require accepting the license on Hugging Face and using the `HF_TOKEN` environment variable or the `goformer.WithToken("hf_...")` option. Open mirrors of the same models (for example `unsloth/*`) work without a token.
- Gemma 3 4B+ checkpoints are multimodal, but Goformer loads only the language-model part; image input is not supported.
- Only `safetensors` weights (`F32`, `F16`, `BF16`) are supported. `.bin`, GGUF and quantized checkpoints are not supported.
- Only "fast" tokenizers with a `tokenizer.json` are supported. Legacy slow tokenizers that only ship `tokenizer.model` / `vocab.json` are not supported.
- Fine-tunes that use the same architecture (for example Qwen2.5-Coder/Math, Llama/Gemma derivatives) work without any extra code as long as their configs are compatible.

## Verified Models

The following models were verified against Python `transformers` (PyTorch, float32, CPU) outputs:

| Model | Verification |
|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Logits matched within ~4e-5; greedy tokens and repetition-penalized generation matched exactly |
| `Qwen/Qwen3-0.6B` | Logits matched within ~7e-5; greedy tokens matched; `enable_thinking=false` works |
| `unsloth/Llama-3.2-1B-Instruct` | Logits matched within ~4e-5; greedy tokens matched |
| `unsloth/gemma-2-2b-it` | Greedy tokens matched exactly |
| `unsloth/gemma-3-1b-it` | Logits matched within ~5e-5; on a 569-token long context (past the sliding window) logits and tokens also matched |
| `unsloth/gemma-3-4b-it` | Sharded weights, `text_config`, legacy `language_model.model.` prefix, linear RoPE and tied embedding paths produced coherent output |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | Fresh Hub download, tokenizer parity, chat and cache reload verified |

In addition, the tokenizer was compared against 6 real tokenizers through Python `tokenizers` on 250 random strings (no encode/decode differences).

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

`Generate` returns the input tokens followed by the newly generated tokens (including EOS), matching `transformers`. Defaults are read from `generation_config.json` at load time; options you pass explicitly override those defaults.

## Loading Options

`LoadTokenizer`, `LoadModel`, `AutoTokenizer.FromPretrained` and `AutoModelForCausalLM.FromPretrained` accept the following `LoadOption` values:

| Option | Description |
|---|---|
| `WithCacheDir(dir)` | Cache directory for downloaded files. Default: `$GOFORMER_CACHE`, or `<user cache dir>/goformer`. |
| `WithRevision(rev)` | Hub revision (branch, tag or commit). Default `main`. |
| `WithToken(token)` | Access token for gated/private repositories. Default: `$HF_TOKEN` or `$HUGGING_FACE_HUB_TOKEN`. |
| `WithEndpoint(url)` | Hub endpoint (for mirrors). Default: `$HF_ENDPOINT` or `https://huggingface.co`. |
| `WithLocalFilesOnly()` | Disables network access; files must already be cached or available locally. |
| `WithProgress(fn)` | Download progress via a `func(file string, downloaded, total int64)` callback. |
| `WithHTTPClient(c)` | Custom `*http.Client`. |

A local model directory can also be passed directly:

```go
model, err := goformer.AutoModelForCausalLM.FromPretrained("./models/qwen2.5-0.5b")
```

The directory must contain `config.json`, `tokenizer.json` and `model.safetensors` (or `model.safetensors.index.json` plus its shards).

## API Summary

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
model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID) // or goformer.LoadModel(modelID)
defer model.Close()
```

- `Generate(inputIDs []int, opts ...GenerateOption) ([]int, error)`
- `Chat(tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error)`
- `Close() error` — releases the `mmap`-ed files; do not use the model after closing it.
- `ModelType() string`, `VocabSize() int`, `MaxPosition() int`

`CausalLM` is safe for concurrent use: every `Generate`/`Chat` call allocates its own KV cache and scratch buffers. Do not call `Close` concurrently with generation.

## Runtime and Performance

- Weights are `mmap`-ed and kept in `bf16`/`f16` in place; activations are `float32`.
- Generation is layer-by-layer for a single sequence (batch=1). Prompt tokens fill the KV cache one by one, then every new token runs through all layers.
- On amd64 CPUs the AVX2+FMA kernel is selected automatically; other architectures use a pure Go loop (slower; numeric results may differ negligibly).
- Example: on a 20-thread i7-13650HX, `Qwen/Qwen2.5-0.5B-Instruct` generates at roughly 11 tokens/s with greedy decoding (60 new tokens). Speed depends on the CPU, memory bandwidth and model size.
- On long prompts the initial tokens are produced more slowly than with batched prefill because prompt tokens are processed one at a time.

## Limitations

- CPU inference only (v1). No GPU/CUDA support.
- Batch size 1; for multiple concurrent requests, run multiple `Generate` calls in parallel.
- No tool calling, image/audio input or multimodal inference (Gemma 3 runs its text part only).
- Chat templates support a commonly used subset of Jinja: `if/elif/else`, `for/else`, `loop.*`, `set`, `namespace`, slicing, common filters (`trim`, `length`, `tojson`, `default`, `join`, ...), tests (`defined`, `string`, `iterable`, `mapping`, `none`, ...), `strftime_now` and `raise_exception`. Advanced Jinja features outside this subset (macros, imports) are not supported.
- `Chat` works with text-only `Message` values; extra template variables can be passed with `WithTemplateVariable`.
- Only `safetensors` (F32/F16/BF16) and fast `tokenizer.json` (BPE) are supported; custom Python code requiring `trust_remote_code` is not executed.

## Testing

```bash
go test ./...
```

The repository tests require no network access: they cover synthetic tokenizers, end-to-end generation with tiny synthetic models, safetensors parsing, configuration, RoPE math, sampling, the chat template engine, concurrency and the download logic (against a local test server).

Quick smoke test with a real model:

```bash
GOFORMER_TEST_MODEL=/path/to/model-dir go test -run TestIntegrationRealModel -v
```

## Examples

- [`examples/quickstart`](examples/quickstart/main.go) — the complete `AutoTokenizer` / `AutoModelForCausalLM` / `Generate` flow shown above.
- [`examples/chat`](examples/chat/main.go) — configurable streaming `Chat` example:

```bash
go run ./examples/chat -model "Qwen/Qwen2.5-0.5B-Instruct" "What is the Go programming language?"
```

## Contributing and Architecture

- Contribution guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Architecture and file map: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Steps for adding a new model family are documented in `docs/ARCHITECTURE.md`; families are added through the `registerArchitecture` registry.

## License

This project is distributed under the [MIT License](LICENSE). You are responsible for complying with the licenses of the models you download (e.g. Llama, Gemma).
