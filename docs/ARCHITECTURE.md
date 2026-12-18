# Goformer Architecture

This document describes the internal structure of Goformer, the file layout, and where new features (especially new model families and backends) should be added.

## Design Principles

1. **Pure Go, no CGO**: all inference runs in Go. Platform-specific code (mmap, AVX2) is isolated behind build tags with safe fallbacks.
2. **Small and stable public API**: users only see `AutoTokenizer`, `AutoModelForCausalLM`, `Generate`, `Chat` and their options. Everything else is unexported.
3. **Weights stay in place**: `safetensors` files are `mmap`-ed; `bf16`/`f16` weights are fed to the kernels without copying.
4. **Families are added through a registry**: every model family implements the `causalModel` interface and registers itself in `init()` via `registerArchitecture`.
5. **Unverified architectures are not "supported"**: every family needs synthetic tests and a comparison of real model logits against a PyTorch reference.

## Layers

```
┌─────────────────────────────────────────────────────────────┐
│ Public API                                                  │
│ model.go · generate.go · chat.go · tokenizer.go             │
├──────────────────────────┬──────────────────────────────────┤
│ Tokenizer pipeline       │ Chat template engine             │
│ tokenizer.go · bpe.go    │ chat_template.go · jinja_*.go    │
├──────────────────────────┴──────────────────────────────────┤
│ Hub, cache and file formats                                 │
│ hub.go · safetensors.go · mmap_unix.go · mmap_other.go      │
├─────────────────────────────────────────────────────────────┤
│ Model layer                                                 │
│ config.go · architectures.go · model_dense.go · model_gemma │
├─────────────────────────────────────────────────────────────┤
│ Compute kernels                                             │
│ compute.go · dot_amd64.go/.s · dot_other.go                 │
└─────────────────────────────────────────────────────────────┘
```

## File Map

| File | Responsibility |
|---|---|
| `model.go` | `AutoTokenizer` / `AutoModelForCausalLM`, model loading, weight store, `CausalLM` and metadata |
| `generate.go` | `Generate`, generation options, sampling (temperature/top-k/top-p/repetition penalty) |
| `chat.go` | `Chat`, `ChatOption`, streaming and incremental decoding |
| `config.go` | `config.json` parsing, family detection, normalized `modelConfig`, RoPE frequencies |
| `architectures.go` | Model family registry (`registerArchitecture`, `architectureBuilderFor`) |
| `model_dense.go` | Dense transformer core for Qwen2/Qwen2.5, Llama 3.x and Qwen3; `runState`, KV cache |
| `model_gemma.go` | Gemma 2 and Gemma 3 core (4 norms, QK-norm, softcaps, sliding window, local/global RoPE) |
| `compute.go` | Matrix-vector products, parallel work pool, RMSNorm, activations, softmax, attention, RoPE |
| `dot_amd64.s/.go` | bf16 dot product with AVX2+FMA; CPU feature detection |
| `dot_other.go` | Pure Go fallback for non-amd64 platforms |
| `safetensors.go` | safetensors header and tensor views, F32/F16/BF16 conversions |
| `mmap_unix.go`, `mmap_other.go` | Platform-specific file mapping |
| `hub.go` | Hugging Face Hub downloads, cache, HTTP Range resume, progress callback |
| `tokenizer.go` | `Tokenizer`, added-token splitting, encode/decode, incremental decoder |
| `bpe.go` | `tokenizer.json` parsing, BPE, normalizer/pre-tokenizer/decoder/post-processor components |
| `chat_template.go` | Public chat template API and render loop |
| `jinja_lex.go` | Template and expression lexers |
| `jinja_parse.go` | Template AST and expression parser |
| `jinja_eval.go` | Value model, variable scopes, node evaluation, methods, builtins |
| `jinja_filters.go` | Filters (`trim`, `length`, `tojson`, `default`, `join`, ...) |
| `jinja_ops.go` | Tests (`is defined`, `is string`, ...) and operators |
| `jinja_strftime.go` | `strftime_now` formatting |
| `version.go` | Package documentation and version constant |

Test files live in the same package (`*_test.go`). The synthetic model/tokenizer builders are in `testutil_test.go`; the real-model test is in `integration_test.go` and runs when `GOFORMER_TEST_MODEL` is set.

## Data Flow

### Loading

```
LoadModel(modelID)
  └─ resolveModelDir        (local directory or cache path)
  └─ LoadOption values      (token, revision, endpoint, progress...)
  └─ ensureFiles            (config.json, generation_config.json, index, shards)
  └─ parseModelConfig       (family detection + normalized modelConfig)
  └─ loadGenDefaults        (generation defaults and EOS list)
  └─ openWeightStore        (mmap safetensors files, build tensor map)
  └─ architectureBuilderFor (builder registered for the family)
       └─ newDenseModel / newGemmaModel
            └─ locate weights, validate shapes, convert norms/biases to float32
```

### Generation

```
Generate(inputIDs, opts...)
  └─ resolveGenSettings     (generation_config.json + explicit options)
  └─ newRunState            (scratch buffers + growable KV cache)
  └─ prefill: forwardToken for every prompt token
  └─ loop:
       ├─ repetition penalty
       ├─ greedy argmax or sampleNextToken (temperature → top-k → top-p → softmax)
       ├─ EOS / max_new_tokens / callback checks
       └─ forwardToken + logits
```

In every model family `forwardToken(tokenID, pos, st)` follows the same contract: embed the token, run the attention and MLP blocks in each layer, write K/V into `st.kCache` / `st.vCache`, and leave the final hidden state in `st.x`. `logits(st, out)` applies the lm_head multiplication (or tied embedding) after the final layer norm, followed by any logit softcap.

## Adding a New Model Family

1. **Config**: add the new `architectures` / `model_type` values to the family mapping in `parseModelConfig` (`config.go`) and set the family defaults (norm eps, activation, RoPE, sliding window...).
2. **Model file**: create `model_<family>.go`. If it is a simple variant, consider extending `denseModel` / `gemmaModel`; otherwise build your own struct implementing `causalModel`:
   - `newRunState(cacheLen int) *runState`
   - `forwardToken(tokenID, pos int, st *runState)`
   - `logits(st *runState, out []float32)`
   - `vocabSize() int`, `maxPosition() int`
3. **Registration**: call `registerArchitecture("family", buildFn)` in `init()` in the same file.
4. **Weight loading**: use `pickTensor` / `mustWeight` and `mustMatrix` / `mustVector` against the `weightStore`; return descriptive errors for missing weights or mismatched shapes.
5. **Tokenizer / template**: add new tokenizer components to `bpe.go` and template features to `jinja_*.go` if required, and compare against Python `tokenizers` / `transformers`.
6. **Tests**:
   - Add the family to the synthetic model builder in `testutil_test.go` (load + `Generate` + `Chat` + close).
   - Prefer comparing real model logits with a PyTorch reference; run the integration test with `GOFORMER_TEST_MODEL`.
   - Update the supported models table in `README.md`.

## Extension Points

- **New backends (GPU, quantization)**: weight access is concentrated in `tensor` and the `matvec` functions. When adding a backend abstraction, the buffers in `runState` can be delegated to the backend without changing the public API.
- **MoE / MLA / SSM families**: the `causalModel` interface is independent of layer type. A new family can define its own `forwardToken` and `runState` layout; `registerArchitecture` keeps `LoadModel` unchanged.
- **Batched prefill**: `runState` and `forwardToken` are designed for a single position. If batched prefill is added, introduce a separate `prefill(tokens)` path and call it from `Generate`.
- **Splitting into subpackages**: all internal code currently lives in one package, which makes it easy for tests to reach internals and for kernels to call AVX2 functions directly. If the package grows substantially, it can be split into `internal/tokenizer`, `internal/jinja`, `internal/model` and `internal/backend`; the registry is designed not to obstruct that.
- **Streaming and tokenizer**: `textStreamDecoder` safely handles invalid UTF-8 sequences; new decoder types plug into the `tokenDecoder` interface.
