# Goformer Architecture

This document describes the internal structure of Goformer, the file layout, and where new features (model families, devices, kernels, tokenizer components) should be added.

## Design Principles

1. **Pure Go, no CGO**: CPU inference is pure Go; platform-specific code (mmap, AVX2) is isolated behind build tags with safe fallbacks. The optional CUDA backend loads the NVIDIA driver dynamically through `purego` and embeds precompiled PTX, so neither CGO nor a CUDA toolkit is needed at build time.
2. **Device selection is a first-class option**: the same model code runs on CPU or CUDA. `WithDevice("cpu" | "cuda" | "cuda:N" | "auto")` chooses the backend at load time; CPU is the default.
3. **Small and stable public API**: users only see `AutoTokenizer`, `AutoModelForCausalLM`, `Generate`, `Chat`, `WithDevice`, `AvailableDevices` and their options. Everything else is unexported.
4. **Weights stay in place on CPU**: `safetensors` files are `mmap`-ed; `bf16`/`f16` weights are consumed directly by the kernels. On CUDA, weights are uploaded once to VRAM as bf16.
5. **Families are added through a registry**: every model family implements the `causalModel` interface and registers itself in `init()` via `registerArchitecture`.
6. **Unverified architectures are not "supported"**: every family needs synthetic tests and a comparison of real model logits against a PyTorch reference, on every backend it claims to support.

## Layers

```
┌─────────────────────────────────────────────────────────────────────┐
│ Public API                                                          │
│ model.go · device.go · generate.go · chat.go · tokenizer.go         │
├───────────────────────────────┬─────────────────────────────────────┤
│ Tokenizer pipeline            │ Chat template engine                │
│ tokenizer.go · bpe.go         │ chat_template.go · jinja_*.go       │
├───────────────────────────────┴─────────────────────────────────────┤
│ Hub, cache and file formats                                         │
│ hub.go · safetensors.go · mmap_unix.go · mmap_other.go              │
├─────────────────────────────────────────────────────────────────────┤
│ Model layer                                                         │
│ config.go · architectures.go · model_dense.go · model_gemma.go      │
├───────────────────────────────┬─────────────────────────────────────┤
│ CPU execution                 │ CUDA execution                      │
│ compute.go · cpu_prefill.go   │ cuda_select.go · cuda_driver*.go    │
│ dot_amd64.go/.s · dot_other.go│ cuda_ops.go · cuda_model_*.go       │
│                               │ cuda_ptx.go · cuda_kernels.cu/.ptx  │
└───────────────────────────────┴─────────────────────────────────────┘
```

## File Map

| File | Responsibility |
|---|---|
| `model.go` | `AutoTokenizer` / `AutoModelForCausalLM`, model loading, weight store, `CausalLM`, `Close`, metadata |
| `device.go` | `DeviceInfo`, `AvailableDevices`, `WithDevice`, device string parsing |
| `generate.go` | `Generate`, generation options, sampling (temperature/top-k/top-p/repetition penalty) |
| `chat.go` | `Chat`, `ChatOption`, streaming and incremental decoding |
| `config.go` | `config.json` parsing, family detection, normalized `modelConfig`, standard RoPE scaling and LongRoPE frequencies |
| `architectures.go` | Model family registry (`registerArchitecture`, `architectureBuilderFor`) |
| `model_dense.go` | Dense transformer for Qwen2/Qwen2.5, Llama 3.x/3.2, Qwen3, Mistral/Ministral and Phi-3/Phi-3.5/Phi-4-mini/Phi-4: `causalModel` methods, CPU decode, CPU batched prefill, `runState`, KV cache; fused Phi-3 row slicing, sliding window, partial rotary and LongRoPE table selection |
| `model_gemma.go` | Gemma 2 and Gemma 3 core (4 norms, QK-norm, softcaps, sliding window, local/global RoPE), CPU decode and prefill |
| `compute.go` | CPU kernels: matrix-vector products, parallel work pool, RMSNorm, activations, softmax, attention, RoPE |
| `cpu_prefill.go` | CPU batched prefill helpers: weight-reusing matmul, row norms, chunked causal attention |
| `dot_amd64.s/.go` | AVX2+FMA bf16 dot product; CPU feature detection |
| `dot_other.go` | Pure Go fallback for non-amd64 platforms |
| `safetensors.go` | safetensors header and tensor views, F32/F16/BF16 conversions |
| `mmap_unix.go`, `mmap_other.go` | Platform-specific file mapping |
| `hub.go` | Hugging Face Hub downloads, cache, HTTP Range resume, progress callback |
| `tokenizer.go` | `Tokenizer`, added-token splitting, encode/decode, incremental decoder (including leading `Strip` handling) |
| `bpe.go` | `tokenizer.json` parsing, BPE, normalizer/pre-tokenizer/decoder/post-processor components: byte-level, `Metaspace`, `Split` (with `invert`/`Removed`), `Digits`, `Strip` decoder finalizer, pure-Go `regexp2` fallback for lookaround regex patterns |
| `chat_template.go` | Public chat template API and render loop |
| `jinja_lex.go` | Template and expression lexers |
| `jinja_parse.go` | Template AST and expression parser |
| `jinja_eval.go` | Value model, variable scopes, node evaluation, methods, builtins; attribute restriction on strings/lists |
| `jinja_filters.go` | Filters (`trim`, `length`, `tojson`, `default`, `join`, `selectattr`, `rejectattr`, ...) |
| `jinja_ops.go` | Tests (`is defined`, `is string`, `equalto`/`eq`, `ne`, `in`, ...) and operators |
| `jinja_strftime.go` | `strftime_now` formatting |
| `cuda_select.go` | Converts a loaded CPU model into its CUDA counterpart |
| `cuda_driver.go` | CUDA driver function table, device enumeration, context, module loading, kernel launch argument packing, memory pools |
| `cuda_driver_linux.go` / `cuda_driver_other.go` | Runtime `libcuda.so.1` loading via `purego` (Linux) / unsupported-platform stub |
| `cuda_ops.go` | Device tensors, `cudaRunState`, KV cache growth, kernel launch wrappers |
| `cuda_model_dense.go` | CUDA implementation of the dense families including Mistral/Ministral and Phi-3/Phi-3.5/Phi-4-mini/Phi-4 (decode + batched prefill + logits + LongRoPE selection) |
| `cuda_model_gemma.go` | CUDA implementation of Gemma 2/3 |
| `cuda_ptx.go` | Embeds `cuda_kernels.ptx` into the binary |
| `cuda_kernels.cu` | CUDA C kernel source |
| `cuda_kernels.ptx` | Generated PTX (committed; regenerate with `scripts/gen-cuda-ptx.sh`) |
| `version.go` | Package documentation and version constant |

Test files live in the same package (`*_test.go`). The synthetic model/tokenizer builders are in `testutil_test.go`; CUDA tests (`cuda_test.go`) skip automatically when no CUDA device is available; the real-model test is in `integration_test.go` and runs when `GOFORMER_TEST_MODEL` is set (optionally with `GOFORMER_TEST_DEVICE=cuda`).

## Data Flow

### Loading

```
LoadModel(modelID, opts...)
  ├─ parseDeviceSpec          (cpu / cuda / cuda:N / auto)
  ├─ resolveModelDir          (local directory or cache path)
  ├─ ensureFiles              (config.json, generation_config.json, index, shards)
  ├─ parseModelConfig         (family detection + normalized modelConfig)
  ├─ loadGenDefaults          (generation defaults and EOS list)
  ├─ openWeightStore          (mmap safetensors files, build tensor map)
  ├─ architectureBuilderFor   (builder registered for the family)
  │    └─ newDenseModel / newGemmaModel   (validates and prepares host weights)
  └─ if device is cuda / auto:
       uploadModelToCUDA
         ├─ newCUDAContext      (driver init, primary context, embedded PTX module)
         ├─ memInfo check       (weight byte estimate vs free VRAM)
         └─ newCUDADenseModel / newCUDAGemmaModel
              └─ uploads weights: bf16 matrices, f32 vectors
```

With `WithDevice("auto")`, CUDA is attempted first; if the driver/GPU is unavailable, the compute capability is too old or the weights do not fit in free VRAM, the already-built CPU model is kept.

### Generation

```
Generate(inputIDs, opts...)
  ├─ resolveGenSettings       (generation_config.json + explicit options)
  ├─ newRunState              (CPU buffers or CUDA buffers + stream; KV cache start small)
  ├─ forwardTokens(inputIDs, 0, st)      batched prefill
  │    ├─ CPU: chunks of 8, token-major scratch, weight rows reused across tokens
  │    └─ CUDA: chunks of 16, dim-major scratch, tiled GEMM + chunked causal attention
  ├─ logits(st, out)
  │    ├─ CPU: lm_head matvec into host slice (+ final softcap)
  │    └─ CUDA: lm_head GEMV, stream sync, D2H copy of f32 logits (+ host softcap)
  └─ decode loop (one token at a time):
       ├─ repetition penalty
       ├─ greedy argmax or sampleNextToken (temperature → top-k → top-p → softmax)
       ├─ EOS / max_new_tokens / callback checks
       ├─ LongRoPE switch (Phi-3.5/Phi-4-mini): when pos reaches
       │    original_max_position_embeddings, allocate a new state and
       │    re-prefill all tokens with long-context frequencies
       └─ forwardToken + logits
```

`causalModel` is the device-independent contract:

```go
type generationState interface{ close() error }

type causalModel interface {
    newRunState(cacheLen int) (generationState, error)
    forwardToken(tokenID, pos int, st generationState) error
    forwardTokens(tokens []int, startPos int, st generationState) error
    logits(st generationState, out []float32) error
    vocabSize() int
    maxPosition() int
    close() error
}
```

The CPU implementation stores scratch buffers in `runState` (plus lazily allocated `cpuPrefillBuffers`); the CUDA implementation stores device pointers in `cudaRunState`. Generation, sampling and chat never need to know which backend is active.

### Dense family details (Mistral and Phi-3/Phi-3.5/Phi-4-mini/Phi-4)

- **Fused Phi-3 weights**: checkpoints store `self_attn.qkv_proj.weight` as `[qDim + 2*kvDim, hidden]` and `mlp.gate_up_proj.weight` as `[2*inter, hidden]`. `newDenseModel` validates the fused matrices and exposes Q/K/V and gate/up as zero-copy row slices (`sliceTensorRows`), so the rest of the dense forward pass is unchanged.
- **Sliding window**: `use_sliding_window` defaults to true for Mistral and Phi-3 configs. When `sliding_window > 0`, every layer uses windowed causal attention (matching the HF causal mask that masks positions `<= pos - sliding_window`).
- **Partial rotary**: `partial_rotary_factor` (0.75 for Phi-4-mini) reduces the rotary dimension used by RoPE while Q/K/V still use the full `head_dim`.
- **LongRoPE**: `rope_scaling.type == "longrope"` supplies `short_factor` and `long_factor` lists of length `ropeDim/2`. `newDenseModel` precomputes both inverse-frequency tables and the attention scale (`sqrt(1 + ln(max_pos/original_max_pos)/ln(original_max_pos))`, unless an explicit `attention_factor` is configured). `ropeForSeqLen(seqLen)` picks the long table when `seqLen > original_max_position_embeddings`; `forwardTokens` applies that choice to the whole chunk, and `forwardToken` selects per position. `Generate` detects `ropeSwitchAt()` and rebuilds the KV cache once at the boundary, matching `Phi3ForCausalLM.prepare_inputs_for_generation`.
- **Config defaults**: `original_max_position_embeddings` may appear at the top level or inside `rope_scaling`; `rms_norm_eps` defaults to `1e-5` for Phi-3; `head_dim` may be absent (derived as `hidden_size / num_attention_heads`) or explicit (e.g. Ministral).

## CUDA Backend Internals

- **Driver loading**: `cuda_driver_linux.go` opens `libcuda.so.1` with `purego.Dlopen`, resolves driver symbols with `Dlsym` and registers them into the `cudaLib` function table. No CGO, no link-time CUDA dependency.
- **Context binding**: CUDA contexts are per host thread. Every operation group runs inside `cudaContext.withCtx`, which calls `runtime.LockOSThread`, binds the primary context with `cuCtxSetCurrent` and unlocks afterwards. This makes concurrent `Generate` calls safe: each call has its own `cudaRunState` (stream, scratch buffers, KV cache) while sharing read-only weights.
- **Embedded PTX**: `cuda_kernels.cu` is compiled to PTX targeting `sm_80`. The PTX is embedded with `go:embed` and loaded once per model context via `cuModuleLoadData`; the driver JITs it for the actual GPU (compute capability 8.0+ is enforced). `scripts/gen-cuda-ptx.sh` regenerates the PTX with `nvcc` when available, or with `clang++` + `llc` + an existing CUDA include/libdevice tree.
- **Memory**: each model and each generation state owns a `cudaPool` that tracks device allocations and frees them on `Close` or state close. The KV cache grows geometrically on demand (`cuMemcpyDtoD` copies the old contents).
- **Kernel arguments**: `cudaContext.launch` packs Go values (`uintptr`, `int`/`int32`, `uint32`, `float32`) into the pointer array expected by `cuLaunchKernel`.
- **Kernels** in `cuda_kernels.cu`:
  - `k_embed_1d`, `k_embed_dm` — embedding gather (decode / chunk),
  - `k_gemv_bf16` — warp-per-row decode matvec with optional bias,
  - `k_gemm_bf16_dm` — tiled shared-memory GEMM for up to 16 tokens (padded token-major shared tile to avoid bank conflicts),
  - `k_rmsnorm_dm`, `k_rmsnorm_heads_dm` — RMSNorm and per-head QK-norm in dim-major layout,
  - `k_rope_dm` — RoPE using host-computed cos/sin tables (exact `math.Sincos` values, uploaded per chunk),
  - `k_attention_dm` — GQA causal attention with sliding window, optional softcap and online softmax; one warp per (query token, head), works for decode and prefill,
  - `k_silu`, `k_gelu`, `k_mul`, `k_add_inplace`, `k_add`, `k_copy`,
  - `k_append_kv`, `k_extract_last` — KV cache layout conversion and last-token extraction.
- **Layouts**: CUDA activations are dim-major `[dim][C]` with `C=1` for decode and up to 16 for prefill; weights are row-major bf16 `[out][in]`; KV caches are token-major f32 `[pos][kvDim]`. Logits are copied back to host for sampling; the final logit softcap is applied on the host.

## Adding a New Model Family

1. **Config**: add the new `architectures` / `model_type` values to the family mapping in `parseModelConfig` (`config.go`) and set the family defaults (norm eps, activation, RoPE, sliding window...).
2. **Model file**: create `model_<family>.go`. If it is a simple variant, consider extending `denseModel` / `gemmaModel`; otherwise build your own struct implementing `causalModel`:
   - `newRunState(cacheLen int) (generationState, error)`
   - `forwardToken(tokenID, pos int, st generationState) error`
   - `forwardTokens(tokens []int, startPos int, st generationState) error`
   - `logits(st generationState, out []float32) error`
   - `vocabSize() int`, `maxPosition() int`, `close() error`
3. **Registration**: call `registerArchitecture("family", buildFn)` in `init()` in the same file.
4. **Weight loading**: use `pickTensor` / `mustWeight` and `mustMatrix` / `mustVector` against the `weightStore`; return descriptive errors for missing weights or mismatched shapes.
5. **CUDA support**: implement `toCUDA`-style constructors (`newCUDA<Family>Model`) and handle the type in `uploadModelToCUDA` (`cuda_select.go`). Add any new kernels to `cuda_kernels.cu` and regenerate PTX.
6. **Tokenizer / template**: add new tokenizer components to `bpe.go` and template features to `jinja_*.go` if required, and compare against Python `tokenizers` / `transformers`. Lookahead/lookbehind patterns are handled by the pure-Go `regexp2` fallback in `parsePattern`; decoder normalizers that transform the concatenated text (e.g. `Strip`) must also be handled by `textStreamDecoder` so streaming matches `Decode`.
7. **Tests**:
   - Add the family to the synthetic model builder in `testutil_test.go` (load + `Generate` + `Chat` + close); `TestCUDASyntheticModels` will automatically compare CPU and CUDA logits when a GPU is present.
   - Prefer comparing real model logits with a PyTorch reference on CPU and CUDA; run the integration test with `GOFORMER_TEST_MODEL` (and `GOFORMER_TEST_DEVICE=cuda`).
   - Update the supported models table in `README.md`.

## Extension Points

- **New devices / backends (Metal, Vulkan, ROCm)**: implement `causalModel` and a `WithDevice` selector; generation, sampling and chat are device-independent.
- **Quantization**: weights are uploaded through `uploadCUDAMatrix` (CUDA) and consumed linearly by CPU kernels. Adding int8/int4 storage means adding dequantizing matvec/GEMM kernels and a load option; the public API stays unchanged.
- **MoE / MLA / SSM families**: `causalModel` is independent of layer type; a new family defines its own `forwardToken`/`forwardTokens`/`runState`. Prefill scratch layouts can follow the token-major (CPU) or dim-major (CUDA) convention.
- **Batched decoding / continuous batching**: `generationState` owns all mutable state, so a future batch scheduler can create states per sequence and share weight buffers.
- **Splitting into subpackages**: all internal code currently lives in one package, which keeps tests close to internals and lets platform assembly/kernels be called directly. If the package grows substantially, it can be split into `internal/tokenizer`, `internal/jinja`, `internal/model`, `internal/cpu` and `internal/cuda`; the registry and the `causalModel` interface are designed to survive that move.
- **CUDA kernel build pipeline**: keep generated PTX committed so normal builds and CI never need CUDA tools. Only `cuda_kernels.cu` changes require running `scripts/gen-cuda-ptx.sh`.
- **Context-extension schemes**: LongRoPE is the first scaling method that depends on sequence length and invalidates cached K/V rotations. Similar schemes (e.g. YaRN dynamic NTK variants) can reuse `ropeForSeqLen` and implement `ropeSwitchAt()` so `Generate` rebuilds the KV cache when needed.
