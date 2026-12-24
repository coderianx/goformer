# Contributing Guide

Thanks for your interest in contributing to Goformer! This project runs Hugging Face language models in pure Go on CPU and, optionally, on NVIDIA GPUs via CUDA. Contributions should be small, verifiable and consistent with the existing API.

## Development Environment

- Go 1.25 or newer
- Git
- Optional, for CUDA development: an NVIDIA GPU with compute capability 8.0+ and the NVIDIA driver. Building/testing the CPU backend and running the CUDA tests (which skip when no GPU is present) does not require a CUDA toolkit.
- Optional, only when changing CUDA kernels: `nvcc`, or `clang++` + `llc` + a CUDA include/libdevice tree (see `scripts/gen-cuda-ptx.sh`).

Basic commands:

```bash
go build ./...
go vet ./...
go test ./...
go test -race ./...
```

Tests on CPU work everywhere; CUDA tests in `cuda_test.go` run automatically when a CUDA device is available and are skipped otherwise.

Integration test against a real model (optional; requires network access or a local model directory):

```bash
GOFORMER_TEST_MODEL=/path/to/model-dir go test -run TestIntegrationRealModel -v
GOFORMER_TEST_MODEL=/path/to/model-dir GOFORMER_TEST_DEVICE=cuda go test -run TestIntegrationRealModel -v
```

## Code Layout

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the architecture and the responsibilities of each file. In short:

- The public API consists only of the exported types and functions in the root package; internal helpers start with a lowercase letter.
- Platform-specific code (mmap, AVX2) is isolated behind build tags, and a pure Go fallback always exists.
- The CUDA backend loads `libcuda.so.1` at runtime through `purego`; no CGO is used anywhere. PTX is embedded from `cuda_kernels.ptx`.
- New model families implement the `causalModel` interface and register themselves in `init()` via `registerArchitecture`. Dense variants with sliding window, partial rotary, LongRoPE, OLMo 2 post-norms, Granite multipliers, SmolLM3 NoPE layers, Nanbeige loops, MiniMax-M2 full-width QK norm/partial RoPE, Muse Glimmer centered norms/gates/NoPE-sliding layers and Qwen3-MoE/MiniMax-M2 per-layer sparse routing are served by `model_dense.go`/`model_moe.go` and `cuda_model_dense.go`/`cuda_moe.go`. GGUF config/canonical weight mapping and metadata tokenizers live in `gguf_model.go` and `gguf_tokenizer.go`; quantized block formats and CPU/CUDA kernels live in `quant.go`, `cuda_ops.go` and `cuda_kernels.cu`.
- Continuous batching lives in `engine.go` (public `Engine`, scheduler, page allocator, block tables) and uses the `pagedModel` interface implemented in `paged_kv.go` (CPU) and `cuda_paged.go` (CUDA). Public Engine callbacks (`WithOnToken`/`WithStream`) execute on the scheduler goroutine and must not re-enter the Engine; keep that contract when changing scheduling. Requests carry contexts and an optional timeout; the scheduler must drop canceled queued/active requests, free their KV pages and release their timers/wake hooks at every exit path, and preserve priority order on admission.

## Adding a New Model Family

1. Add the architecture/model_type mapping and family defaults to `parseModelConfig` in `config.go`.
2. Implement the `causalModel` interface in a `model_<family>.go` file and call `registerArchitecture("family", buildFn)`.
3. Validate weight names and shapes with the `weightStore` / `mustWeight` helpers.
4. Add CPU batched prefill (`forwardTokens`) following the token-major pattern in `model_dense.go` / `cpu_prefill.go`.
5. Add CUDA support: implement `newCUDA<Family>Model` (weights uploaded as bf16, f32 vectors), wire it into `cuda_select.go`, and add any required kernels to `cuda_kernels.cu`. If your family uses a new model struct rather than `denseModel`/`gemmaModel`, also implement `pagedModel` (`newPagedCache`, `forwardPaged`, `pagedPrefillChunk`) on CPU and CUDA, including LongRoPE flags if the family switches RoPE by sequence length; add Engine parity tests alongside `TestEngineMatchesGenerateCPU` / `TestCUDAEngineContinuousBatching`.
6. Add the family to the synthetic model builder in `testutil_test.go`; `TestCUDASyntheticModels` automatically compares CPU and CUDA logits when a GPU is available.
7. Compare real model outputs against Python `transformers` (PyTorch) references on CPU and CUDA: logits and greedy tokens must match.
8. If tokenizer or chat template support is needed, extend `bpe.go` / `gguf_tokenizer.go` / `jinja_*.go` and run differential tests against Python `tokenizers` / `transformers`. Check encode with/without special tokens, decode with/without `skip_special_tokens`, streaming decode parity (`textStreamDecoder` vs `Decode`) and chat template rendering. Models that change RoPE parameters at runtime (e.g. LongRoPE) must also handle KV-cache rebuilds in `generate.go` and in the Engine scheduler (rebuild only the crossing sequence with long modes, preserving mixed short/long batches).
9. For GGUF/quantization support: add metadata→config mapping and tensor canonicalization (including architecture-specific permutations/offsets such as Llama Q/K, Gemma norms, OLMo 2 post-norms, Granite scalar metadata), tokenizer metadata reconstruction/presets when applicable, quant block layouts/dequant tests against llama.cpp reference formulas, and CPU/CUDA parity tests on synthetic or real quantized GGUF files. Never claim a quant format without testing all kernel paths (decode, prefill, embeddings, tied lm_head) on CPU and CUDA.

## CUDA Kernel Changes

- Edit `cuda_kernels.cu` (keep kernel names and the `extern "C"` entry points in sync with `cudaKernelNames` and the launch helpers in `cuda_ops.go`).
- Regenerate the embedded PTX and commit both files:

```bash
# with nvcc in PATH:
./scripts/gen-cuda-ptx.sh
# or with clang++/llc + a CUDA tree:
CUDA_PATH=/path/to/cuda ./scripts/gen-cuda-ptx.sh
```

- Avoid libdevice math calls in kernels; the PTX is self-contained and uses inline PTX approximations (`ex2.approx`, `rsqrt.approx`) so clang can compile it without an LLVM link step.
- Keep compute capability 8.0+ (sm_80) as the PTX target; the driver JITs it for newer GPUs.
- Run the CUDA tests locally on a real GPU; GitHub-hosted CI runners have no GPU, so the CUDA tests skip there.

## Pull Request Rules

- Code must be formatted with `gofmt` (`gofmt -l .` must be empty).
- `go vet ./...` and `go test ./...` must pass; run `go test -race ./...` as well for concurrency-related changes.
- If you change `cuda_kernels.cu`, regenerate `cuda_kernels.ptx` with `scripts/gen-cuda-ptx.sh` and commit both; check that quantized kernels do not spill accumulators to `.local` memory in the generated PTX.
- New behaviour needs tests; error messages should tell the user what is wrong and, when possible, how to fix it.
- Avoid breaking changes to the public API; if one is unavoidable, call it out clearly in the PR description.
- Update the README and related documentation (supported models, options, devices, Engine usage and KV page sizing).
- License: contributions are accepted under the MIT License.

## Reporting Bugs

When filing a bug report, please include:

- Goformer version / commit and Go version
- Operating system and architecture (`GOOS`/`GOARCH`, CPU features, NVIDIA GPU model and driver version if CUDA is involved)
- Model ID and `config.json` architecture
- Device option used (`cpu`, `cuda`, `auto`) and error output
- Minimal code snippet that reproduces the issue and the full error message
- Expected and actual behaviour

For security-related issues (e.g. path traversal in downloads, memory safety), report them directly to the maintainer instead of opening a public issue.
