# Changelog

All notable changes to Goformer are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-18

### Added

- **Optional CUDA backend** without CGO or a CUDA toolkit:
  - `WithDevice("cpu" | "cuda" | "cuda:N" | "auto")`, `model.Device()` and `AvailableDevices()`.
  - Pure Go CUDA driver loading via `purego` (`libcuda.so.1`).
  - Embedded PTX kernels (`cuda_kernels.cu` / `cuda_kernels.ptx`) for embeddings, bf16 GEMV, tiled shared-memory bf16 GEMM, RMSNorm, per-head QK-norm, RoPE, GQA causal attention with sliding window/softcap/online softmax, SiLU/GELU and elementwise ops.
  - CUDA implementations for all supported families: Qwen2/Qwen2.5, Llama 3.x/3.2, Qwen3, Gemma 2 and Gemma 3 (including the text part of 4B+ `Gemma3ForConditionalGeneration` checkpoints).
  - Weight byte estimate and free-VRAM check before upload; clear out-of-memory errors; per-generation streams and device memory pools freed on `Close`/state close.
  - `scripts/gen-cuda-ptx.sh` to regenerate embedded PTX with `nvcc` or `clang++` + `llc`.
- **Batched prefill** on both backends:
  - CPU: token-major chunked prefill (up to 8 tokens per chunk) reuses each weight row across tokens.
  - CUDA: dim-major chunked prefill (up to 16 tokens per chunk) using tiled GEMM and chunked causal attention.
- **Device-aware API**: `CausalLM.Device()`, `AvailableDevices()`, `DeviceInfo`, `WithDevice`.
- **Lifecycle management**: `causalModel` and `generationState` interfaces with explicit `close() error`; generation errors from backends are propagated.
- Examples: `-device` flag in `examples/chat`; device hint in `examples/quickstart`; GPU-focused `examples/gpu` with device listing, streaming and token/s statistics.
- Tests: CUDA device enumeration, synthetic-model CPU/CUDA parity for all five families, GPU concurrency, device parsing/selection, CPU prefill vs sequential decode parity, KV cache growth; real-model integration test supports `GOFORMER_TEST_DEVICE=cuda`.
- Documentation: English README, architecture guide and contributing guide updated with devices, CUDA requirements, performance measurements and kernel workflow.

### Changed

- `Generate` now drives prompt processing through batched `forwardTokens` and cleans up per-call state with `defer close()`.
- Minimum Go version is now 1.25 (required by `github.com/ebitengine/purego v0.11.1`).
- Tokenizer, Jinja template engine and model code split into focused files during the 0.1.x cleanup (already part of the initial release commit).

### Verified

- CPU and CUDA logits match PyTorch float32 references on Qwen2.5-0.5B, Qwen3-0.6B, Llama-3.2-1B and Gemma-3-1B (including a 569-token long-context prompt); Gemma-2-2B greedy tokens match.
- Gemma-3-4B text weights (~7.7 GB bf16) load and run on an 8 GB RTX 4060 Laptop for short contexts; longer contexts on 8 GB hit a clear CUDA out-of-memory error (12 GB+ recommended).

## [0.1.0] - 2026-12-18

### Added

- Initial public release: pure Go CPU inference for Qwen2/Qwen2.5, Llama 3.x/3.2, Qwen3, Gemma 2 and Gemma 3.
- Hugging Face Hub downloads with cache, HTTP Range resume and progress callbacks.
- `safetensors` mmap loading (F32/F16/BF16) with AVX2+FMA bf16 dot products on amd64 and a pure Go fallback.
- Fast BPE tokenizer (`tokenizer.json`) and a dependency-free Jinja subset for chat templates.
- Generation options: greedy/sampling, temperature, top-p, top-k, repetition penalty, seed, token callbacks, streaming `Chat`.
- English documentation (README, architecture, contributing), examples, MIT license and comprehensive offline tests.
