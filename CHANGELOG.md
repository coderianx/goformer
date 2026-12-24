# Changelog

All notable changes to Goformer are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.8.0] - 2026-12-24

### Added

- **Nanbeige 4.3 (`NanbeigeForCausalLM`, `nanbeige`) on CPU and CUDA**:
  - Dense Qwen/Llama-style decoder (SwiGLU, RMSNorm, GQA, RoPE, no QK norm) with looped layers: `num_loops` (or `len(loop_loss_weights)+1`) logical passes over shared physical weights, per-loop KV cache slots, output norm between loops unless `skip_loop_final_norm` is set, and `num_loops`/`skip_loop_final_norm` GGUF metadata.
  - GGUF `nanbeige` uses NORM RoPE layout (Q/K rows un-permuted), standard dense tensor names, and SentencePiece-style `llama` metadata tokenizer reconstruction (Metaspace + Strip). Real tokenizer/chat template smoke-tested against `Nanbeige/Nanbeige4.3-3B`.
- **MiniMax-M2 (`MiniMaxM2ForCausalLM`, `minimax_m2`) on CPU and CUDA**:
  - All-MoE decoder with sigmoid routing (`scores = sigmoid(router_logits)`), top-k selection on `scores + e_score_correction_bias`, and normalization of selected sigmoid weights; full-width Q/K RMSNorm (`q_norm`/`k_norm` over the entire projection); partial RoPE via `rotary_dim/head_dim`; supports `mlp.e_score_correction_bias` (and official `block_sparse_moe.*` safetensors aliases for router/experts/bias).
  - GGUF `minimax-m2`: reads `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_gating_func` (softmax/sigmoid), `rope.dimension_count`; maps `ffn_gate_inp.weight` to the router, splits packed 3D `ffn_*_exps` expert tensors into zero-copy per-expert views, maps `exp_probs_b.bias` to the routing correction bias, and adds the `minimax-m2` tokenizer pre-tokenizer preset (NFC + o200k-style Split Removed/invert + ByteLevel). Real tokenizer/chat template smoke-tested against `MiniMaxAI/MiniMax-M2`.
- **Muse Glimmer (`MuseGlimmerForConditionalGeneration`, `muse_glimmer`) text decoder on CPU and CUDA**:
  - Loads only the language-model part (`model.language_model.*` + root `lm_head`), ignoring vision weights. Implements centered layer norms (`1 + weight`) with separate `post_norm_eps`, weightless embedding RMSNorm, weightless per-head QK RMSNorm with `qk_scale_factor` folded into Q weights (synthesized for safetensors, loaded from GGUF `attn_q_norm`/`attn_k_norm`), sigmoid attention output gate (`self_attn.gate_proj`), sliding-window/RoPE vs full-attention/NoPE layers (`layer_types`/`layer_rope_theta`), and logits multiplied by `output_multiplier` before the final tanh softcap.
  - GGUF `muse-glimmer`: reads `sliding_window_pattern` (bool array), `final_logit_softcapping`, `logit_scale`; maps `ffn_norm` → pre-FFN norm, `post_attention_norm`/`post_ffw_norm` → post norms, `attn_gate` → attention gate; uses conversion-folded centered norms and NORM-layout Q/K un-permutation; adds the `inkling2` tokenizer pre-tokenizer preset. Real tokenizer/chat template smoke-tested against `meta-models/Muse-Glimmer-1.5-30B`.
- **Jinja and tokenizer additions**:
  - `{% macro name(params) %}...{% endmacro %}` definitions/calls (with loops, namespaces and nested macro calls), parenthesized and unparenthesized test arguments, `sameas`/`same` tests, and `sort`/`unique` filters (with `case_sensitive`/`reverse` support).
  - CUDA `k_sigmoid` kernel and launch wrapper; PTX regenerated.
- **Tests**:
  - Synthetic safetensors and synthetic GGUF (quantized, mixed Q4_K/Q8_0, packed experts, folded norms, NORM-layout permutation) coverage for Nanbeige, MiniMax-M2 and Muse Glimmer on CPU/CUDA, including greedy generation, chat, Engine parity and CPU/CUDA logit parity.
  - Config parsing tests for all three families, sigmoid+bias routing unit test, new GGUF pre-tokenizer preset/fallback tests, and Jinja macro/sameas/sort/unique tests.

### Changed

- Generalized the dense model/CUDA paths for loops, centered norms, per-layer sliding/NoPE selection, full-width Q/K norm, attention output gates, embedding norms, logits multipliers and configurable MoE routing; CPU/CUDA run states and paged caches reuse the same scratch for all new features. Added MiniMax safetensors tensor aliases and GGUF metadata/tensor mapping for the new architectures.
- Version bumped to `0.8.0`; README, architecture guide and contributing guide updated with the three families, GGUF mapping, tokenizer presets, Jinja macros and limitations.

### Verified

- `go test ./...`, `go test -race ./...`, `CGO_ENABLED=0 go test ./...` and `go vet ./...` pass on CPU and CUDA (RTX 4060 Laptop, sm_89).
- Synthetic Nanbeige (2 loops), MiniMax-M2 (sigmoid+bias routing, full-width QK norm, partial RoPE) and Muse Glimmer (centered norms, gate, sliding/NoPE, logit multiplier) safetensors/GGUF CPU/CUDA logits match on the test prompts; greedy generation and Engine outputs match. No full real-model logits were benchmarked for these large checkpoints; real tokenizer files and chat templates were loaded and rendered successfully.

## [0.7.0] - 2026-12-24

### Added

- **Qwen3-MoE (`Qwen3MoeForCausalLM`, `qwen3_moe`) on CPU and CUDA**:
  - Config parsing for `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `decoder_sparse_step`, `mlp_only_layers` and `norm_topk_prob`, with validation and per-layer MoE/dense selection (`layerUsesMoE`). Qwen3 attention (GQA, per-head Q/K RMSNorm, RoPE) is shared with the dense Qwen3 path.
  - Sparse routing (`moeSoftmaxTopK`): float32 softmax over router logits, top-k selection with deterministic lower-index tie breaking, optional top-k weight normalization, and per-expert SwiGLU MLPs (`mlp.experts.E.{gate,up,down}_proj.weight`, `mlp.gate.weight`). Layers listed in `mlp_only_layers` or skipped by `decoder_sparse_step` keep the dense MLP.
  - CPU: grouped-expert execution for decode, batched prefill and paged Engine batches; tokens routed to the same expert share weight rows via `matmulCPU`; scratch buffers are reused per run state/prefill/paged cache; quantized GGUF expert weights stay memory-mapped and use direct blockwise dot products.
  - CUDA: expert weights uploaded as bf16 or compressed quantized blocks; batched router projection followed by host top-k routing, `k_gather_cols` gather of routed token columns, existing bf16/quantized linear kernels for gate/up/down projections, and new `k_zero` + `k_moe_scatter_add` kernels for weighted accumulation into the token output. MoE scratch is allocated per run state and paged cache; the paged continuous-batching Engine works with MoE layers. `cuda_kernels.ptx` regenerated and `cudaKernelNames` updated.
  - GGUF `qwen3moe`: metadata `expert_count`, `expert_used_count`, `expert_feed_forward_length` (scalar or array) and optional `expert_weights_norm` (default true, matching llama.cpp); `ffn_gate_inp.weight` maps to the router; packed 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` tensors are split into zero-copy per-expert 2D views (quantized blocks preserved); GGUF tokenizer architecture fallback added for `qwen3moe`.
- **Tests**:
  - Synthetic Qwen3-MoE safetensors model (4 experts, top-2, normalized weights, untied `lm_head`) added to the shared model/engine/CUDA test matrices (generation, chat, Engine parity, CPU/CUDA logits).
  - Synthetic Qwen3-MoE GGUF with packed 3D experts in mixed Q4_K/Q8_0 quant formats: CPU/CUDA load, logits, greedy generation and Engine parity.
  - Config/layer-selection/top-k unit tests and Qwen3-MoE GGUF pre-tokenizer fallback test.

### Changed

- `denseModel`/`cudaDenseModel` gained MoE layer fields and scratch (`scratchInter` covers both dense and expert intermediate sizes); CPU run states/prefill/paged caches and CUDA run states/paged caches allocate MoE scratch when needed. `weightStoreFromGGUF` splits packed 3D expert tensors before canonical mapping.
- Version bumped to `0.7.0`; README, architecture guide and contributing guide updated with Qwen3-MoE support, GGUF packed-expert mapping, CUDA MoE kernels and limitations.

### Verified

- `go test ./...`, `go test -race ./...`, `CGO_ENABLED=0 go test ./...` and `go vet ./...` pass on CPU and CUDA (RTX 4060 Laptop, sm_89).
- Synthetic Qwen3-MoE safetensors (BF16) CPU/CUDA logits match exactly on the test prompt; GGUF mixed Q4_K/Q8_0 packed-expert checkpoint CPU/CUDA logits match within tolerance and greedy generation/Engine outputs match. No real 30B Qwen3-MoE checkpoint was benchmarked in this environment.

## [0.6.0] - 2026-12-21

### Added

- **Context support for generation and serving**:
  - `WithContext(ctx)` `GenerateOption` and `WithPriority(p)` (Engine scheduling priority, higher first with FIFO ties); nil contexts are treated as `context.Background()`.
  - Convenience APIs: `CausalLM.GenerateContext`, `CausalLM.ChatContext`, `Engine.GenerateContext`, `Engine.GenerateBatchContext` and `Engine.ChatContext`. `WithContext` also works with `Chat` and `GenerateBatch` options.
  - `CausalLM.Generate`/`Chat` check the context at token boundaries (before and after prefill, before sampling and after token callbacks when canceled, generation returns `context.Canceled`/`context.DeadlineExceeded`).
- **Engine queue management**:
  - `WithMaxQueueSize(n)` bounds the pending (not active) request queue; overflowing requests fail immediately with the exported `ErrEngineQueueFull`. `0` (default) keeps the queue unbounded. `WithRequestTimeout(d)` applies a default deadline to every Engine request (shorter caller deadlines win; `0` disables).
  - Exported `ErrEngineClosed` sentinel replaces the internal closed error (same message). Exposed `EngineStats.MaxQueueSize`.
  - Requests are ordered by priority when merged into the pending queue; admission skips a request that does not fit in remaining KV pages so smaller queued requests can still run instead of head-of-line blocking.
  - Context cancellation removes queued requests and stops active sequences at the next scheduler/token boundary, returning the context error, freeing KV pages, releasing timeout timers/wake hooks and decrementing active/pending counts. Callers waiting on a request return promptly on context cancellation even if the scheduler is busy. `GenerateBatch` returns the context error promptly instead of waiting for canceled siblings.
- **Tests**: context cancellation/timeout for `Generate`, `Chat`, `Engine.Generate`, `Engine.Chat`, `Engine.GenerateBatch`; active and pending cancellation cleanup; bounded queue rejection with `ErrEngineQueueFull`; priority ordering; Engine request timeout; timer/hook release verified under `go test -race ./...`.

### Changed

- `generateParams` carries a context and priority; `engine.go` request state tracks caller/request contexts, cancel function and wake hook; `Engine` scheduler and `runStep` sweep canceled requests before admission and around sampling/callbacks; `GenerateBatch` builds options once and releases unadmitted request timers on early errors.
- Version bumped to `0.6.0`; README, architecture guide and CONTRIBUTING updated with context/timeout, priority, queue limit and sentinel error documentation.

### Verified

- `go test ./...`, `go test -race ./...` and `go vet ./...` pass on CPU; existing synthetic Engine parity, LongRoPE and KV-exhaustion tests continue to pass.

## [0.5.0] - 2026-12-19

### Added

- **New model families on CPU and CUDA**:
  - **OLMo 2** (`Olmo2ForCausalLM`, `olmo2`): no input/pre-FF RMSNorm, full-width Q/K RMSNorm (`qDim`/`kvDim` weights), post-attention and post-FFN RMSNorm before residual adds, RoPE, GQA, tied/untied embeddings. GGUF `olmo2` config and `attn_q_norm`/`attn_k_norm`/`post_attention_norm`/`post_ffw_norm` mapping; tokenizer pre-tokenizer preset `dbrx`/`olmo2`.
  - **Granite 3.x** (`GraniteForCausalLM`, `granite`): `embedding_multiplier`, `attention_multiplier` (direct attention scale), `residual_multiplier` (both sublayers) and `logits_scaling`; JSON config and GGUF `granite.embedding_scale`/`granite.attention.scale`/`granite.residual_scale`/`granite.logit_scale` metadata. GGUF tokenizer preset `refact` uses the legacy ByteLevel GPT-2 pre-tokenizer.
  - **SmolLM3** (`SmolLM3ForCausalLM`, `smollm3`): per-layer RoPE/NoPE selection from `no_rope_layers` (and the default NoPE every 4th layer for JSON/GGUF configs), GGUF metadata/tensor mapping and tokenizer preset `smaug-bpe` without default BOS.
  - Synthetic safetensors and GGUF CPU/CUDA parity tests for all three families; synthetic logits match PyTorch `transformers` float32 to ~5e-7. GGUF config/canonicalization tests cover OLMo 2 post-norms, Granite scalar metadata and SmolLM3 NoPE layers.
- **Continuous-batching Engine with paged KV cache**:
  - New `Engine` API: `model.NewEngine(opts...)` / package `goformer.NewEngine(model, opts...)`, `Generate`, `GenerateBatch`, `Chat`, `Stats`, `Close`, and options `WithMaxBatchSize`, `WithKVPageSize`, `WithMaxKVBlocks`.
  - Single scheduler goroutine with mutex-protected request queue and wake channel; admits sequences while batch slots and prompt KV pages fit, prefills prompt/rebuild chunks, and batches decode tokens from active sequences into one forward call.
  - On-demand physical page allocator shared across sequences; per-sequence `[]int32` block tables; pages reserved for prompts, allocated as sequences grow, and returned immediately on completion/error. Clear `goformer: KV cache exhausted` errors for oversized prompts and exhausted decode growth; `Stats()` reports page usage and active/pending requests.
  - Paged KV forward paths on both backends for dense (including OLMo 2/Granite/SmolLM3/Gemma 2/3) and CUDA models, with mixed per-token positions/page tables/logit destinations. LongRoPE models track short/long mode per sequence, rebuild only the crossing sequence's paged KV cache when `pos >= original_max_position_embeddings`, and support mixed short/long sequences in the same Engine batch via per-item RoPE cos/sin tables.
  - CUDA: new kernels `k_append_kv_paged`, `k_attention_paged_dm` (paged GQA causal attention with sliding window/softcap/online softmax), `k_gather_cols` (logits only for sampling items) and `k_add_scaled_inplace`; device-resident paged KV cache with dedicated stream, staging-buffer synchronization and per-item cos/sin tables; quantized GGUF embedding/linear paths work with paged batches (up to 16 tokens per CUDA forward step).
  - CPU: token-major paged KV cache and paged causal attention/append backed by the shared dense/Gemma forward logic; `pagedModel` interface in `paged_kv.go`; CUDA counterpart in `cuda_paged.go`.
  - Tests: `Engine` parity with `Generate` across all dense/Gemma families on CPU and CUDA; multi-prompt `GenerateBatch`; concurrent `Generate` callers; streaming/early-stop `Chat`; KV page reuse and exhaustion (CPU and CUDA); multi-chunk paged prefill; LongRoPE boundary rebuild and mixed short/long batching on CPU/CUDA; quantized GGUF Engine parity.
- **Jinja and tokenizer additions**:
  - Jinja `~` string concatenation operator in expressions, transparent `{% generation %}`/`{% endgeneration %}` markers, and undefined membership tests (`x in undefined` evaluates false) needed by Granite and SmolLM3 chat templates.
  - GGUF GPT-2 tokenizer presets for `dbrx`/`olmo2`, `refact` (legacy GPT-2 ByteLevel regex), and `smaug-bpe`/`smollm3` (Llama-3 regex, no default BOS), plus architecture inference when `tokenizer.ggml.pre` is absent.

### Changed

- `cuda_kernels.cu`/`cuda_kernels.ptx` regenerated with paged KV and scaled-add kernels; `cudaKernelNames` updated.
- Dense CPU/CUDA loaders and forwards extended for OLMo 2, Granite and SmolLM3; `modelConfig` gained multipliers, `UseRopeLayers`, and GGUF helpers. GGUF Q/K row un-permutation now covers Granite and SmolLM3 (llama.cpp NORM-RoPE layout) in addition to llama/Mistral, while OLMo 2 stays on the unpermuted NEOX layout.
- `LoadModel` error/doc strings and `ModelType` docs list the new families; `Chat` shares its template/streaming implementation with `Engine`.
- Version bumped to `0.5.0`; README, architecture guide and contributing guide updated with Engine usage, paged KV cache design, new families, GGUF metadata presets and tests.

### Verified

- Synthetic OLMo 2, Granite 3.1 and SmolLM3 checkpoints (safetensors, float32) match PyTorch `transformers` 5.24 last-token logits to maximum absolute difference ~5e-7 (OLMo 2), ~1e-7 (Granite) and ~5e-7 (SmolLM3); CPU/CUDA parity ~0.
- Tokenizers for OLMo 2, Granite 3.1 and SmolLM3 `tokenizer.json` files match Python `tokenizers` 0.23.3 on mixed English/Unicode/digit/whitespace/special-token strings with zero encode differences; rendered chat templates match `transformers` byte-for-byte (including Granite date/system header and SmolLM3 thinking-mode header).
- GGUF metadata config/tensor/canonicalization and tokenizer pre-tokenizer (`dbrx`, `refact`, `smaug-bpe`) tests pass with synthetic quantized OLMo 2/Granite/SmolLM3 GGUF models on CPU and CUDA.
- Tokenizers reconstructed from the real GGUF metadata of `OLMo-2-0425-1B-Instruct` Q4_K_M (`dbrx`), `granite-3.1-2b-instruct` Q4_K_M (`refact`) and `SmolLM3-3B` Q4_K_M (`smaug-bpe`) match their original `tokenizer.json` tokenizers with zero encode/decode mismatches on mixed English/Unicode/whitespace/special-token strings; their embedded chat templates render successfully (Granite and SmolLM3 carry their own GGUF templates, which intentionally differ from newer Hub tokenizer templates).
- `allenai/OLMo-2-0425-1B-Instruct-GGUF` Q4_K_M (Q4_K/Q6_K): CPU last-token logits vs PyTorch manual GGUF dequant reference max diff ~2.2e-5, CUDA vs PyTorch ~1.0e-5, CPU vs CUDA ~2.3e-5; 8 greedy tokens exact vs PyTorch ("The capital of France is" -> " Paris, and the largest city in France"); `Engine` CPU/CUDA output matches `Generate`, GPU `GenerateBatch` matches, and Engine streaming `Chat` answers "The capital of France is Paris.".
- `bartowski/granite-3.1-2b-instruct-GGUF` Q4_K_M (Q4_K/Q6_K): CPU last-token logits vs PyTorch ~3.9e-5, CUDA vs PyTorch ~1.3e-5, CPU vs CUDA ~3.7e-5; 8 greedy tokens exact vs PyTorch (" Paris.\n\nThe Eiff"); `Engine` CPU/CUDA `Generate` and GPU `GenerateBatch` match generation, and streaming Engine `Chat` works.
- `unsloth/SmolLM3-3B-GGUF` Q4_K_M (Q4_K/Q6_K): CPU last-token logits vs PyTorch ~4.7e-5, CUDA vs PyTorch ~3.1e-5, CPU vs CUDA ~3.4e-5; 8 greedy tokens exact vs PyTorch (" Paris. The city of Paris is located"); `Engine` CPU/CUDA `Generate` and GPU `GenerateBatch` match generation, and streaming Engine `Chat` works (default thinking mode emits `<think>`).
- All three real Q4_K_M GGUF files were SHA-256 verified against their Hub LFS digests before model verification.

## [0.4.0] - 2026-12-19

### Added

- **GGUF v2/v3 loading** via `WithGGUFFile(name)` for Hub repositories and local directories, or by passing a local `.gguf` file path directly to `LoadModel` / `LoadTokenizer`:
  - Memory-mapped GGUF parser for typed metadata (all GGUF scalar/string/array types), tensor infos, alignment padding and tensor views with strict bounds/type validation.
  - Model configuration derived from GGUF metadata for all seven supported families (`qwen2`, `llama`, `qwen3`, `gemma2`, `gemma3`, `mistral`, `phi3`), including GQA heads, explicit/derived head dims, RoPE base/scale metadata (`linear`, `yarn`, `llama3`), LongRoPE short/long factor tensors (Phi-3.5 / Phi-4-mini), Llama 3.x `rope_freqs.weight` frequency factors, sliding-window settings, Gemma softcaps/norm offsets, tied/untied `output.weight` detection, and token IDs / EOS turn tokens.
  - Canonical tensor mapping from GGUF names to the dense/Gemma loaders: Llama/Mistral Q/K row un-permutation (`rowOrder`), Phi-3 fused `attn_qkv` / `ffn_up` (`gate_up_proj`) mapping with separate-projection fallback, Gemma 2/3 four-norm mapping and pre-added `+1` norm handling, and ignoring auxiliary tensors (vision towers, rope factors, etc.).
- **Quantized weights and kernels**:
  - Supported GGML formats: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` (32-element blocks) and `Q4_K`, `Q5_K`, `Q6_K` (256-element super-blocks), plus F32/F16/BF16. Covers common Q4_K_M, Q5_K_M, Q6_K and Q8_0 GGUF files, including mixed-format files where 256-column alignment falls back to legacy formats.
  - CPU: blockwise dequantization, direct quantized dot products for decode (`dotQuantRow`, no full-row materialization), dequantize-once-per-row prefill reuse, quantized embedding lookups and lm_head/tied output support; weights remain compressed and memory-mapped.
  - CUDA: quantized weight upload in compressed block format (no expanded copies), fused `k_linear_q4_0/q4_1/q5_0/q5_1/q8_0/q4_k/q5_k/q6_k` kernels for decode and batched prefill (up to 16 tokens), quantized embedding kernel `k_embed_quant`, and compressed-VRAM size estimates. Register-unrolled accumulators avoid local-memory spills.
  - `tensor` gained quantized dtypes, row slicing for fused Phi-3 quantized projections, optional `rowOrder` row permutation and quantized scratch pools.
- **Tokenizer reconstruction from GGUF metadata**:
  - GPT-2-style GGUF tokenizers (`tokenizer.ggml.model=gpt2`): vocab/merges/token types, added-token classification (control/user-defined/unused), NFC normalizer for Qwen, pre-tokenizer presets for Qwen2/Qwen3, Llama 3 (`llama-bpe`), Phi-4/Phi-4-mini (`gpt-4o`/`phi4` regex variants), BOS/EOS post-processors, GGUF chat templates.
  - SentencePiece-style GGUF tokenizers (`tokenizer.ggml.model=llama`): score-based BPE merging (`bpeModel.scoreMode`), Phi-3/3.5 normalizer and Strip decoding, Mistral Metaspace pre-tokenizer, byte-fallback tokens, Phi-3 rstrip added-token behavior, BOS post-processor, chat templates. Covers Mistral/Ministral/Phi-3/Phi-3.5 GGUF metadata tokenizers; Gemma GGUF metadata requires a sibling `tokenizer.json` (clear error otherwise).
  - `LoadTokenizer` prefers a real `tokenizer.json` next to the GGUF file/repo when available, falling back to GGUF metadata; local directories with a single `.gguf` are auto-detected.
- **Tests**:
  - Golden dequantization tests for all eight quantized formats from llama.cpp reference formulas (byte-level fixtures with selected values and SHA-256 over the full dequantized row), direct-dot vs dequantize+dot checks, matrix-vector and row-slicing checks.
  - GGUF test writer and tests for parser success/error paths (bad magic/version/type/offsets/truncation), metadata→config mapping for Qwen2/Mistral/Llama/Phi-3/Gemma 2, canonical names and Llama Q/K permutation.
  - Synthetic end-to-end GGUF models on CPU and CUDA: 256-dim Qwen2 model with every quant format in one model (mixed Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K plus F32 norms), fused Phi-3 with LongRoPE, and Gemma 2 with pre-added norms and sliding window; CPU/CUDA logits and greedy generation parity.
  - GGUF metadata tokenizer tests for GPT-2-style and SentencePiece score-BPE flows.

### Changed

- `LoadModel` / `LoadTokenizer` source resolution now supports local `.gguf` file paths, single-GGUF directories, and `WithGGUFFile` on Hub repositories; `weightStore` can be backed by a GGUF mmap and closes it on `Close`.
- Dense and Gemma CPU/CUDA paths consume `tensor.dtype` quantized views transparently; model config gained `NormStoredWithOne` for GGUF Gemma norms; `gemmaModel` / `cudaGemmaModel` honor it.
- Version bumped to `0.4.0`; README, architecture guide and contributing guide updated with GGUF/quantization usage, format support, verified numbers and limitations.

### Verified

- Real quantized GGUF checkpoints (PyTorch `transformers` 5.24 / `gguf` 0.19 reference where noted):
  - `Qwen/Qwen2.5-0.5B-Instruct-GGUF` Q4_K_M: max logit diff ~6.6e-5 CPU / ~3.7e-5 CUDA, 8 greedy tokens exact vs PyTorch.
  - `Qwen2.5` Q5_K_M and Q8_0: CPU vs CUDA logits ~4e-5, greedy tokens identical.
  - `Qwen3-0.6B` Q8_0: CPU vs CUDA ~4.7e-5, tokens identical.
  - `Llama-3.2-1B-Instruct` Q4_K_M: CPU vs PyTorch ~4.2e-5, tokens exact ("The capital of France is Paris.").
  - `gemma-2-2b-it` Q4_K_M: CPU vs PyTorch ~4.3e-5, tokens exact.
  - `Phi-3.5-mini-instruct` Q4_K_M: CPU vs PyTorch ~1.3e-4, tokens exact.
  - `gemma-3-1b-it` Q4_K_M, `Phi-4-mini-instruct` Q4_K_M, `Mistral-7B-Instruct-v0.3` Q4_K_M: CPU vs CUDA ~7.4e-5 / ~6.5e-5 / ~3.1e-5 and identical greedy tokens; coherent answers to "What is the capital of France?".
- GGUF metadata tokenizers match the original `tokenizer.json` tokenizers on mixed text/templates for Qwen2.5, Qwen3, Llama 3.2, Phi-4-mini, Mistral 7B v0.3 and Phi-3.5-mini (zero encode/decode mismatches) and chat template rendering/tokenization for Phi-3.5/Phi-4-mini; Mistral GGUF metadata ships its own older template as expected.
- Short-prompt CUDA generation after warmup (RTX 4060 Laptop 8 GB): Qwen2.5-0.5B Q4_K_M ~116 tok/s and Q8_0 ~104 tok/s; Llama-3.2-1B Q4_K_M ~49 tok/s; Gemma-3-1B Q4_K_M ~41 tok/s; Phi-4-mini Q4_K_M ~20 tok/s; Phi-3.5-mini Q4_K_M ~19 tok/s; Gemma-2-2B Q4_K_M ~19 tok/s; Mistral-7B Q4_K_M ~10.5 tok/s. CPU Qwen2.5-0.5B Q4_K_M ~16 tok/s, Q8_0 ~20 tok/s; Mistral-7B Q4_K_M ~0.8 tok/s.
- `go test ./...`, `go test -race ./...`, `go vet ./...`, `CGO_ENABLED=0 go test ./...` and cross-builds for linux/arm64, darwin/arm64, windows/amd64 and linux/386 pass.

## [0.3.0] - 2026-12-18

### Added

- **Mistral / Ministral support** (`MistralForCausalLM`) on CPU and CUDA:
  - Dense Mistral decoder with GQA, RoPE, optional attention bias, explicit or derived `head_dim` and optional sliding-window attention on every layer.
  - Works with Mistral 7B v0.1/v0.2/v0.3, Ministral 3B/8B and fine-tunes that share the `MistralForCausalLM` architecture.
- **Phi-3 / Phi-3.5 / Phi-4-mini / Phi-4 support** (`Phi3ForCausalLM`) on CPU and CUDA:
  - Fused `qkv_proj` and `gate_up_proj` weights validated and exposed as zero-copy row slices, so the shared dense forward pass serves Phi checkpoints directly.
  - MHA/GQA (`num_key_value_heads`), sliding-window attention, tied or untied `lm_head`, and `rms_norm_eps` default `1e-5`.
  - Partial rotary embeddings (`partial_rotary_factor`, e.g. 0.75 for Phi-4-mini).
  - LongRoPE (`rope_scaling.type == "longrope"`): `short_factor`/`long_factor` inverse-frequency tables, `original_max_position_embeddings` (top-level or inside `rope_scaling`), attention scaling (`attention_factor` override supported), and automatic KV-cache rebuild when generation crosses from short to long context.
- **Tokenizer support for the new model families**:
  - `Metaspace` pre-tokenizer (`prepend_scheme: first/always`, `split: false`) for Mistral-style SentencePiece tokenizers, including correct first-chunk handling across added tokens.
  - `Split` pre-tokenizer with `invert: true` and `behavior: "Removed"` (cl100k/o200k-style patterns used by Phi-4, Phi-4-mini and Ministral).
  - Pure-Go `regexp2` fallback in `parsePattern` for patterns with lookaround that Go's RE2 `regexp` cannot compile; also used by `Replace` normalizers and decoders.
  - `Strip` decoder implemented as a finalizer over concatenated decoded bytes (`start`/`stop`, e.g. `Strip(" ", start=1)` for Mistral and Phi-3 tokenizers), with matching incremental streaming support in `textStreamDecoder`.
  - Non-special added tokens pass through the decoder while special tokens are emitted verbatim when not skipped.
- **Jinja chat template additions**:
  - `selectattr` and `rejectattr` filters (with optional test name and arguments).
  - Tests `equalto`/`eq`, `ne`/`!=`, `in`, `greaterthan`/`gt`, `lessthan`/`lt` usable with `is` and `selectattr`/`rejectattr`.
  - Loop filters: `{% for x in seq if cond %}` and tuple unpacking in filtered loops; `loop.*` reflects the filtered sequence and `else` runs when no items match.
  - Attribute restriction: unknown attributes on strings and lists evaluate to `undefined` instead of failing/being callable, while known string methods and list `count`/`index` remain available.
- **Tests**:
  - Config parsing for Mistral/Ministral, Phi-3-mini, Phi-4-mini and Phi-4; LongRoPE frequency and attention-scale checks against Python `transformers`/Phi-4-mini reference values.
  - Synthetic model fixtures for Mistral and Phi-3 (including fused weights, partial rotary, sliding window and LongRoPE) in CPU/CUDA parity tests, plus a LongRoPE boundary-generation test that verifies cross-boundary cache rebuilds against full-forward greedy decoding.
  - Tokenizer fixtures for Metaspace/byte-fallback/Strip decoding, Split invert+Removed, regexp2 lookahead fallback, Strip finalizer semantics, and streaming decode parity.
  - Chat template tests for `selectattr`/`rejectattr`, loop filters and attribute restrictions.
  - Differential verification against Python `tokenizers` (9 tokenizers, 175 strings, encode/decode and streaming) and `transformers` chat templates (Mistral 7B v0.3, Ministral 8B, Phi-3-mini, Phi-3.5-mini, Phi-4, Phi-4-mini).
- Dependency: `github.com/dlclark/regexp2 v1.11.5` (pure Go, no CGO) for backtracking/lookaround tokenizer regexes.

### Changed

- Dense model forwards now select RoPE inverse frequencies and attention scaling per sequence length (`ropeForSeqLen`) and apply sliding-window attention to all layers for Mistral and Phi-3 families; `forwardTokens` prefill and `forwardToken` decode take the selected tables.
- `modelConfig.UseSlidingWindow` is parsed as a tri-state (`*bool`) so Mistral/Phi-3 can default to enabled while honoring explicit `use_sliding_window: false`.
- `Generate` allocates a fresh state and re-prefills all tokens with long-context frequencies when a LongRoPE model crosses `original_max_position_embeddings`.
- Version bumped to `0.3.0`; documentation (README, architecture and contributing guides) updated with the new families, tokenizer/template features and measurements.

### Verified

- `microsoft/Phi-4-mini-instruct` (3.8B, LongRoPE short factors, partial rotary, fused weights, tied embeddings) on CPU and CUDA:
  - Last-token logits match PyTorch float32 (`transformers` 4.52.4) with maximum absolute difference ~5.3e-5 on CPU and ~3.7e-5 on CUDA.
  - 12 greedy generated tokens match PyTorch exactly on both backends; streaming `Chat` matches `Generate`.
  - Measured ~13 tok/s CUDA decode and ~3.2 tok/s CPU decode on the development machine (RTX 4060 Laptop 8 GB).
- Synthetic Mistral and Phi-3 models (fused weights, partial rotary, sliding window 4, LongRoPE switch at 16): CPU and CUDA logits match PyTorch float32 to ~2e-7 for both short-context and long-context (LongRoPE long-factor) prompts; CPU/CUDA logits agree within ~1e-6.
- Tiny random `MistralForCausalLM` checkpoint: 6 greedy tokens match PyTorch on CPU and CUDA.
- Tokenizer differential tests: zero encode/decode mismatches on 175 strings for Mistral 7B v0.3, Ministral 8B, Phi-3-mini, Phi-3.5-mini, Phi-4, Phi-4-mini, Qwen2.5, Llama 3.2 and Gemma 3; streaming decode matches `Decode` for all of them.
- Chat template rendering and token IDs match `transformers` for Mistral 7B v0.3, Ministral 8B, Phi-3-mini, Phi-3.5-mini, Phi-4 and Phi-4-mini.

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
