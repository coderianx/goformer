# Goformer Architecture

This document describes the internal structure of Goformer, the file layout, and where new features (model families, devices, kernels, tokenizer components) should be added.

## Design Principles

1. **Pure Go, no CGO**: CPU inference is pure Go; platform-specific code (mmap, AVX2) is isolated behind build tags with safe fallbacks. The optional CUDA backend loads the NVIDIA driver dynamically through `purego` and embeds precompiled PTX, so neither CGO nor a CUDA toolkit is needed at build time.
2. **Device selection is a first-class option**: the same model code runs on CPU or CUDA. `WithDevice("cpu" | "cuda" | "cuda:N" | "auto")` chooses the backend at load time; CPU is the default.
3. **Small and stable public API**: users only see `AutoTokenizer`, `AutoModelForCausalLM`, `Generate`, `Chat`, `Engine`, `WithDevice`, `AvailableDevices` and their options. Everything else is unexported.
4. **Weights stay in place on CPU**: `safetensors` files are `mmap`-ed; `bf16`/`f16` weights are consumed directly by the kernels. On CUDA, weights are uploaded once to VRAM as bf16.
5. **Families are added through a registry**: every model family implements the `causalModel` interface and registers itself in `init()` via `registerArchitecture`.
6. **Unverified architectures are not "supported"**: every family needs synthetic tests and a comparison of real model logits against a PyTorch reference, on every backend it claims to support.

## Layers

```
┌─────────────────────────────────────────────────────────────────────┐
│ Public API                                                          │
│ model.go · device.go · generate.go · chat.go · engine.go            │
│ tokenizer.go · paged_kv.go                                          │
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
| `generate.go` | `Generate`, generation options (including `WithContext` and `WithPriority`), context cancellation checks, sampling (temperature/top-k/top-p/repetition penalty) |
| `chat.go` | `Chat`/`ChatContext`, `ChatOption`, streaming and incremental decoding (shared by `CausalLM` and `Engine`) |
| `engine.go` | Continuous-batching `Engine`: request queue with bounded capacity/backpressure, priority ordering, context cancellation and per-request timeout handling, single scheduler goroutine, admission control, page allocator/block tables, prefill chunks + batched decode, sampling/EOS/callback handling, LongRoPE boundary rebuild, `EngineStats`, `EngineOption`s |
| `paged_kv.go` | `pagedModel`/`pagedKVCache` interfaces, CPU paged KV cache, paged KV append/attention, CPU `forwardPaged` for dense and Gemma models, per-item RoPE selection for LongRoPE |
| `config.go` | `config.json` parsing, family detection, normalized `modelConfig`, standard RoPE scaling and LongRoPE frequencies |
| `quant.go` | GGML quantized block formats (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K): dequantization, direct CPU blockwise dot products, row scratch pool |
| `gguf.go` | GGUF v2/v3 parser, metadata value decoding, `mmap`-backed tensor infos/views, tensor byte-size validation |
| `gguf_model.go` | GGUF metadata → `modelConfig` (all families, Mistral name detection, RoPE/LongRoPE/rope_freqs, token IDs, Qwen3-MoE/MiniMax-M2 expert metadata, Nanbeige loops, Muse Glimmer sliding pattern/logit scale), canonical tensor-name mapping, Llama/Mistral/Granite/SmolLM3/Nanbeige/Muse Glimmer Q/K un-permutation, Qwen3-MoE/MiniMax-M2 packed 3D expert splitting, GGUF-backed `weightStore` |
| `gguf_tokenizer.go` | Tokenizer reconstruction from GGUF metadata: GPT-2-style BPE (tokens/merges/pre-tokenizer presets including `dbrx`, `refact`, `smaug-bpe`, `minimax-m2`, `inkling2`) and SentencePiece-style score-BPE (Mistral, Phi-3/3.5, Nanbeige), chat templates |
| `architectures.go` | Model family registry (`registerArchitecture`, `architectureBuilderFor`) |
| `model_dense.go` | Dense transformer for Qwen2/Qwen2.5, Llama 3.x/3.2, Qwen3, Qwen3-MoE, Nanbeige, MiniMax-M2, Muse Glimmer, Mistral/Ministral, Phi-3/Phi-3.5/Phi-4-mini/Phi-4, OLMo 2, Granite 3.x and SmolLM3: `causalModel` methods, CPU decode, CPU batched prefill, `runState`, KV cache; fused Phi-3 row slicing, sliding window, partial rotary and LongRoPE table selection, OLMo 2 post-norms/full-width QK-norm, Granite multipliers, SmolLM3 NoPE layers, Nanbeige loops, MiniMax full-width QK-norm/sigmoid MoE, Muse centered norms/attention gate/NoPE-sliding layers, per-layer MoE dispatch |
| `model_moe.go` | MoE routing (`moeSoftmaxTopK` for Qwen3-MoE, `moeRoute` sigmoid+bias for MiniMax-M2), CPU MoE scratch buffers and grouped-expert MLP execution (`moeMLPBatchCPU`), dense/MoE layer selection (`layerUsesMoE`) |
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
| `chat_template.go` | Public chat template API and render loop (including macro definitions/calls) |
| `jinja_lex.go` | Template and expression lexers |
| `jinja_parse.go` | Template AST and expression parser (including macro blocks and test arguments) |
| `jinja_eval.go` | Value model, variable scopes, node evaluation, methods, builtins; attribute restriction on strings/lists; macro invocation |
| `jinja_filters.go` | Filters (`trim`, `length`, `tojson`, `default`, `join`, `sort`, `unique`, `selectattr`, `rejectattr`, ...) |
| `jinja_ops.go` | Tests (`is defined`, `is string`, `sameas`, `equalto`/`eq`, `ne`, `in`, ...) and operators |
| `jinja_strftime.go` | `strftime_now` formatting |
| `cuda_select.go` | Converts a loaded CPU model into its CUDA counterpart |
| `cuda_driver.go` | CUDA driver function table, device enumeration, context, module loading, kernel launch argument packing, memory pools |
| `cuda_driver_linux.go` / `cuda_driver_other.go` | Runtime `libcuda.so.1` loading via `purego` (Linux) / unsupported-platform stub |
| `cuda_ops.go` | Device tensors, `cudaRunState`, KV cache growth, kernel launch wrappers, quantized/bf16 weight upload, quantized linear and embedding dispatch |
| `cuda_model_dense.go` | CUDA implementation of the dense families including Mistral/Ministral, Phi-3/Phi-3.5/Phi-4-mini/Phi-4, OLMo 2, Granite, SmolLM3, Qwen3-MoE, Nanbeige, MiniMax-M2 and Muse Glimmer (decode + batched prefill + paged continuous batching + logits + LongRoPE selection, quantized weights, per-layer MoE dispatch, loops, centered norms, attention gates) |
| `cuda_moe.go` | CUDA MoE scratch allocation and grouped expert execution: host top-k routing (softmax or sigmoid+bias), gather selected token columns, expert gate/up/down linear + activation, weighted scatter-add into the token accumulator |
| `cuda_model_gemma.go` | CUDA implementation of Gemma 2/3 (quantized weights, GGUF norm offset behavior, paged continuous batching) |
| `cuda_paged.go` | CUDA device-resident paged KV cache, batch metadata/position upload, per-item cos/sin tables, quantized embedding, paged KV append/attention wrappers and logits column gathering |
| `cuda_ptx.go` | Embeds `cuda_kernels.ptx` into the binary |
| `cuda_kernels.cu` | CUDA C kernel source (bf16 GEMV/GEMM, quantized fused linear kernels, quantized embedding lookup, norms/RoPE/attention/elementwise including sigmoid, paged KV append/attention/gather, MoE gather/scatter helpers) |
| `cuda_kernels.ptx` | Generated PTX (committed; regenerate with `scripts/gen-cuda-ptx.sh`) |
| `version.go` | Package documentation and version constant |

Test files live in the same package (`*_test.go`). The synthetic model/tokenizer builders are in `testutil_test.go`; CUDA tests (`cuda_test.go`) skip automatically when no CUDA device is available; the real-model test is in `integration_test.go` and runs when `GOFORMER_TEST_MODEL` is set (optionally with `GOFORMER_TEST_DEVICE=cuda`).

## Data Flow

### Loading

```
LoadModel(modelID, opts...)
  ├─ parseDeviceSpec          (cpu / cuda / cuda:N / auto)
  ├─ resolve source           (local .gguf file / local dir / Hub cache dir;
  │                            WithGGUFFile selects a GGUF file in the repo/dir)
  ├─ safetensors source:
  │    ├─ ensureFiles         (config.json, generation_config.json, index, shards)
  │    ├─ parseModelConfig    (family detection + normalized modelConfig)
  │    ├─ loadGenDefaults     (generation defaults and EOS list)
  │    └─ openWeightStore     (mmap safetensors files, build tensor map)
  ├─ GGUF source:
  │    ├─ openGGUF            (mmap, parse GGUF v2/v3 metadata + tensor infos,
  │    │                       validate per-tensor dtype/offsets/alignment)
  │    ├─ modelConfigFromGGUF (hyperparameters, RoPE/LongRoPE, token IDs)
  │    ├─ weightStoreFromGGUF (canonical tensor names, Llama Q/K un-permutation,
  │    │                       Phi-3 fused mapping, Gemma norm offset, ignore aux)
  │    └─ loadGenDefaults     (optional generation_config.json in same dir)
  ├─ architectureBuilderFor   (builder registered for the family)
  │    └─ newDenseModel / newGemmaModel   (validates and prepares host weights)
  └─ if device is cuda / auto:
       uploadModelToCUDA
         ├─ newCUDAContext      (driver init, primary context, embedded PTX module)
         ├─ memInfo check       (compressed quant / bf16 byte estimate vs free VRAM)
         └─ newCUDADenseModel / newCUDAGemmaModel
              └─ uploads weights: bf16 matrices or raw quantized blocks, f32 vectors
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

### Continuous batching Engine

```
Engine.NewEngine(model, opts...)
  ├─ pagedModel.newPagedCache(pageSize, numBlocks, tokenCap)  (CPU f32 page arrays or CUDA device pages)
  └─ go scheduler goroutine
       ├─ drain incoming requests (mutex-protected slice + wake channel)
       ├─ stable-sort pending queue by priority (higher first, FIFO within equal)
       ├─ drop queued requests whose context is done (returns ctx.Err(), frees queue slot)
       ├─ cancel active sequences whose context is done (returns ctx.Err(), frees KV pages)
       ├─ admit waiting requests while active < maxBatch and prompt pages fit
       │    ├─ skip requests that do not fit in remaining pages so later ones can run
       │    └─ fail with "KV cache exhausted" when no active sequence can free pages
       ├─ LongRoPE boundary check per sequence: ensure pages, reset processed=0, longRope=true
       ├─ build one token batch across all active sequences:
       │    ├─ give every active sequence at least one token
       │    ├─ spend remaining token capacity on prefill/rebuild chunks (up to prefillChunk)
       │    └─ per-token positions, page table references, per-token LongRoPE flags
       ├─ forwardPaged(cache, tokens, positions, pageTables, logitItems, logitDsts, longRope)
       │    ├─ CPU: token-major matmul/norm/RoPE, paged KV append, paged causal attention
       │    └─ CUDA: dim-major kernels on a dedicated stream, upload batch metadata,
       │             per-item cos/sin tables, k_append_kv_paged, k_attention_paged_dm,
       │             k_gather_cols + lm_head only for sequences that sampled
       ├─ for each sequence that finished its chunk: check context, sample next token
       │    ├─ repetition penalty, greedy/sampling RNG, EOS/max tokens/onToken callback
       │    ├─ check context again after callback (cancellation fails the request)
       │    └─ release all physical pages and return result when finished
       └─ loop (or fail all outstanding requests and close cache on Close)
```

Each request owns a caller context and a derived context (with `WithRequestTimeout` applied when configured). A context `AfterFunc` wakes the scheduler on cancellation, and the request waits on either the result or its caller context so cancellation returns promptly even while the scheduler is busy; the scheduler later removes the request, releases its KV pages and releases the timeout timer/wake hook. The pending queue is bounded when `WithMaxQueueSize` is set (`ErrEngineQueueFull`), and priority ordering is applied each time pending requests are merged. Because requests may be dropped while the scheduler is inside a forward step or a callback, callbacks may still run once after their caller returned due to cancellation; cleanup happens at the next scheduling boundary.

`pagedModel` extends the model interfaces for CPU/CUDA dense and Gemma backends:

```go
type pagedModel interface {
    newPagedCache(pageSize, numBlocks, maxTokens int) (pagedKVCache, error)
    forwardPaged(cache pagedKVCache, tokens, positions []int, pageTables [][]int32,
        logitItems []int, logitDst [][]float32, longRope []bool) error
    pagedPrefillChunk() int
}
```

Each active sequence owns `pageTable []int32` mapping logical page index to a physical page in the shared pool. Prompt pages are reserved at admission; new pages are allocated on demand for decode/rebuild positions and all pages are returned on completion or error. The same `forwardPaged` call can mix prompt chunks, rebuild chunks and single-token decode items from different sequences, each with its own page table, position and RoPE mode. On CUDA, `C` (tokens per call) must stay within the fixed register-array limit of 16; the engine rejects `WithMaxBatchSize > 16` on CUDA.

### Dense family details (Mistral, Phi-3/3.5/4-mini/4, OLMo 2, Granite, SmolLM3, Qwen3-MoE, Nanbeige, MiniMax-M2, Muse Glimmer)

- **Fused Phi-3 weights**: checkpoints store `self_attn.qkv_proj.weight` as `[qDim + 2*kvDim, hidden]` and `mlp.gate_up_proj.weight` as `[2*inter, hidden]`. `newDenseModel` validates the fused matrices and exposes Q/K/V and gate/up as zero-copy row slices (`sliceTensorRows`), so the rest of the dense forward pass is unchanged.
- **Sliding window**: `use_sliding_window` defaults to true for Mistral and Phi-3 configs. When `sliding_window > 0`, every layer uses windowed causal attention (matching the HF causal mask that masks positions `<= pos - sliding_window`).
- **Partial rotary**: `partial_rotary_factor` (0.75 for Phi-4-mini) reduces the rotary dimension used by RoPE while Q/K/V still use the full `head_dim`.
- **LongRoPE**: `rope_scaling.type == "longrope"` supplies `short_factor` and `long_factor` lists of length `ropeDim/2`. `newDenseModel` precomputes both inverse-frequency tables and the attention scale (`sqrt(1 + ln(max_pos/original_max_pos)/ln(original_max_pos))`, unless an explicit `attention_factor` is configured). `ropeForSeqLen(seqLen)` picks the long table when `seqLen > original_max_position_embeddings`; `forwardTokens` applies that choice to the whole chunk, and `forwardToken` selects per position. `Generate` detects `ropeSwitchAt()` and rebuilds the KV cache once at the boundary, matching `Phi3ForCausalLM.prepare_inputs_for_generation`.
- **Config defaults**: `original_max_position_embeddings` may appear at the top level or inside `rope_scaling`; `rms_norm_eps` defaults to `1e-5` for Phi-3; `head_dim` may be absent (derived as `hidden_size / num_attention_heads`) or explicit (e.g. Ministral).
- **OLMo 2**: `denseModel` branches on `olmo2`: no input/MLP pre-norm; Q and K are RMS-normalized over the full projection width (`qDim`/`kvDim` weights), then RoPE; the attention output passes through `post_attention_layernorm` before the residual add; the MLP reads the unnormalized residual stream and its down projection passes through `post_feedforward_layernorm` before the second residual add. GGUF maps `attn_q_norm`/`attn_k_norm`/`post_attention_norm`/`post_ffw_norm`.
- **Granite 3.x**: `EmbeddingMultiplier`, `AttentionMultiplier` (used directly as attention score scale instead of `1/sqrt(head_dim)`), `ResidualMultiplier` (applied to both attention and MLP outputs before residual adds) and `LogitsScaling` (logits divided by the value). Both `config.json` keys and GGUF `granite.embedding_scale`/`granite.attention.scale`/`granite.residual_scale`/`granite.logit_scale` are supported.
- **SmolLM3**: `no_rope_layers` is parsed into `UseRopeLayers []bool` (`1` = apply RoPE, `0` = NoPE); missing arrays (and GGUF `smollm3`) default to NoPE every 4th layer. Layers with `noRope` skip `applyRoPEHeads`/`k_rope_dm` on both Q and K.
- **Qwen3-MoE**: `model_type=qwen3_moe` / `Qwen3MoeForCausalLM` adds `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `decoder_sparse_step`, `mlp_only_layers` and `norm_topk_prob`. Attention is identical to Qwen3 (per-head Q/K RMSNorm, GQA, RoPE). Layers selected by `layerUsesMoE` load `mlp.gate.weight` (`[num_experts, hidden]`) and per-expert `mlp.experts.E.{gate,up,down}_proj.weight`; other layers keep the dense MLP. Routing computes softmax router logits in float32, selects top-k experts (lower index wins ties), normalizes selected weights when `norm_topk_prob` is set, then runs each expert's SwiGLU MLP and sums `weight * expert(x)`. CPU decode/prefill/paged paths group tokens by expert and reuse expert rows across tokens; CUDA does host routing after the batched router linear, gathers routed token columns with `k_gather_cols`, runs existing bf16/quantized linear kernels per expert, and accumulates with `k_moe_scatter_add`. GGUF `qwen3moe` maps `ffn_gate_inp.weight` to the router and splits packed 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` tensors (`[num_experts, rows, cols]` after dimension reversal) into zero-copy per-expert 2D views; `expert_count`, `expert_used_count`, `expert_feed_forward_length` (scalar or array) and optional `expert_weights_norm` are read from metadata (normalization defaults to true, matching llama.cpp's qwen3moe graph).
- **Nanbeige 4.3**: `model_type=nanbeige` / `NanbeigeForCausalLM` is a Qwen/Llama-style dense decoder (SwiGLU, RMSNorm, GQA, RoPE, no QK norm) with `num_loops` (or `len(loop_loss_weights)+1`). `newDenseModel` loads `num_hidden_layers` physical layers and expands `layers` to `phys * loops` sharing the same weight tensors; KV caches/state allocate one slot per logical layer. At the start of each non-first loop (when `skip_loop_final_norm` is false) the output norm is applied; the final norm is applied after all loops. GGUF `nanbeige` reads `num_loops`/`skip_loop_final_norm`, uses llama.cpp's NORM RoPE layout (Q/K rows un-permuted) and reconstructs its SentencePiece-style tokenizer via the `llama` metadata path.
- **MiniMax-M2**: `model_type=minimax_m2` / `MiniMaxM2ForCausalLM` uses all-MoE layers with `num_local_experts`, `num_experts_per_tok`, `intermediate_size` (expert size) and full-width `q_norm`/`k_norm` over the whole Q/K projection. Partial RoPE comes from `rotary_dim/head_dim` (or `partial_rotary_factor`). Routing uses sigmoid scores, top-k selection on `score + e_score_correction_bias`, and normalization of the selected sigmoid scores (`moeRoute` with `moeRouting=sigmoid_bias`). Both official safetensors names (`block_sparse_moe.gate.weight`, `block_sparse_moe.experts.E.w1/w3/w2`, `e_score_correction_bias`) and GGUF canonical names (`mlp.gate.weight`, `mlp.experts.E.{gate,up,down}_proj.weight`, `mlp.e_score_correction_bias`) are accepted; GGUF `minimax-m2` maps `exp_probs_b.bias` to the correction bias and splits packed expert tensors. Official FP8 safetensors with `weight_scale_inv` are not parsed yet.
- **Muse Glimmer**: `muse_glimmer` / `MuseGlimmerForConditionalGeneration` loads only the language-model part (`model.language_model.*` + root `lm_head`), ignoring vision weights. Layer weights map `input_layernorm`, `post_attention_layernorm` (applied to attention output before residual add), `pre_feedforward_layernorm` (pre-MLP) and `post_feedforward_layernorm` (applied to MLP output before residual add). Safetensors layer norms are centered (`1 + weight`) with `post_norm_eps` for post norms; GGUF folds the `+1` at conversion (`CenteredNorms=false`). Embeddings pass through a weightless RMSNorm; Q/K use weightless per-head RMSNorm with `qk_scale_factor` folded into Q norm weights (synthesized for safetensors, loaded from GGUF `attn_q_norm`/`attn_k_norm`). Attention output is multiplied by `sigmoid(gate_proj(x))` before `o_proj`; sliding layers use RoPE + sliding window while full layers are NoPE (`layer_types`/`layer_rope_theta`, GGUF `sliding_window_pattern`); logits are multiplied by `output_multiplier`/`logit_scale` before the tanh softcap. The CUDA path adds `k_sigmoid` for the gate.

### GGUF reading and quantized execution

- **Parser (`gguf.go`)**: reads GGUF v2/v3 headers, typed metadata KVs (scalars, strings, arrays), tensor infos (reversed dimensions to row-major shapes, ggml dtype, offset) and aligns the data section using `general.alignment` (default 32). Tensor payloads are zero-copy slices into the `mmap`; non-quantized tensors get `f32`/`u16` views, quantized tensors stay as raw block bytes.
- **Quant formats (`quant.go`)**: legacy 32-element blocks (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`) and 256-element K-quant super-blocks (`Q4_K`, `Q5_K`, `Q6_K`). Each block format has a reference dequantizer (used for prefill row caching, embeddings) and a fused blockwise dot product (used by CPU decode without materializing the row in memory). Matrix columns must be multiples of the block size; `checkMatrix` validates this when weights are loaded.
- **Config and weights (`gguf_model.go`)**: derives `modelConfig` from `{arch}.*` keys, supports GGUF `longrope` via `rope_factors_short.weight`/`rope_factors_long.weight` tensors (Phi-3.5/Phi-4-mini), legacy `rope_freqs.weight` factor tensors (Llama 3.x), linear/yarn/llama3 metadata scaling, Mistral name detection under `llama` architecture, and token IDs/EOS turn tokens. Canonicalization maps `token_embd`/`output`/`output_norm`/`blk.N.*` and handling:
  - Llama/Mistral, Granite and SmolLM3 GGUF Q/K rows store llama.cpp's permuted NORM-RoPE layout (NEOX architectures such as Qwen, Phi-3, Gemma and OLMo 2 are not permuted); `llamaReverseRowPermutation` adds a `rowOrder` to the tensor (row-only permutation, quant block layout unchanged). CPU matvec/matmul and CUDA upload apply the permutation.
  - Phi-3 GGUF `attn_qkv` and fused `ffn_up` map to `qkv_proj`/`gate_up_proj`; separate projections are also accepted.
  - Gemma 2/3 GGUF norms store `1 + weight` already (like transformers' `Gemma2TensorProcessor`); `NormStoredWithOne` disables the extra `+1` in `gemmaModel`/`cudaGemmaModel`.
  - Gemma layer norms map `attn_norm`, `post_attention_norm`, `ffn_norm` and `post_ffw_norm` to HF names.
  - Qwen3-MoE `ffn_gate_inp.weight` maps to `mlp.gate.weight`; packed 3D `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` tensors are split into `model.layers.N.mlp.experts.E.{gate,up,down}_proj.weight` views without copying (quantized block layout preserved). MiniMax-M2 uses the same splitting plus `exp_probs_b.bias` → `mlp.e_score_correction_bias`; `ffn_gate_inp` → `mlp.gate.weight`.
  - Nanbeige and Muse Glimmer use llama.cpp's NORM RoPE layout, so `llamaReverseRowPermutation` adds a `rowOrder` to `attn_q`/`attn_k`. Muse Glimmer maps `ffn_norm` → `pre_feedforward_layernorm`, `post_attention_norm` → `post_attention_layernorm`, `post_ffw_norm` → `post_feedforward_layernorm`, `attn_gate` → `self_attn.gate_proj`, and keeps the conversion-folded centered norms (`CenteredNorms=false`).
- **CPU**: quantized `matvec` uses `dotQuantRow` directly on block bytes; prefill `matmulCPU` dequantizes each weight row once into a scratch row (from `quantScratchPool`) and reuses it for all tokens in the chunk; embedding lookups dequantize only the selected row.
- **CUDA**: `uploadCUDAMatrix` stores quantized rows compressed in VRAM and passes the dtype in `cudaMatrix`; `cudaRunState.linear` dispatches to `k_linear_q4_0/.../k_linear_q6_k` kernels which dequantize weights in registers and support C=1 decode and C<=16 prefill. `k_embed_quant` dequantizes embedding rows on the fly. Accumulators are explicitly unrolled into registers (no local-memory spilling).
- **Tokenizer (`gguf_tokenizer.go`)**: for GPT-2-style GGUF tokenizers, vocab/merges/token types come from metadata with architecture/pre presets (`qwen2`, `llama-bpe`, `gpt-4o`/`phi4` variants, `dbrx`/`olmo2`, `refact`, `smaug-bpe`/`smollm3`, `minimax-m2`, `inkling2`/`muse-glimmer`) and `templatePostProcessor` for BOS/EOS; `smaug-bpe`/`smollm3` uses the Llama-3 regex without a default BOS. `refact` uses the legacy `ByteLevel(use_regex=true)` GPT-2 pre-tokenizer used by Granite's `tokenizer.json`; `minimax-m2` uses NFC + o200k-style Split Removed/invert + ByteLevel; `inkling2` uses the o200k-style Split Isolated + ByteLevel. For SentencePiece-style `tokenizer.ggml.model=llama`, token scores define merge priority (`bpeModel.scoreMode`); normalizer/Metaspace/decoder/Strip and Phi-3 rstrip added-token rules are reconstructed from the architecture/name (Nanbeige uses the Mistral/Llama Metaspace path). Gemma SentencePiece metadata is rejected with guidance to provide `tokenizer.json` (its UTF-8 whitespace tokens differ from the exported tokenizer.json vocabulary).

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
  - `k_silu`, `k_gelu`, `k_mul`, `k_add_inplace`, `k_add_scaled_inplace`, `k_add`, `k_copy`,
  - `k_append_kv`, `k_extract_last` — KV cache layout conversion and last-token extraction,
  - `k_append_kv_paged` — writes dim-major K/V projection columns into paged cache pages using per-item positions/page tables,
  - `k_attention_paged_dm` — paged causal attention with GQA, sliding window, softcap and online softmax; one warp per (query token, head), reading page indices per key position,
  - `k_gather_cols` — gathers hidden-state columns for only the batch items that need logits (also used by CUDA MoE to gather tokens routed to an expert),
  - `k_zero`, `k_moe_scatter_add` — zero the MoE token accumulator and scatter weighted expert outputs from `[hidden][G]` back into the `[hidden][C]` token accumulator,
  - `k_sigmoid` — sigmoid activation used by Muse Glimmer's attention output gate.
- **Layouts**: CUDA activations are dim-major `[dim][C]` with `C=1` for decode and up to 16 for prefill; weights are row-major bf16 `[out][in]`; per-call KV caches are token-major f32 `[pos][kvDim]`, while Engine caches are paged f32 pages `[numPages * pageSize][kvDim]` per layer (K and V). Logits are copied back to host for sampling; the final logit softcap and Granite logits scaling are applied on the host. Engine paged batches synchronize the paged stream before reusing host staging buffers.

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
   - If the family is a new model struct (not served by `denseModel`/`gemmaModel`), also implement `pagedModel.newPagedCache` / `forwardPaged` / `pagedPrefillChunk` on both CPU and CUDA so the continuous-batching Engine works, and add synthetic Engine parity tests.
6. **Tokenizer / template**: add new tokenizer components to `bpe.go` and template features to `jinja_*.go` if required, and compare against Python `tokenizers` / `transformers`. Lookahead/lookbehind patterns are handled by the pure-Go `regexp2` fallback in `parsePattern`; decoder normalizers that transform the concatenated text (e.g. `Strip`) must also be handled by `textStreamDecoder` so streaming matches `Decode`. If the family has existing GGUF checkpoints, add config/canonicalization/tokenizer support in `gguf_model.go` / `gguf_tokenizer.go`; test loading a real GGUF on both CPU and CUDA.
7. **Tests**:
   - Add the family to the synthetic model builder in `testutil_test.go` (load + `Generate` + `Chat` + close); `TestCUDASyntheticModels` will automatically compare CPU and CUDA logits when a GPU is present.
   - Prefer comparing real model logits with a PyTorch reference on CPU and CUDA; run the integration test with `GOFORMER_TEST_MODEL` (and `GOFORMER_TEST_DEVICE=cuda`).
   - Update the supported models table in `README.md`.

## Extension Points

- **New devices / backends (Metal, Vulkan, ROCm)**: implement `causalModel` and a `WithDevice` selector; generation, sampling and chat are device-independent.
- **Quantization**: `quant.go` owns block layouts and CPU dequant/dot paths; `cuda_ops.go` uploads compressed blocks and dispatches to `k_linear_*` / `k_embed_quant`. To add another GGUF quant type, add a `weightDType`, decode/encode mapping in `gguf.go`, `rowBytes`/block metadata and dequant/dot code in `quant.go`, and corresponding CUDA linear/embedding cases plus regenerated PTX. Quantized tensors can also be produced from other formats by populating raw block bytes and shape.
- **MoE / MLA / SSM families**: `causalModel` is independent of layer type; a new family defines its own `forwardToken`/`forwardTokens`/`runState`. Qwen3-MoE and MiniMax-M2 are implemented as per-layer branches inside the dense model with grouped expert execution on CPU/CUDA and configurable softmax/sigmoid routing. Other MoE families with shared experts, latent experts or MLA/sparse attention (DeepSeek, GLM, Kimi, Mistral 5) should reuse the router/expert plumbing and extend the layer state and CUDA kernels as needed. Prefill scratch layouts can follow the token-major (CPU) or dim-major (CUDA) convention.
- **Batched decoding / continuous batching**: implemented by `Engine` (`engine.go`) plus the `pagedModel` interface (`paged_kv.go`, `cuda_paged.go`). New families that do not fit `denseModel`/`gemmaModel` must implement `newPagedCache` and `forwardPaged` (with per-item positions, page tables and LongRoPE flags) to work with the Engine; `pagedModel` assumes tokens are processed sequentially within a sequence chunk and that attention is causal with optional sliding window/softcap. Other fields in `pagedModel` are intentionally minimal so batching/sampling semantics stay in `engine.go`.
- **Splitting into subpackages**: all internal code currently lives in one package, which keeps tests close to internals and lets platform assembly/kernels be called directly. If the package grows substantially, it can be split into `internal/tokenizer`, `internal/jinja`, `internal/model`, `internal/cpu` and `internal/cuda`; the registry and the `causalModel` interface are designed to survive that move.
- **CUDA kernel build pipeline**: keep generated PTX committed so normal builds and CI never need CUDA tools. Only `cuda_kernels.cu` changes require running `scripts/gen-cuda-ptx.sh`.
- **Context-extension schemes**: LongRoPE is the first scaling method that depends on sequence length and invalidates cached K/V rotations. Similar schemes (e.g. YaRN dynamic NTK variants) can reuse `ropeForSeqLen` and implement `ropeSwitchAt()` so `Generate` rebuilds the KV cache when needed.
