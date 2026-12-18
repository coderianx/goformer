// CUDA kernels for the Goformer CUDA backend.
//
// This file is compiled to PTX (sm_80 / Ampere or newer) and embedded into the
// Go binary. See scripts/gen-cuda-ptx.sh for the build command.
//
// Design notes:
//   - Matrices (weights) are row-major bf16; activations are f32.
//   - Activations use a "dim-major" layout [dim][C] where C is the number of
//     tokens processed together (C=1 for decode, C<=16 for batched prefill).
//     For C=1 this is identical to a plain contiguous vector.
//   - All elementwise helpers avoid libdevice math calls by using PTX
//     approximations, so the PTX has no external IR dependencies.

typedef unsigned short bf16;

__device__ __forceinline__ float u32_to_f32(unsigned int u) {
  float f;
  asm("mov.b32 %0, %1;" : "=f"(f) : "r"(u));
  return f;
}

__device__ __forceinline__ float bf16_to_f32(bf16 h) {
  return u32_to_f32(((unsigned int)h) << 16);
}

__device__ __forceinline__ float fast_exp(float x) {
  float r;
  float y = x * 1.4426950408889634f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  return r;
}

__device__ __forceinline__ float fast_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_tanh(float x) {
  float a = x < 0.0f ? -x : x;
  if (a > 15.0f) {
    return x < 0.0f ? -1.0f : 1.0f;
  }
  float e = fast_exp(-2.0f * a);
  float r = (1.0f - e) / (1.0f + e);
  return x < 0.0f ? -r : r;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_bcast0(float v) {
  return __shfl_sync(0xffffffffu, v, 0);
}

// Reduces v across a block of 128 threads (4 warps); smem must have 4 floats.
__device__ __forceinline__ float block_reduce_sum(float v, float *smem, int nwarps) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = (lane < nwarps) ? smem[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) smem[0] = t;
  }
  __syncthreads();
  return smem[0];
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

extern "C" __global__ void k_embed_1d(const bf16 *table, int token, float *out, int hidden, float scale) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < hidden) {
    out[d] = bf16_to_f32(table[(long)token * hidden + d]) * scale;
  }
}

// out is dim-major [hidden][C].
extern "C" __global__ void k_embed_dm(const bf16 *table, const int *ids, float *out, int hidden, int C, float scale) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (d >= hidden || c >= C) return;
  int tok = ids[c];
  out[(long)d * C + c] = bf16_to_f32(table[(long)tok * hidden + d]) * scale;
}

// ---------------------------------------------------------------------------
// Linear layers
// ---------------------------------------------------------------------------

// y[rows] = W[rows, cols] * x[cols] (+ bias). One warp per row.
extern "C" __global__ void k_gemv_bf16(const bf16 *W, const float *x, const float *bias, float *y, int rows, int cols) {
  int warpsPerBlock = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warpsPerBlock + warp;
  if (row >= rows) return;
  const bf16 *wrow = W + (long)row * cols;
  float acc = 0.0f;
  for (int i = lane; i < cols; i += 32) {
    acc += bf16_to_f32(wrow[i]) * x[i];
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    float v = acc;
    if (bias) v += bias[row];
    y[row] = v;
  }
}

// Y[rows][C] = W[rows, cols] * X[cols][C] (+ bias), dim-major X/Y.
// One warp per output row, 8 warps (256 threads) per block. X is staged tile
// by tile in shared memory so all warps reuse it; each lane keeps all C
// accumulators in registers.
extern "C" __global__ void k_gemm_bf16_dm(const bf16 *W, const float *X, const float *bias, float *Y, int rows, int cols, int C) {
  // Shared tile is stored token-major with a padded stride (129) so that both
  // the transposing cooperative load and the per-lane dot reads are free of
  // shared-memory bank conflicts for every C <= 16.
  __shared__ float sx[16 * 129];
  const int TILE = 128;
  const int SSTRIDE = 129;
  int warpsPerBlock = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warpsPerBlock + warp;
  bool active = row < rows;
  const bf16 *wrow = active ? (W + (long)row * cols) : W;

  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

  for (int colBase = 0; colBase < cols; colBase += TILE) {
    int tileLen = cols - colBase;
    if (tileLen > TILE) tileLen = TILE;
    int total = tileLen * C;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
      int k = idx / C;
      int c = idx - k * C;
      sx[c * SSTRIDE + k] = X[(long)colBase * C + idx];
    }
    __syncthreads();
    if (active) {
      for (int k = lane; k < tileLen; k += 32) {
        float w = bf16_to_f32(wrow[colBase + k]);
#pragma unroll
        for (int c = 0; c < 16; ++c) {
          if (c < C) acc[c] += w * sx[c * SSTRIDE + k];
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
  float b = bias ? bias[row] : 0.0f;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    if (c < C) {
      float s = warp_sum(acc[c]);
      if (lane == 0) Y[(long)row * C + c] = s + b;
    }
  }
}

// ---------------------------------------------------------------------------
// Normalization
// ---------------------------------------------------------------------------

// RMSNorm over the first dimension of a dim-major [n][C] buffer.
// One block (128 threads) per token. out may alias X.
extern "C" __global__ void k_rmsnorm_dm(const float *X, const float *w, float *out, int n, int C, float eps, int addOne) {
  int c = blockIdx.x;
  if (c >= C) return;
  __shared__ float smem[4];
  float sum = 0.0f;
  for (int d = threadIdx.x; d < n; d += blockDim.x) {
    float v = X[(long)d * C + c];
    sum += v * v;
  }
  sum = block_reduce_sum(sum, smem, blockDim.x >> 5);
  float inv = fast_rsqrt(sum / (float)n + eps);
  for (int d = threadIdx.x; d < n; d += blockDim.x) {
    float v = X[(long)d * C + c];
    float scale = 1.0f;
    if (w) scale = addOne ? (1.0f + w[d]) : w[d];
    out[(long)d * C + c] = v * inv * scale;
  }
}

// Per-head RMSNorm for q/k tensors laid out as [groups*headDim][C].
// Normalization is over headDim for every (group, token). In-place.
extern "C" __global__ void k_rmsnorm_heads_dm(float *vec, const float *w, int groups, int headDim, int C, float eps, int addOne) {
  int task = blockIdx.x;
  if (task >= groups * C) return;
  int g = task / C;
  int c = task - g * C;
  __shared__ float smem[4];
  float sum = 0.0f;
  for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
    float v = vec[((long)g * headDim + d) * C + c];
    sum += v * v;
  }
  sum = block_reduce_sum(sum, smem, blockDim.x >> 5);
  float inv = fast_rsqrt(sum / (float)headDim + eps);
  for (int d = threadIdx.x; d < headDim; d += blockDim.x) {
    long idx = ((long)g * headDim + d) * C + c;
    float v = vec[idx];
    float scale = addOne ? (1.0f + w[d]) : w[d];
    vec[idx] = v * inv * scale;
  }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

// Applies rotary embeddings to a [numHeads*headDim][C] buffer using host
// precomputed cos/sin tables laid out as [C][ropeDim/2].
extern "C" __global__ void k_rope_dm(float *vec, const float *cosTab, const float *sinTab, int numHeads, int headDim, int ropeDim, int C) {
  int half = ropeDim >> 1;
  long total = (long)numHeads * C * half;
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int i = (int)(idx % half);
  long t = idx / half;
  int c = (int)(t % C);
  int h = (int)(t / C);
  float cs = cosTab[(long)c * half + i];
  float sn = sinTab[(long)c * half + i];
  long base = (long)h * headDim * C;
  float *p1 = vec + base + (long)i * C + c;
  float *p2 = vec + base + (long)(i + half) * C + c;
  float x1 = *p1;
  float x2 = *p2;
  *p1 = x1 * cs - x2 * sn;
  *p2 = x2 * cs + x1 * sn;
}

// ---------------------------------------------------------------------------
// Attention (GQA, causal, optional sliding window and softcap)
// ---------------------------------------------------------------------------

// Online-softmax attention. One warp per (query token, head). Works for both
// decode (C=1) and batched prefill (C>1). q/out are [numHeads*headDim][C].
// kCache/vCache are token-major [pos][numKVHeads*headDim] in f32.
extern "C" __global__ void k_attention_dm(const float *q, const float *kCache, const float *vCache, float *out,
                                          int numHeads, int numKVHeads, int headDim, int startPos, int C, int window,
                                          float scale, float softcap) {
  int warpsPerBlock = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int task = blockIdx.x * warpsPerBlock + warp;
  if (task >= numHeads * C) return;
  int c = task / numHeads;
  int h = task - c * numHeads;
  int pos = startPos + c;
  int group = numHeads / numKVHeads;
  int kvh = h / group;

  float qv[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    int d = lane + t * 32;
    qv[t] = (d < headDim) ? q[((long)h * headDim + d) * C + c] : 0.0f;
  }
  float acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[t] = 0.0f;

  float m = -1e30f;
  float l = 0.0f;
  int startKey = 0;
  if (window > 0 && pos - window + 1 > 0) startKey = pos - window + 1;
  int kvDim = numKVHeads * headDim;
  const float *kbase = kCache + (long)kvh * headDim;
  const float *vbase = vCache + (long)kvh * headDim;
  for (int j = startKey; j <= pos; ++j) {
    const float *kj = kbase + (long)j * kvDim;
    float dot = 0.0f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      int d = lane + t * 32;
      if (d < headDim) dot += qv[t] * kj[d];
    }
    dot = warp_sum(dot);
    dot = warp_bcast0(dot);
    float score = dot * scale;
    if (softcap > 0.0f) score = softcap * fast_tanh(score / softcap);
    float newM = score > m ? score : m;
    float alpha = fast_exp(m - newM);
    float p = fast_exp(score - newM);
    l = l * alpha + p;
    const float *vj = vbase + (long)j * kvDim;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      int d = lane + t * 32;
      if (d < headDim) acc[t] = acc[t] * alpha + p * vj[d];
    }
    m = newM;
  }
  float inv = 1.0f / l;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    int d = lane + t * 32;
    if (d < headDim) out[((long)h * headDim + d) * C + c] = acc[t] * inv;
  }
}

// ---------------------------------------------------------------------------
// Elementwise kernels (contiguous buffers)
// ---------------------------------------------------------------------------

extern "C" __global__ void k_silu(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  x[i] = v / (1.0f + fast_exp(-v));
}

extern "C" __global__ void k_gelu(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  x[i] = 0.5f * v * (1.0f + fast_tanh(u));
}

extern "C" __global__ void k_mul(float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= b[i];
}

extern "C" __global__ void k_add_inplace(float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

extern "C" __global__ void k_add(const float *a, const float *b, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void k_copy(float *out, const float *in, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i];
}

// ---------------------------------------------------------------------------
// KV cache helpers
// ---------------------------------------------------------------------------

// Copies a dim-major [kvDim][C] projection into the token-major KV cache at
// positions [startPos, startPos+C).
extern "C" __global__ void k_append_kv(float *cache, const float *src, int startPos, int C, int kvDim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kvDim * C;
  if (idx >= total) return;
  int c = idx / kvDim;
  int d = idx - c * kvDim;
  cache[(long)(startPos + c) * kvDim + d] = src[(long)d * C + c];
}

// Extracts the last token column (C-1) from a dim-major [n][C] buffer.
extern "C" __global__ void k_extract_last(const float *src, float *out, int n, int C) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d < n) out[d] = src[(long)d * C + (C - 1)];
}
