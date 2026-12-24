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

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
  unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
  unsigned int exp = (h >> 10) & 0x1fu;
  unsigned int mant = h & 0x03ffu;
  unsigned int out;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      unsigned int e = 113u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03ffu;
      out = sign | (e << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return u32_to_f32(out);
}

__device__ __forceinline__ float load_f16(const unsigned char *p) {
  unsigned short h = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
  return f16_to_f32(h);
}

__device__ __forceinline__ unsigned int load_u32(const unsigned char *p) {
  return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
         ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ void qacc(float *acc, const float *X, long col, int C, float w) {
  if (C == 1) {
    acc[0] += w * X[col];
    return;
  }
  const float *xp = X + col * C;
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    if (c < C) acc[c] += w * xp[c];
  }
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

__device__ __forceinline__ void quant_store(const float *acc, const float *bias, float *Y, int row, int C, int lane) {
  float b = bias ? bias[row] : 0.0f;
  if (C == 1) {
    float s = warp_sum(acc[0]);
    if (lane == 0) Y[row] = s + b;
    return;
  }
#pragma unroll
  for (int c = 0; c < 16; ++c) {
    if (c < C) {
      float s = warp_sum(acc[c]);
      if (lane == 0) Y[(long)row * C + c] = s + b;
    }
  }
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
// Quantized embedding lookup
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dequant_elem(int dtype, const unsigned char *row, int col, int hidden) {
  if (dtype == 8) { // Q8_0
    int b = col / 32;
    int j = col - b * 32;
    const unsigned char *p = row + (long)b * 34;
    return load_f16(p) * (float)(int)((signed char)p[2 + j]);
  }
  if (dtype == 4 || dtype == 5 || dtype == 6 || dtype == 7) { // Q4_0/Q4_1/Q5_0/Q5_1
    int b = col / 32;
    int j = col - b * 32;
    int byteIdx = j & 15;
    int blkBytes = (dtype == 4) ? 18 : (dtype == 5 ? 20 : (dtype == 6 ? 22 : 24));
    const unsigned char *p = row + (long)b * blkBytes;
    float d = load_f16(p);
    int off = 0;
    float m = 0.0f;
    unsigned int qh = 0;
    if (dtype == 4) {
      off = 2;
    } else if (dtype == 5) {
      off = 4; m = load_f16(p + 2);
    } else if (dtype == 6) {
      off = 6; qh = load_u32(p + 2);
    } else {
      off = 8; m = load_f16(p + 2); qh = load_u32(p + 4);
    }
    unsigned char byte = p[off + byteIdx];
    int nib = (j < 16) ? (int)(byte & 0x0fu) : (int)(byte >> 4);
    if (dtype == 6 || dtype == 7) {
      nib |= (int)((qh >> j) & 1u) << 4;
    }
    if (dtype == 4) return d * (float)(nib - 8);
    if (dtype == 6) return d * (float)(nib - 16);
    return d * (float)nib + m;
  }
  if (dtype == 9 || dtype == 10) { // Q4_K / Q5_K
    int b = col / 256;
    int within = col - b * 256;
    int sb = within / 32;
    int l = within - sb * 32;
    int blkBytes = (dtype == 9) ? 144 : 176;
    const unsigned char *p = row + (long)b * blkBytes;
    float d = load_f16(p);
    float dmin = load_f16(p + 2);
    const unsigned char *sc = p + 4;
    unsigned int s = 0, m = 0;
    if (sb < 4) {
      s = sc[sb] & 63u;
      m = sc[sb + 4] & 63u;
    } else {
      s = (sc[sb + 4] & 0x0fu) | ((sc[sb - 4] >> 6) << 4);
      m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
    }
    const unsigned char *qs = (dtype == 9) ? (p + 16) : (p + 48);
    unsigned char byte = qs[(sb >> 1) * 32 + l];
    int qv = (sb & 1) ? (int)(byte >> 4) : (int)(byte & 0x0fu);
    if (dtype == 10) {
      const unsigned char *qh = p + 16;
      if (qh[l] & (1u << sb)) qv += 16;
    }
    return d * (float)s * (float)qv - dmin * (float)m;
  }
  if (dtype == 11) { // Q6_K
    int b = col / 256;
    int within = col - b * 256;
    int h = within / 128;
    int pos = within - h * 128;
    const unsigned char *p = row + (long)b * 210;
    const unsigned char *ql = p + 64 * h;
    const unsigned char *qh = p + 128 + 32 * h;
    const signed char *sc = (const signed char *)(p + 192 + 8 * h);
    float d = load_f16(p + 208);
    int l = pos & 31;
    int is = l >> 4;
    int qv;
    int scIdx;
    if (pos < 32) {
      qv = (int)((ql[l] & 0x0fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      scIdx = is + 0;
    } else if (pos < 64) {
      qv = (int)((ql[l + 32] & 0x0fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      scIdx = is + 2;
    } else if (pos < 96) {
      qv = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      scIdx = is + 4;
    } else {
      qv = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      scIdx = is + 6;
    }
    return d * (float)(int)sc[scIdx] * (float)qv;
  }
  return 0.0f;
}

extern "C" __global__ void k_embed_quant(const unsigned char *table, const int *ids, float *out,
                                         int hidden, int C, float scale, int dtype, int rowBytes) {
  int d = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y;
  if (d >= hidden || c >= C) return;
  int tok = ids[c];
  const unsigned char *row = table + (long)tok * rowBytes;
  out[(long)d * C + c] = dequant_elem(dtype, row, d, hidden) * scale;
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
// Paged KV cache attention / append / gather (continuous batching)
// ---------------------------------------------------------------------------

// Copies dim-major projection src[kvDim][C] into paged K/V cache pages at each
// item's token position (positions[c]) using its page table.
extern "C" __global__ void k_append_kv_paged(float *pages, const float *src, const int *positions, const int *pageTables,
                                             int tableStride, int C, int kvDim, int pageSize) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = kvDim * C;
  if (idx >= total) return;
  int c = idx / kvDim;
  int d = idx - c * kvDim;
  int pos = positions[c];
  int blockIdxLogical = pos / pageSize;
  int phys = pageTables[(long)c * tableStride + blockIdxLogical];
  int slot = pos - blockIdxLogical * pageSize;
  long off = ((long)phys * pageSize + slot) * kvDim + d;
  pages[off] = src[(long)d * C + c];
}

// Causal attention over paged KV caches. One warp per (query token, head).
// Each item c has its own position and page table (same table for multiple
// tokens of one sequence during prefill; different tables for batched decode).
extern "C" __global__ void k_attention_paged_dm(const float *q, const float *kPages, const float *vPages, float *out,
                                                const int *positions, const int *pageTables, int tableStride,
                                                int numHeads, int numKVHeads, int headDim, int C, int pageSize,
                                                int window, float scale, float softcap) {
  int warpsPerBlock = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int task = blockIdx.x * warpsPerBlock + warp;
  if (task >= numHeads * C) return;
  int c = task / numHeads;
  int h = task - c * numHeads;
  int pos = positions[c];
  int group = numHeads / numKVHeads;
  int kvh = h / group;
  int kvDim = numKVHeads * headDim;
  const int *pt = pageTables + (long)c * tableStride;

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
  for (int j = startKey; j <= pos; ++j) {
    int logical = j / pageSize;
    int slot = j - logical * pageSize;
    int phys = pt[logical];
    long off = ((long)phys * pageSize + slot) * kvDim + kvh * headDim;
    const float *kj = kPages + off;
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
    const float *vj = vPages + off;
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

// Gathers K selected token columns from a dim-major [n][C] buffer into
// dim-major [n][K] (used to compute lm_head only for requested batch items).
extern "C" __global__ void k_gather_cols(const float *src, const int *sel, float *out, int n, int C, int K) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n * K;
  if (idx >= total) return;
  int d = idx / K;
  int k = idx - d * K;
  int s = sel[k];
  out[(long)d * K + k] = src[(long)d * C + s];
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

extern "C" __global__ void k_sigmoid(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = 1.0f / (1.0f + fast_exp(-x[i]));
}

extern "C" __global__ void k_mul(float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= b[i];
}

extern "C" __global__ void k_add_scaled_inplace(float *a, const float *b, float alpha, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i] * alpha;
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

extern "C" __global__ void k_zero(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = 0.0f;
}

// Scatters weighted expert outputs from dim-major [n][G] into the dim-major
// token accumulator [n][C]: out[d*C + idx[g]] += src[d*G + g] * weights[g].
extern "C" __global__ void k_moe_scatter_add(float *out, const float *src, const int *idx, const float *weights,
                                             int n, int G, int C) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n * G;
  if (t >= total) return;
  int d = t / G;
  int g = t - d * G;
  int tok = idx[g];
  out[(long)d * C + tok] += src[(long)d * G + g] * weights[g];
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

// ---------------------------------------------------------------------------
// Quantized linear layers (GGUF Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K)
// ---------------------------------------------------------------------------
//
// Each kernel computes Y[rows, C] = W * X + bias for up to 16 tokens in one
// call (C=1 for decode, C<=16 for prefill), using one warp per output row.
// Activations X/Y are dim-major [dim][C]. Quantized weights are dequantized on
// the fly in registers so the compressed bytes stay in device memory.

__device__ __forceinline__ void q4k_scale_min(int j, const unsigned char *q, unsigned int *d, unsigned int *m) {
  if (j < 4) {
    *d = q[j] & 63u;
    *m = q[j + 4] & 63u;
  } else {
    *d = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

extern "C" __global__ void k_linear_q8_0(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 32;
  const unsigned char *w = W + (long)row * ((long)nb * 34);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 34;
    float d = load_f16(p);
    int qv = (int)((signed char)p[2 + lane]);
    qacc(acc, X, (long)b * 32 + lane, C, d * (float)qv);
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q4_0(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 32;
  const unsigned char *w = W + (long)row * ((long)nb * 18);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  int byteIdx = lane & 15;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 18;
    float d = load_f16(p);
    unsigned char byte = p[2 + byteIdx];
    int nib = (lane < 16) ? (int)(byte & 0x0fu) : (int)(byte >> 4);
    qacc(acc, X, (long)b * 32 + lane, C, d * (float)(nib - 8));
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q4_1(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 32;
  const unsigned char *w = W + (long)row * ((long)nb * 20);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  int byteIdx = lane & 15;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 20;
    float d = load_f16(p);
    float m = load_f16(p + 2);
    unsigned char byte = p[4 + byteIdx];
    int nib = (lane < 16) ? (int)(byte & 0x0fu) : (int)(byte >> 4);
    qacc(acc, X, (long)b * 32 + lane, C, d * (float)nib + m);
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q5_0(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 32;
  const unsigned char *w = W + (long)row * ((long)nb * 22);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  int byteIdx = lane & 15;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 22;
    float d = load_f16(p);
    unsigned int qh = load_u32(p + 2);
    unsigned char byte = p[6 + byteIdx];
    int nib = (lane < 16) ? (int)(byte & 0x0fu) : (int)(byte >> 4);
    nib |= (int)((qh >> lane) & 1u) << 4;
    qacc(acc, X, (long)b * 32 + lane, C, d * (float)(nib - 16));
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q5_1(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 32;
  const unsigned char *w = W + (long)row * ((long)nb * 24);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  int byteIdx = lane & 15;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 24;
    float d = load_f16(p);
    float m = load_f16(p + 2);
    unsigned int qh = load_u32(p + 4);
    unsigned char byte = p[8 + byteIdx];
    int nib = (lane < 16) ? (int)(byte & 0x0fu) : (int)(byte >> 4);
    nib |= (int)((qh >> lane) & 1u) << 4;
    qacc(acc, X, (long)b * 32 + lane, C, d * (float)nib + m);
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q4_k(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 256;
  const unsigned char *w = W + (long)row * ((long)nb * 144);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 144;
    float d = load_f16(p);
    float dmin = load_f16(p + 2);
    const unsigned char *sc = p + 4;
    const unsigned char *qs = p + 16;
    long colBase = (long)b * 256;
    for (int sb = 0; sb < 8; ++sb) {
      unsigned int s = 0, m = 0;
      q4k_scale_min(sb, sc, &s, &m);
      unsigned char byte = qs[(sb >> 1) * 32 + lane];
      int qv = (sb & 1) ? (int)(byte >> 4) : (int)(byte & 0x0fu);
      float wv = d * (float)s * (float)qv - dmin * (float)m;
      qacc(acc, X, colBase + (long)sb * 32 + lane, C, wv);
    }
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q5_k(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 256;
  const unsigned char *w = W + (long)row * ((long)nb * 176);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 176;
    float d = load_f16(p);
    float dmin = load_f16(p + 2);
    const unsigned char *sc = p + 4;
    const unsigned char *qh = p + 16;
    const unsigned char *qs = p + 48;
    long colBase = (long)b * 256;
    for (int sb = 0; sb < 8; ++sb) {
      unsigned int s = 0, m = 0;
      q4k_scale_min(sb, sc, &s, &m);
      unsigned char byte = qs[(sb >> 1) * 32 + lane];
      int qv = (sb & 1) ? (int)(byte >> 4) : (int)(byte & 0x0fu);
      if (qh[lane] & (1u << sb)) qv += 16;
      float wv = d * (float)s * (float)qv - dmin * (float)m;
      qacc(acc, X, colBase + (long)sb * 32 + lane, C, wv);
    }
  }
  quant_store(acc, bias, Y, row, C, lane);
}

extern "C" __global__ void k_linear_q6_k(const unsigned char *W, const float *X, const float *bias, float *Y,
                                         int rows, int cols, int C) {
  int warps = blockDim.x >> 5;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * warps + warp;
  if (row >= rows) return;
  int nb = cols / 256;
  const unsigned char *w = W + (long)row * ((long)nb * 210);
  float acc[16];
#pragma unroll
  for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
  int is = lane >> 4;
  for (int b = 0; b < nb; ++b) {
    const unsigned char *p = w + (long)b * 210;
    const unsigned char *ql = p;
    const unsigned char *qh = p + 128;
    const signed char *sc = (const signed char *)(p + 192);
    float d = load_f16(p + 208);
    for (int h = 0; h < 2; ++h) {
      const unsigned char *qlb = ql + 64 * h;
      const unsigned char *qhb = qh + 32 * h;
      const signed char *scb = sc + 8 * h;
      long colBase = (long)b * 256 + (long)h * 128;
      int q1 = (int)((qlb[lane] & 0x0fu) | (((qhb[lane] >> 0) & 3u) << 4)) - 32;
      int q2 = (int)((qlb[lane + 32] & 0x0fu) | (((qhb[lane] >> 2) & 3u) << 4)) - 32;
      int q3 = (int)((qlb[lane] >> 4) | (((qhb[lane] >> 4) & 3u) << 4)) - 32;
      int q4 = (int)((qlb[lane + 32] >> 4) | (((qhb[lane] >> 6) & 3u) << 4)) - 32;
      qacc(acc, X, colBase + lane, C, d * (float)(int)scb[is + 0] * (float)q1);
      qacc(acc, X, colBase + lane + 32, C, d * (float)(int)scb[is + 2] * (float)q2);
      qacc(acc, X, colBase + lane + 64, C, d * (float)(int)scb[is + 4] * (float)q3);
      qacc(acc, X, colBase + lane + 96, C, d * (float)(int)scb[is + 6] * (float)q4);
    }
  }
  quant_store(acc, bias, Y, row, C, lane);
}
