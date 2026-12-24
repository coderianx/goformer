package goformer

import (
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// cudaPrefillChunk is the number of prompt tokens processed together by the
// batched prefill kernels. It must match the fixed register array size (16) in
// the CUDA kernels.
const cudaPrefillChunk = 16

type cudaMatrix struct {
	ptr        uintptr
	rows, cols int
	dtype      weightDType // dtypeBF16 or a quantized weight dtype (zero means bf16)
}

type cudaVector struct {
	ptr uintptr
	n   int
}

func f32ToBF16(f float32) uint16 {
	u := math.Float32bits(f)
	if u != u { // NaN
		return 0x7FC0
	}
	// Round to nearest even.
	r := uint32(0x7FFF) + ((u >> 16) & 1)
	return uint16((u + r) >> 16)
}

// uploadMatrix copies a weight matrix to the device. Non-quantized weights are
// converted to row-major bf16; quantized GGUF weights are uploaded in their
// compressed block format and dequantized inside the linear kernels. Must be
// called inside withCtx.
func uploadCUDAMatrix(ctx *cudaContext, pool *cudaPool, t *tensor, rows, cols int) (cudaMatrix, error) {
	if rows <= 0 || cols <= 0 {
		return cudaMatrix{}, fmt.Errorf("cuda: empty weight matrix")
	}
	if t.dtype.quantized() {
		rowBytes := t.dtype.rowBytes(cols)
		nbytes := rows * rowBytes
		if nbytes == 0 || len(t.raw) < nbytes {
			return cudaMatrix{}, fmt.Errorf("cuda: quantized weight tensor has %d bytes, need %d for %dx%d %s", len(t.raw), nbytes, rows, cols, t.dtype)
		}
		ptr, err := pool.alloc(int64(nbytes))
		if err != nil {
			return cudaMatrix{}, err
		}
		if t.rowOrder == nil {
			if err := ctx.copyHtoD(ptr, unsafe.Pointer(&t.raw[0]), nbytes); err != nil {
				return cudaMatrix{}, err
			}
		} else {
			buf := make([]byte, nbytes)
			for r := 0; r < rows; r++ {
				src := t.rowIndex(r)
				copy(buf[r*rowBytes:(r+1)*rowBytes], t.raw[src*rowBytes:(src+1)*rowBytes])
			}
			if err := ctx.copyHtoD(ptr, unsafe.Pointer(&buf[0]), nbytes); err != nil {
				return cudaMatrix{}, err
			}
			runtime.KeepAlive(buf)
		}
		return cudaMatrix{ptr: ptr, rows: rows, cols: cols, dtype: t.dtype}, nil
	}

	n := rows * cols
	if n == 0 {
		return cudaMatrix{}, fmt.Errorf("cuda: empty weight matrix")
	}
	ptr, err := pool.alloc(int64(n) * 2)
	if err != nil {
		return cudaMatrix{}, err
	}
	switch t.dtype {
	case dtypeBF16:
		if t.rowOrder == nil {
			if err := ctx.copyHtoD(ptr, unsafe.Pointer(&t.u16[0]), n*2); err != nil {
				return cudaMatrix{}, err
			}
		} else {
			buf := make([]uint16, n)
			for r := 0; r < rows; r++ {
				src := t.rowIndex(r)
				copy(buf[r*cols:(r+1)*cols], t.u16[src*cols:(src+1)*cols])
			}
			if err := ctx.copyHtoD(ptr, unsafe.Pointer(&buf[0]), n*2); err != nil {
				return cudaMatrix{}, err
			}
			runtime.KeepAlive(buf)
		}
	case dtypeF32:
		buf := make([]uint16, n)
		if t.rowOrder == nil {
			for i := 0; i < n; i++ {
				buf[i] = f32ToBF16(t.f32[i])
			}
		} else {
			for r := 0; r < rows; r++ {
				src := t.rowIndex(r)
				for c := 0; c < cols; c++ {
					buf[r*cols+c] = f32ToBF16(t.f32[src*cols+c])
				}
			}
		}
		if err := ctx.copyHtoD(ptr, unsafe.Pointer(&buf[0]), n*2); err != nil {
			return cudaMatrix{}, err
		}
		runtime.KeepAlive(buf)
	case dtypeF16:
		buf := make([]uint16, n)
		if t.rowOrder == nil {
			for i := 0; i < n; i++ {
				buf[i] = f32ToBF16(float16Table[t.u16[i]])
			}
		} else {
			for r := 0; r < rows; r++ {
				src := t.rowIndex(r)
				for c := 0; c < cols; c++ {
					buf[r*cols+c] = f32ToBF16(float16Table[t.u16[src*cols+c]])
				}
			}
		}
		if err := ctx.copyHtoD(ptr, unsafe.Pointer(&buf[0]), n*2); err != nil {
			return cudaMatrix{}, err
		}
		runtime.KeepAlive(buf)
	default:
		return cudaMatrix{}, fmt.Errorf("cuda: unsupported weight dtype %s", t.dtype)
	}
	return cudaMatrix{ptr: ptr, rows: rows, cols: cols, dtype: dtypeBF16}, nil
}

// uploadCUDAVector copies a float32 vector to the device. Empty vectors are
// returned with a zero pointer. Must be called inside withCtx.
func uploadCUDAVector(ctx *cudaContext, pool *cudaPool, v []float32) (cudaVector, error) {
	if len(v) == 0 {
		return cudaVector{}, nil
	}
	ptr, err := pool.alloc(int64(len(v)) * 4)
	if err != nil {
		return cudaVector{}, err
	}
	if err := ctx.copyHtoD(ptr, unsafe.Pointer(&v[0]), len(v)*4); err != nil {
		return cudaVector{}, err
	}
	return cudaVector{ptr: ptr, n: len(v)}, nil
}

func cudaGrid1D(n, block int) uint32 {
	if n <= 0 {
		return 1
	}
	return uint32((n + block - 1) / block)
}

// cudaRunState is the GPU working state for one generation call.
type cudaRunState struct {
	ctx      *cudaContext
	pool     *cudaPool
	stream   uintptr
	closed   bool
	hidden   int
	inter    int
	qDim     int
	kvDim    int
	vocab    int
	layers   int
	ropeHalf int

	cacheLen   int
	cacheLimit int
	kCache     []uintptr
	vCache     []uintptr

	// Scratch buffers, each sized for cudaPrefillChunk tokens in dim-major
	// layout [dim][C]. With C=1 they are plain contiguous vectors.
	x, xn, tmp, residual uintptr
	q, attn              uintptr
	gate, up             uintptr
	kTmp, vTmp           uintptr
	lastHidden           uintptr
	hiddenPtr            uintptr

	idsDev uintptr
	idsCPU []int32

	cosDev, sinDev           uintptr
	cosCPU, sinCPU           []float32
	cosLocalDev, sinLocalDev uintptr
	cosLocalCPU, sinLocalCPU []float32

	logitsDev uintptr
	moe       cudaMoEScratch
}

type cudaStateDims struct {
	hidden, inter, qDim, kvDim, vocab, layers, ropeHalf int
	hasLocalRope                                        bool
	cacheLimit                                          int
	numExperts, moeInter, topK                          int
}

func newCUDARunState(ctx *cudaContext, d cudaStateDims) (*cudaRunState, error) {
	initial := d.cacheLimit
	if initial > 256 {
		initial = 256
	}
	if initial < 1 {
		initial = 1
	}
	s := &cudaRunState{
		ctx:        ctx,
		pool:       newCUDAPool(ctx),
		hidden:     d.hidden,
		inter:      d.inter,
		qDim:       d.qDim,
		kvDim:      d.kvDim,
		vocab:      d.vocab,
		layers:     d.layers,
		ropeHalf:   d.ropeHalf,
		cacheLen:   initial,
		cacheLimit: d.cacheLimit,
		kCache:     make([]uintptr, d.layers),
		vCache:     make([]uintptr, d.layers),
		idsCPU:     make([]int32, cudaPrefillChunk),
		cosCPU:     make([]float32, cudaPrefillChunk*d.ropeHalf),
		sinCPU:     make([]float32, cudaPrefillChunk*d.ropeHalf),
	}
	if d.hasLocalRope {
		s.cosLocalCPU = make([]float32, cudaPrefillChunk*d.ropeHalf)
		s.sinLocalCPU = make([]float32, cudaPrefillChunk*d.ropeHalf)
	}
	err := ctx.withCtx(func() error {
		var err error
		alloc := func(n float64) uintptr {
			if err != nil {
				return 0
			}
			var p uintptr
			p, err = s.pool.alloc(int64(math.Ceil(n)))
			return p
		}
		C := float64(cudaPrefillChunk)
		s.x = alloc(float64(d.hidden) * C * 4)
		s.xn = alloc(float64(d.hidden) * C * 4)
		s.tmp = alloc(float64(d.hidden) * C * 4)
		s.residual = alloc(float64(d.hidden) * C * 4)
		s.q = alloc(float64(d.qDim) * C * 4)
		s.attn = alloc(float64(d.qDim) * C * 4)
		s.gate = alloc(float64(d.inter) * C * 4)
		s.up = alloc(float64(d.inter) * C * 4)
		s.kTmp = alloc(float64(d.kvDim) * C * 4)
		s.vTmp = alloc(float64(d.kvDim) * C * 4)
		s.lastHidden = alloc(float64(d.hidden) * 4)
		s.idsDev = alloc(float64(cudaPrefillChunk) * 4)
		ropeBytes := float64(cudaPrefillChunk) * float64(d.ropeHalf) * 4
		s.cosDev = alloc(ropeBytes)
		s.sinDev = alloc(ropeBytes)
		if d.hasLocalRope {
			s.cosLocalDev = alloc(ropeBytes)
			s.sinLocalDev = alloc(ropeBytes)
		}
		s.logitsDev = alloc(float64(d.vocab) * 4)
		kvBytes := float64(initial) * float64(d.kvDim) * 4
		for i := 0; i < d.layers; i++ {
			s.kCache[i] = alloc(kvBytes)
			s.vCache[i] = alloc(kvBytes)
		}
		if err != nil {
			return err
		}
		if d.numExperts > 0 {
			s.moe, err = allocCUDAMoEScratch(ctx, s.pool, d.hidden, d.moeInter, d.numExperts, d.topK, cudaPrefillChunk)
			if err != nil {
				return err
			}
		}
		if r := ctx.lib.cuStreamCreate(&s.stream, 0); r != 0 {
			return ctx.lib.err("cuStreamCreate", r)
		}
		return nil
	})
	if err != nil {
		_ = ctx.withCtx(func() error { return s.pool.close() })
		return nil, err
	}
	return s, nil
}

func (s *cudaRunState) close() error {
	if s == nil || s.closed {
		return nil
	}
	s.closed = true
	return s.ctx.withCtx(func() error {
		var firstErr error
		if s.stream != 0 {
			_ = s.ctx.lib.cuStreamSynchronize(s.stream)
			if r := s.ctx.lib.cuStreamDestroy(s.stream); r != 0 {
				firstErr = s.ctx.lib.err("cuStreamDestroy", r)
			}
			s.stream = 0
		}
		if err := s.pool.close(); err != nil && firstErr == nil {
			firstErr = err
		}
		return firstErr
	})
}

// ensureKV grows the KV cache so that position pos fits. Must be called inside
// withCtx.
func (s *cudaRunState) ensureKV(pos int) error {
	if pos < s.cacheLen {
		return nil
	}
	newCap := s.cacheLen * 2
	for newCap <= pos {
		newCap *= 2
	}
	if newCap > s.cacheLimit {
		newCap = s.cacheLimit
	}
	oldBytes := s.cacheLen * s.kvDim * 4
	newBytes := newCap * s.kvDim * 4
	for i := 0; i < s.layers; i++ {
		nk, err := s.pool.alloc(int64(newBytes))
		if err != nil {
			return err
		}
		if err := s.ctx.copyDtoD(nk, s.kCache[i], oldBytes); err != nil {
			return err
		}
		nv, err := s.pool.alloc(int64(newBytes))
		if err != nil {
			return err
		}
		if err := s.ctx.copyDtoD(nv, s.vCache[i], oldBytes); err != nil {
			return err
		}
		s.pool.free(s.kCache[i])
		s.pool.free(s.vCache[i])
		s.kCache[i] = nk
		s.vCache[i] = nv
	}
	s.cacheLen = newCap
	return nil
}

// --- low-level kernel launch helpers (must run inside withCtx) ---

func (s *cudaRunState) embed1d(table cudaMatrix, token int, out uintptr, hidden int, scale float32) error {
	return s.ctx.launch(s.stream, "k_embed_1d",
		cudaGrid1D(hidden, 256), 1, 1, 256, 1, 1,
		table.ptr, token, out, hidden, scale)
}

func (s *cudaRunState) embedDM(table cudaMatrix, out uintptr, hidden, C int, scale float32) error {
	return s.ctx.launch(s.stream, "k_embed_dm",
		cudaGrid1D(hidden, 256), uint32(C), 1, 256, 1, 1,
		table.ptr, s.idsDev, out, hidden, C, scale)
}

func quantLinearKernel(d weightDType) (string, bool) {
	switch d {
	case dtypeQ4_0:
		return "k_linear_q4_0", true
	case dtypeQ4_1:
		return "k_linear_q4_1", true
	case dtypeQ5_0:
		return "k_linear_q5_0", true
	case dtypeQ5_1:
		return "k_linear_q5_1", true
	case dtypeQ8_0:
		return "k_linear_q8_0", true
	case dtypeQ4_K:
		return "k_linear_q4_k", true
	case dtypeQ5_K:
		return "k_linear_q5_k", true
	case dtypeQ6_K:
		return "k_linear_q6_k", true
	}
	return "", false
}

// embedQuant gathers C token rows from a quantized embedding matrix into the
// dim-major activation buffer [hidden][C].
func (s *cudaRunState) embedQuant(table cudaMatrix, tokens []int, out uintptr, hidden, C int, scale float32) error {
	if err := s.uploadTokenIDs(tokens); err != nil {
		return err
	}
	rowBytes := table.dtype.rowBytes(table.cols)
	return s.ctx.launch(s.stream, "k_embed_quant",
		cudaGrid1D(hidden, 256), uint32(C), 1, 256, 1, 1,
		table.ptr, s.idsDev, out, hidden, C, scale, int(table.dtype), rowBytes)
}

// linear computes Y = W*X + bias where X/Y are dim-major with C tokens.
// Quantized matrices use kernels that dequantize weight blocks on the fly.
func (s *cudaRunState) linear(W cudaMatrix, X uintptr, bias cudaVector, Y uintptr, C int) error {
	if kernel, ok := quantLinearKernel(W.dtype); ok {
		warpsPerBlock := 4
		if C > 1 {
			warpsPerBlock = 8
		}
		return s.ctx.launch(s.stream, kernel,
			cudaGrid1D(W.rows, warpsPerBlock), 1, 1, uint32(warpsPerBlock*32), 1, 1,
			W.ptr, X, bias.ptr, Y, W.rows, W.cols, C)
	}
	if W.dtype != dtypeBF16 && W.dtype != dtypeUnknown {
		return fmt.Errorf("cuda: unsupported linear weight dtype %s", W.dtype)
	}
	if C == 1 {
		const warpsPerBlock = 4
		return s.ctx.launch(s.stream, "k_gemv_bf16",
			cudaGrid1D(W.rows, warpsPerBlock), 1, 1, warpsPerBlock*32, 1, 1,
			W.ptr, X, bias.ptr, Y, W.rows, W.cols)
	}
	const warpsPerBlock = 8
	return s.ctx.launch(s.stream, "k_gemm_bf16_dm",
		cudaGrid1D(W.rows, warpsPerBlock), 1, 1, warpsPerBlock*32, 1, 1,
		W.ptr, X, bias.ptr, Y, W.rows, W.cols, C)
}

func (s *cudaRunState) rmsnorm(X uintptr, w cudaVector, out uintptr, n, C int, eps float32, addOne bool) error {
	return s.ctx.launch(s.stream, "k_rmsnorm_dm",
		uint32(C), 1, 1, 128, 1, 1,
		X, w.ptr, out, n, C, eps, boolArg(addOne))
}

func (s *cudaRunState) rmsnormHeads(vec uintptr, w cudaVector, groups, headDim, C int, eps float32, addOne bool) error {
	return s.ctx.launch(s.stream, "k_rmsnorm_heads_dm",
		uint32(groups*C), 1, 1, 128, 1, 1,
		vec, w.ptr, groups, headDim, C, eps, boolArg(addOne))
}

func (s *cudaRunState) rope(vec, cos, sin uintptr, numHeads, headDim, ropeDim, C int) error {
	half := ropeDim / 2
	total := numHeads * C * half
	return s.ctx.launch(s.stream, "k_rope_dm",
		cudaGrid1D(total, 256), 1, 1, 256, 1, 1,
		vec, cos, sin, numHeads, headDim, ropeDim, C)
}

func (s *cudaRunState) attention(q, kCache, vCache, out uintptr, numHeads, numKVHeads, headDim, startPos, C, window int, scale, softcap float32) error {
	const warpsPerBlock = 4
	grid := cudaGrid1D(numHeads*C, warpsPerBlock)
	return s.ctx.launch(s.stream, "k_attention_dm",
		grid, 1, 1, warpsPerBlock*32, 1, 1,
		q, kCache, vCache, out, numHeads, numKVHeads, headDim, startPos, C, window, scale, softcap)
}

func (s *cudaRunState) elementwise(kernel string, n int, args ...any) error {
	return s.ctx.launch(s.stream, kernel, cudaGrid1D(n, 256), 1, 1, 256, 1, 1, args...)
}

func (s *cudaRunState) silu(x uintptr, n int) error {
	return s.elementwise("k_silu", n, x, n)
}

func (s *cudaRunState) gelu(x uintptr, n int) error {
	return s.elementwise("k_gelu", n, x, n)
}

func (s *cudaRunState) sigmoid(x uintptr, n int) error {
	return s.elementwise("k_sigmoid", n, x, n)
}

func (s *cudaRunState) mul(a, b uintptr, n int) error {
	return s.elementwise("k_mul", n, a, b, n)
}

func (s *cudaRunState) addInplace(a, b uintptr, n int) error {
	return s.elementwise("k_add_inplace", n, a, b, n)
}

func (s *cudaRunState) addScaledInplace(a, b uintptr, alpha float32, n int) error {
	if alpha == 1 {
		return s.addInplace(a, b, n)
	}
	return s.elementwise("k_add_scaled_inplace", n, a, b, alpha, n)
}

func (s *cudaRunState) add(a, b, out uintptr, n int) error {
	return s.elementwise("k_add", n, a, b, out, n)
}

func (s *cudaRunState) copyBuf(out, in uintptr, n int) error {
	return s.elementwise("k_copy", n, out, in, n)
}

func (s *cudaRunState) appendKV(cache, srcDM uintptr, startPos, C, kvDim int) error {
	total := kvDim * C
	return s.elementwise("k_append_kv", total, cache, srcDM, startPos, C, kvDim)
}

func (s *cudaRunState) extractLast(srcDM, out uintptr, n, C int) error {
	return s.elementwise("k_extract_last", n, srcDM, out, n, C)
}

func boolArg(b bool) int {
	if b {
		return 1
	}
	return 0
}

// prepareRope fills the host cos/sin staging buffers for [startPos,
// startPos+C) and enqueues async copies into the device buffers. Must be
// called inside withCtx.
func (s *cudaRunState) prepareRope(inv []float64, attnScale float32, startPos, C int, cosDev, sinDev uintptr, cosCPU, sinCPU []float32) error {
	half := len(inv)
	for c := 0; c < C; c++ {
		pos := float64(startPos + c)
		for i := 0; i < half; i++ {
			sin, cos := math.Sincos(pos * inv[i])
			cosCPU[c*half+i] = float32(cos) * attnScale
			sinCPU[c*half+i] = float32(sin) * attnScale
		}
	}
	bytes := C * half * 4
	if err := s.ctx.copyHtoDAsync(s.stream, cosDev, unsafe.Pointer(&cosCPU[0]), bytes); err != nil {
		return err
	}
	if err := s.ctx.copyHtoDAsync(s.stream, sinDev, unsafe.Pointer(&sinCPU[0]), bytes); err != nil {
		return err
	}
	return nil
}

func (s *cudaRunState) uploadTokenIDs(tokens []int) error {
	for i, id := range tokens {
		s.idsCPU[i] = int32(id)
	}
	return s.ctx.copyHtoDAsync(s.stream, s.idsDev, unsafe.Pointer(&s.idsCPU[0]), len(tokens)*4)
}
