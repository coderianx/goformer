package goformer

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
)

// dotF32 computes the dot product of a and b (a is truncated to len(b)).
// The loop is unrolled to help the compiler keep the accumulators in registers.
func dotF32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	s := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

// dotBF16 computes the dot product of bf16 weights w and float32 activations
// x, using the AVX2/FMA kernel on supporting amd64 CPUs.
func dotBF16(w []uint16, x []float32) float32 {
	return bf16DotKernel(w, x)
}

func dotBF16Scalar(w []uint16, x []float32) float32 {
	n := len(w)
	if len(x) < n {
		n = len(x)
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += bf16ToFloat32(w[i]) * x[i]
		s1 += bf16ToFloat32(w[i+1]) * x[i+1]
		s2 += bf16ToFloat32(w[i+2]) * x[i+2]
		s3 += bf16ToFloat32(w[i+3]) * x[i+3]
	}
	s := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		s += bf16ToFloat32(w[i]) * x[i]
	}
	return s
}

func dotF16(w []uint16, x []float32) float32 {
	n := len(w)
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += float16Table[w[i]] * x[i]
		s1 += float16Table[w[i+1]] * x[i+1]
		s2 += float16Table[w[i+2]] * x[i+2]
		s3 += float16Table[w[i+3]] * x[i+3]
	}
	s := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		s += float16Table[w[i]] * x[i]
	}
	return s
}

// matvecRows computes rows [start,end) of y = W*x for the tensor as a 2D
// matrix [rows, cols]. x must have at least cols elements and y at least end.
func (t *tensor) matvecRows(x, y []float32, start, end int) {
	cols := t.shape[1]
	if start < 0 {
		start = 0
	}
	if end > t.shape[0] {
		end = t.shape[0]
	}
	x = x[:cols]
	switch t.dtype {
	case dtypeF32:
		for r := start; r < end; r++ {
			off := t.rowIndex(r) * cols
			y[r] = dotF32(t.f32[off:off+cols], x)
		}
	case dtypeBF16:
		for r := start; r < end; r++ {
			off := t.rowIndex(r) * cols
			y[r] = dotBF16(t.u16[off:off+cols], x)
		}
	case dtypeF16:
		for r := start; r < end; r++ {
			off := t.rowIndex(r) * cols
			y[r] = dotF16(t.u16[off:off+cols], x)
		}
	default:
		if t.dtype.quantized() {
			rowBytes := t.dtype.rowBytes(cols)
			for r := start; r < end; r++ {
				srcRow := t.rowIndex(r)
				row := t.raw[srcRow*rowBytes : (srcRow+1)*rowBytes]
				y[r] = dotQuantRow(t.dtype, row, x)
			}
		}
	}
}

func workerCount(rows int) int {
	p := runtime.GOMAXPROCS(0)
	if p > rows {
		p = rows
	}
	if p < 1 {
		p = 1
	}
	return p
}

// parallelFor runs fn over [0,total) split across GOMAXPROCS workers. Workers
// are persistent goroutines so that the many small matrix-vector products of a
// transformer forward pass do not pay goroutine creation cost each time.
func parallelFor(total int, fn func(start, end int)) {
	workers := workerCount(total)
	if workers <= 1 || total < 2 {
		fn(0, total)
		return
	}
	// Split the work into several small chunks per worker and hand them out
	// dynamically. This balances fast and slow cores (P-cores/E-cores or
	// hyperthreads) and hides worker wake-up latency.
	chunk := (total + workers*6 - 1) / (workers * 6)
	if chunk < 1 {
		chunk = 1
	}
	pool := getGlobalPool()
	task := pool.get()
	task.next.Store(0)
	task.total = total
	task.chunk = chunk
	task.fn = fn
	for i := 1; i < workers; i++ {
		task.wg.Add(1)
	}
	for i := 1; i < workers; i++ {
		pool.ch <- task
	}
	runTaskChunks(task)
	task.wg.Wait()
	pool.put(task)
}

func runTaskChunks(task *parallelTask) {
	for {
		start := int(task.next.Add(int64(task.chunk))) - task.chunk
		if start >= task.total {
			return
		}
		end := start + task.chunk
		if end > task.total {
			end = task.total
		}
		task.fn(start, end)
	}
}

type parallelTask struct {
	fn    func(start, end int)
	total int
	chunk int
	next  atomic.Int64
	wg    sync.WaitGroup
}

type workerPool struct {
	ch   chan *parallelTask
	mu   sync.Mutex
	free []*parallelTask
}

var (
	globalPoolOnce sync.Once
	globalPool     *workerPool
)

func getGlobalPool() *workerPool {
	globalPoolOnce.Do(func() {
		p := &workerPool{ch: make(chan *parallelTask, 1024)}
		workers := runtime.GOMAXPROCS(0)
		if workers < 1 {
			workers = 1
		}
		for i := 0; i < workers; i++ {
			go p.worker()
		}
		globalPool = p
	})
	return globalPool
}

func (p *workerPool) worker() {
	for task := range p.ch {
		runTaskChunks(task)
		task.wg.Done()
	}
}

func (p *workerPool) put(task *parallelTask) {
	task.fn = nil
	p.mu.Lock()
	p.free = append(p.free, task)
	p.mu.Unlock()
}

func (p *workerPool) get() *parallelTask {
	p.mu.Lock()
	defer p.mu.Unlock()
	if n := len(p.free); n > 0 {
		t := p.free[n-1]
		p.free = p.free[:n-1]
		return t
	}
	return &parallelTask{}
}

// matvec computes y[:rows] = W*x where W is the tensor's 2D shape [rows, cols].
// Rows are distributed across a few goroutines.
func (t *tensor) matvec(x, y []float32) {
	rows, cols, err := t.mat2D("matvec")
	if err != nil {
		panic(err)
	}
	if len(x) < cols {
		panic("goformer: matvec input too short")
	}
	if len(y) < rows {
		panic("goformer: matvec output too short")
	}
	y = y[:rows]
	parallelFor(rows, func(start, end int) {
		t.matvecRows(x, y, start, end)
	})
}

// addBias adds b to v in place. It is a no-op if b is nil.
func addBias(v []float32, b []float32) {
	if b == nil {
		return
	}
	for i := range v {
		v[i] += b[i]
	}
}

// copyRowTo copies row r of the tensor into dst, multiplied by scale.
// It is used for embedding lookups (handles all supported dtypes).
func (t *tensor) copyRowTo(r int, dst []float32, scale float32) {
	cols := t.shape[1]
	if len(dst) < cols {
		panic("goformer: copyRowTo destination too short")
	}
	dst = dst[:cols]
	srcRow := t.rowIndex(r)
	switch t.dtype {
	case dtypeF32:
		src := t.f32[srcRow*cols : (srcRow+1)*cols]
		if scale == 1 {
			copy(dst, src)
		} else {
			for i, v := range src {
				dst[i] = v * scale
			}
		}
	case dtypeBF16:
		src := t.u16[srcRow*cols : (srcRow+1)*cols]
		for i, v := range src {
			dst[i] = bf16ToFloat32(v) * scale
		}
	case dtypeF16:
		src := t.u16[srcRow*cols : (srcRow+1)*cols]
		for i, v := range src {
			dst[i] = float16Table[v] * scale
		}
	default:
		if t.dtype.quantized() {
			rowBytes := t.dtype.rowBytes(cols)
			row := t.raw[srcRow*rowBytes : (srcRow+1)*rowBytes]
			if err := dequantizeRow(t.dtype, row, dst); err != nil {
				panic(err)
			}
			if scale != 1 {
				for i := range dst {
					dst[i] *= scale
				}
			}
		}
	}
}

// rmsNorm computes out = x / rms(x) * weight (or * (1+weight) for Gemma style
// norms when addOne is true). out may alias x.
func rmsNorm(x, weight, out []float32, eps float32, addOne bool) {
	n := len(x)
	var sum float32
	for i := 0; i < n; i++ {
		v := x[i]
		sum += v * v
	}
	inv := float32(1.0 / math.Sqrt(float64(sum/float32(n)+eps)))
	if weight == nil {
		for i := 0; i < n; i++ {
			out[i] = x[i] * inv
		}
		return
	}
	if addOne {
		for i := 0; i < n; i++ {
			out[i] = x[i] * inv * (1 + weight[i])
		}
		return
	}
	for i := 0; i < n; i++ {
		out[i] = x[i] * inv * weight[i]
	}
}

// rmsNormHeads applies per-head RMS normalization in place. vec is laid out as
// numHeads contiguous vectors of length headDim.
func rmsNormHeads(vec []float32, weight []float32, numHeads, headDim int, eps float32, addOne bool) {
	for h := 0; h < numHeads; h++ {
		rmsNorm(vec[h*headDim:(h+1)*headDim], weight, vec[h*headDim:(h+1)*headDim], eps, addOne)
	}
}

func siluInPlace(x []float32) {
	for i, v := range x {
		x[i] = v / (1 + float32(math.Exp(float64(-v))))
	}
}

func geluTanhInPlace(x []float32) {
	const c = 0.7978845608028654 // sqrt(2/pi)
	for i, v := range x {
		x[i] = 0.5 * v * (1 + float32(math.Tanh(float64(c*(v+0.044715*v*v*v)))))
	}
}

func applyActivation(x []float32, act string) {
	switch act {
	case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
		geluTanhInPlace(x)
	default: // silu
		siluInPlace(x)
	}
}

func mulInPlace(dst, a, b []float32) {
	for i := range dst {
		dst[i] = a[i] * b[i]
	}
}

func sigmoidInPlace(x []float32) {
	for i, v := range x {
		x[i] = sigmoidFloat32(v)
	}
}

func addScaledInPlace(dst, a []float32, scale float32) {
	if scale == 1 {
		for i := range dst {
			dst[i] += a[i]
		}
		return
	}
	for i := range dst {
		dst[i] += a[i] * scale
	}
}

func scaleInPlace(a []float32, scale float32) {
	if scale == 1 {
		return
	}
	for i := range a {
		a[i] *= scale
	}
}

func addInPlace(dst, a []float32) {
	for i := range dst {
		dst[i] += a[i]
	}
}

func softmaxInPlace(x []float32) {
	if len(x) == 0 {
		return
	}
	maxV := x[0]
	for _, v := range x[1:] {
		if v > maxV {
			maxV = v
		}
	}
	var sum float64
	for i, v := range x {
		e := math.Exp(float64(v - maxV))
		x[i] = float32(e)
		sum += e
	}
	inv := float32(1 / sum)
	for i := range x {
		x[i] *= inv
	}
}

// ropeFreqs computes the inverse RoPE frequencies for head dimension dim.
func defaultRopeInvFreq(theta float64, dim int) []float64 {
	half := dim / 2
	inv := make([]float64, half)
	// Compute in float32 like transformers does, then keep as float64 for the
	// angle computation.
	base := float32(theta)
	for i := 0; i < half; i++ {
		inv[i] = float64(1.0 / math.Pow(float64(base), float64(2*i)/float64(dim)))
	}
	return inv
}

// applyRoPEHeads applies rotary position embedding to the first ropeDim
// dimensions of every head in vec, in place. vec layout is [numHeads, headDim].
func applyRoPEHeads(vec []float32, numHeads, headDim, ropeDim int, pos int, invFreq []float64, attnScaling float32) {
	half := ropeDim / 2
	for i := 0; i < half; i++ {
		angle := float64(pos) * invFreq[i]
		sin, cos := math.Sincos(angle)
		c := float32(cos) * attnScaling
		s := float32(sin) * attnScaling
		for h := 0; h < numHeads; h++ {
			base := h * headDim
			x1 := vec[base+i]
			x2 := vec[base+i+half]
			vec[base+i] = x1*c - x2*s
			vec[base+i+half] = x2*c + x1*s
		}
	}
}

// attentionDecode computes causal (optionally sliding-window) attention for a
// single query token at position pos. q and out have length
// numHeads*headDim. kCache/vCache have length (pos+1)*kvHeads*headDim at
// least, token-major. scores is scratch space of length >= pos+1.
func attentionDecode(q, out []float32, kCache, vCache []float32, numHeads, numKVHeads, headDim int, pos int, window int, scale, softcap float32, scores []float32) {
	group := numHeads / numKVHeads
	kvDim := numKVHeads * headDim
	start := 0
	if window > 0 && pos-window+1 > 0 {
		start = pos - window + 1
	}
	n := pos - start + 1
	for h := 0; h < numHeads; h++ {
		kvHead := h / group
		qHead := q[h*headDim : (h+1)*headDim]
		// scores for keys [start, pos]
		for j := 0; j < n; j++ {
			kOff := (start+j)*kvDim + kvHead*headDim
			s := dotF32(qHead, kCache[kOff:kOff+headDim]) * scale
			if softcap > 0 {
				s = softcap * float32(math.Tanh(float64(s/softcap)))
			}
			scores[j] = s
		}
		probs := scores[:n]
		softmaxInPlace(probs)
		outHead := out[h*headDim : (h+1)*headDim]
		for d := range outHead {
			outHead[d] = 0
		}
		for j := 0; j < n; j++ {
			p := probs[j]
			if p == 0 {
				continue
			}
			vOff := (start+j)*kvDim + kvHead*headDim
			vRow := vCache[vOff : vOff+headDim]
			for d := 0; d < headDim; d++ {
				outHead[d] += p * vRow[d]
			}
		}
	}
}
