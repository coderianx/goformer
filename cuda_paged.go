package goformer

import (
	"fmt"
	"math"
	"unsafe"
)

// cudaPagedKV is a device-resident paged KV cache plus reusable batch scratch
// used by Engine's continuous-batching scheduler on CUDA.
type cudaPagedKV struct {
	ctx    *cudaContext
	pool   *cudaPool
	stream uintptr
	closed bool

	pageSize  int
	numPages  int
	kvDim     int
	layers    int
	maxBatch  int
	maxPos    int
	vocab     int
	maxBlocks int // max page-table entries per sequence

	kPages []uintptr
	vPages []uintptr

	x, xn, tmp, residual uintptr
	q, attn              uintptr
	gate, up             uintptr
	kTmp, vTmp           uintptr

	idsDev uintptr
	idsCPU []int32
	posDev uintptr
	posCPU []int32

	ptDev    uintptr
	ptCPU    []int32
	ptStride int

	selDev uintptr
	selCPU []int32

	gatherBuf uintptr

	cosDev, sinDev           uintptr
	cosCPU, sinCPU           []float32
	cosLocalDev, sinLocalDev uintptr
	cosLocalCPU, sinLocalCPU []float32

	logitsDev  uintptr
	logitsHost []float32
	moe        cudaMoEScratch
}

func newCUDAPagedCache(ctx *cudaContext, pageSize, numBlocks, maxBatch, maxPos, hidden, inter, qDim, kvDim, layers, vocab, ropeHalf int, hasLocal bool, numExperts, moeInter, topK int) (*cudaPagedKV, error) {
	if pageSize <= 0 || numBlocks <= 0 || maxBatch <= 0 || maxPos <= 0 {
		return nil, fmt.Errorf("goformer: invalid CUDA paged KV cache configuration (pageSize=%d blocks=%d maxBatch=%d maxPos=%d)", pageSize, numBlocks, maxBatch, maxPos)
	}
	if maxBatch > cudaPrefillChunk {
		return nil, fmt.Errorf("goformer: CUDA Engine supports at most %d tokens per batch (max batch size / prefill chunk), got %d", cudaPrefillChunk, maxBatch)
	}
	maxBlocks := (maxPos + pageSize - 1) / pageSize
	p := &cudaPagedKV{
		ctx:        ctx,
		pool:       newCUDAPool(ctx),
		pageSize:   pageSize,
		numPages:   numBlocks,
		kvDim:      kvDim,
		layers:     layers,
		maxBatch:   maxBatch,
		maxPos:     maxPos,
		vocab:      vocab,
		maxBlocks:  maxBlocks,
		kPages:     make([]uintptr, layers),
		vPages:     make([]uintptr, layers),
		idsCPU:     make([]int32, maxBatch),
		posCPU:     make([]int32, maxBatch),
		ptCPU:      make([]int32, maxBatch*maxBlocks),
		selCPU:     make([]int32, maxBatch),
		cosCPU:     make([]float32, maxBatch*ropeHalf),
		sinCPU:     make([]float32, maxBatch*ropeHalf),
		logitsHost: make([]float32, maxBatch*vocab),
	}
	if hasLocal {
		p.cosLocalCPU = make([]float32, maxBatch*ropeHalf)
		p.sinLocalCPU = make([]float32, maxBatch*ropeHalf)
	}
	err := ctx.withCtx(func() error {
		var err error
		alloc := func(n float64) uintptr {
			if err != nil {
				return 0
			}
			var ptr uintptr
			ptr, err = p.pool.alloc(int64(n))
			return ptr
		}
		C := float64(maxBatch)
		p.x = alloc(float64(hidden) * C * 4)
		p.xn = alloc(float64(hidden) * C * 4)
		p.tmp = alloc(float64(hidden) * C * 4)
		p.residual = alloc(float64(hidden) * C * 4)
		p.q = alloc(float64(qDim) * C * 4)
		p.attn = alloc(float64(qDim) * C * 4)
		p.gate = alloc(float64(inter) * C * 4)
		p.up = alloc(float64(inter) * C * 4)
		p.kTmp = alloc(float64(kvDim) * C * 4)
		p.vTmp = alloc(float64(kvDim) * C * 4)
		p.idsDev = alloc(C * 4)
		p.posDev = alloc(C * 4)
		p.ptDev = alloc(C * float64(maxBlocks) * 4)
		p.selDev = alloc(C * 4)
		p.gatherBuf = alloc(float64(hidden) * C * 4)
		ropeBytes := C * float64(ropeHalf) * 4
		p.cosDev = alloc(ropeBytes)
		p.sinDev = alloc(ropeBytes)
		if hasLocal {
			p.cosLocalDev = alloc(ropeBytes)
			p.sinLocalDev = alloc(ropeBytes)
		}
		p.logitsDev = alloc(C * float64(vocab) * 4)
		if err != nil {
			return err
		}
		pageBytes := int64(numBlocks) * int64(pageSize) * int64(kvDim) * 4
		if pageBytes <= 0 {
			return fmt.Errorf("goformer: invalid paged KV page size")
		}
		for i := 0; i < layers; i++ {
			if p.kPages[i], err = p.pool.alloc(pageBytes); err != nil {
				return err
			}
			if p.vPages[i], err = p.pool.alloc(pageBytes); err != nil {
				return err
			}
		}
		if numExperts > 0 {
			p.moe, err = allocCUDAMoEScratch(ctx, p.pool, hidden, moeInter, numExperts, topK, maxBatch)
			if err != nil {
				return err
			}
		}
		if r := ctx.lib.cuStreamCreate(&p.stream, 0); r != 0 {
			return ctx.lib.err("cuStreamCreate", r)
		}
		return nil
	})
	if err != nil {
		_ = ctx.withCtx(func() error {
			if p.stream != 0 {
				_ = ctx.lib.cuStreamDestroy(p.stream)
				p.stream = 0
			}
			return p.pool.close()
		})
		return nil, err
	}
	return p, nil
}

func (p *cudaPagedKV) close() error {
	if p == nil || p.closed {
		return nil
	}
	p.closed = true
	return p.ctx.withCtx(func() error {
		var firstErr error
		if p.stream != 0 {
			_ = p.ctx.lib.cuStreamSynchronize(p.stream)
			if r := p.ctx.lib.cuStreamDestroy(p.stream); r != 0 {
				firstErr = p.ctx.lib.err("cuStreamDestroy", r)
			}
			p.stream = 0
		}
		if err := p.pool.close(); err != nil && firstErr == nil {
			firstErr = err
		}
		return firstErr
	})
}

// uploadBatch copies per-token IDs/positions and per-sequence page tables to
// the device (asynchronously on the paged stream).
func (p *cudaPagedKV) uploadBatch(tokens, positions []int, pageTables [][]int32, sel []int) error {
	// Ensure the previous step finished reading the host staging buffers
	// before overwriting them with this step's batch metadata.
	if r := p.ctx.lib.cuStreamSynchronize(p.stream); r != 0 {
		return p.ctx.lib.err("cuStreamSynchronize", r)
	}
	C := len(tokens)
	stride := 0
	for _, pt := range pageTables {
		if len(pt) > stride {
			stride = len(pt)
		}
	}
	if stride <= 0 || stride > p.maxBlocks {
		return fmt.Errorf("goformer: invalid page table length %d (max %d)", stride, p.maxBlocks)
	}
	for i := 0; i < C; i++ {
		p.idsCPU[i] = int32(tokens[i])
		p.posCPU[i] = int32(positions[i])
		copy(p.ptCPU[i*stride:(i+1)*stride], pageTables[i])
	}
	for k, idx := range sel {
		if k < len(p.selCPU) {
			p.selCPU[k] = int32(idx)
		}
	}
	p.ptStride = stride
	if err := p.ctx.copyHtoDAsync(p.stream, p.idsDev, unsafe.Pointer(&p.idsCPU[0]), C*4); err != nil {
		return err
	}
	if err := p.ctx.copyHtoDAsync(p.stream, p.posDev, unsafe.Pointer(&p.posCPU[0]), C*4); err != nil {
		return err
	}
	if err := p.ctx.copyHtoDAsync(p.stream, p.ptDev, unsafe.Pointer(&p.ptCPU[0]), C*stride*4); err != nil {
		return err
	}
	if len(sel) > 0 {
		if err := p.ctx.copyHtoDAsync(p.stream, p.selDev, unsafe.Pointer(&p.selCPU[0]), len(sel)*4); err != nil {
			return err
		}
	}
	return nil
}

func (p *cudaPagedKV) embed(table cudaMatrix, out uintptr, hidden, C int, scale float32) error {
	if table.dtype.quantized() {
		rowBytes := table.dtype.rowBytes(table.cols)
		return p.ctx.launch(p.stream, "k_embed_quant",
			cudaGrid1D(hidden, 256), uint32(C), 1, 256, 1, 1,
			table.ptr, p.idsDev, out, hidden, C, scale, int(table.dtype), rowBytes)
	}
	return p.ctx.launch(p.stream, "k_embed_dm",
		cudaGrid1D(hidden, 256), uint32(C), 1, 256, 1, 1,
		table.ptr, p.idsDev, out, hidden, C, scale)
}

func (p *cudaPagedKV) appendKV(layer int, v bool, C int) error {
	src := p.kTmp
	pages := p.kPages[layer]
	if v {
		src = p.vTmp
		pages = p.vPages[layer]
	}
	total := p.kvDim * C
	return p.ctx.launch(p.stream, "k_append_kv_paged",
		cudaGrid1D(total, 256), 1, 1, 256, 1, 1,
		pages, src, p.posDev, p.ptDev, p.ptStride, C, p.kvDim, p.pageSize)
}

func (p *cudaPagedKV) pagedAttention(layer int, q, out uintptr, numHeads, numKVHeads, headDim, C, window int, scale, softcap float32) error {
	const warpsPerBlock = 4
	grid := cudaGrid1D(numHeads*C, warpsPerBlock)
	return p.ctx.launch(p.stream, "k_attention_paged_dm",
		grid, 1, 1, warpsPerBlock*32, 1, 1,
		q, p.kPages[layer], p.vPages[layer], out, p.posDev, p.ptDev, p.ptStride,
		numHeads, numKVHeads, headDim, C, p.pageSize, window, scale, softcap)
}

func (p *cudaPagedKV) prepareRopeDense(m *cudaDenseModel, C int, longRope []bool) error {
	half := len(m.ropeInv)
	for c := 0; c < C; c++ {
		inv, scale := m.densePagedInv(c, int(p.posCPU[c]), longRope)
		pos := float64(p.posCPU[c])
		for i := 0; i < half; i++ {
			sin, cos := math.Sincos(pos * inv[i])
			p.cosCPU[c*half+i] = float32(cos) * scale
			p.sinCPU[c*half+i] = float32(sin) * scale
		}
	}
	bytes := C * half * 4
	if err := p.ctx.copyHtoDAsync(p.stream, p.cosDev, unsafe.Pointer(&p.cosCPU[0]), bytes); err != nil {
		return err
	}
	return p.ctx.copyHtoDAsync(p.stream, p.sinDev, unsafe.Pointer(&p.sinCPU[0]), bytes)
}

func (p *cudaPagedKV) prepareRopeGemma(m *cudaGemmaModel, C int) error {
	fill := func(inv []float64, scale float32, cosCPU, sinCPU []float32) {
		half := len(inv)
		for c := 0; c < C; c++ {
			pos := float64(p.posCPU[c])
			for i := 0; i < half; i++ {
				sin, cos := math.Sincos(pos * inv[i])
				cosCPU[c*half+i] = float32(cos) * scale
				sinCPU[c*half+i] = float32(sin) * scale
			}
		}
	}
	fill(m.globalInv, m.globalRopeScale, p.cosCPU, p.sinCPU)
	bytes := C * len(m.globalInv) * 4
	if err := p.ctx.copyHtoDAsync(p.stream, p.cosDev, unsafe.Pointer(&p.cosCPU[0]), bytes); err != nil {
		return err
	}
	if err := p.ctx.copyHtoDAsync(p.stream, p.sinDev, unsafe.Pointer(&p.sinCPU[0]), bytes); err != nil {
		return err
	}
	if m.isGemma3 {
		fill(m.localInv, m.localRopeScale, p.cosLocalCPU, p.sinLocalCPU)
		bytes = C * len(m.localInv) * 4
		if err := p.ctx.copyHtoDAsync(p.stream, p.cosLocalDev, unsafe.Pointer(&p.cosLocalCPU[0]), bytes); err != nil {
			return err
		}
		if err := p.ctx.copyHtoDAsync(p.stream, p.sinLocalDev, unsafe.Pointer(&p.sinLocalCPU[0]), bytes); err != nil {
			return err
		}
	}
	return nil
}
