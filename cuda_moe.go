package goformer

import (
	"fmt"
	"unsafe"
)

// cudaMoEScratch holds device and host scratch for Qwen3-MoE routing and
// grouped expert execution on CUDA.
type cudaMoEScratch struct {
	maxC, numExperts, topK, moeInter, hidden int

	routerLogitsDev uintptr // [numExperts][maxC]
	moeOut          uintptr // [hidden][maxC]
	groupX          uintptr // [hidden][maxC]
	groupGate       uintptr // [moeInter][maxC]
	groupUp         uintptr // [moeInter][maxC]
	groupOut        uintptr // [hidden][maxC]
	groupIdxDev     uintptr // [maxC*topK]
	groupWDev       uintptr // [maxC*topK]

	routerHost []float32 // [numExperts][maxC]
	logitsCPU  []float32 // [numExperts]
	probs      []float32 // [numExperts]
	selIdx     []int     // [topK]
	selW       []float32 // [topK]
	allSel     []int     // [maxC*topK]
	allW       []float32 // [maxC*topK]
	counts     []int     // [numExperts]
	offsets    []int     // [numExperts]
	cursor     []int     // [numExperts]
	allIdxCPU  []int32   // [maxC*topK]
	allWCPU    []float32 // [maxC*topK]
}

// allocCUDAMoEScratch allocates device scratch for MoE layers. Must be called
// inside withCtx. Returns a zero scratch when numExperts is 0.
func allocCUDAMoEScratch(ctx *cudaContext, pool *cudaPool, hidden, moeInter, numExperts, topK, maxC int) (cudaMoEScratch, error) {
	if numExperts <= 0 {
		return cudaMoEScratch{}, nil
	}
	if maxC < 1 {
		maxC = 1
	}
	sc := cudaMoEScratch{
		maxC:       maxC,
		numExperts: numExperts,
		topK:       topK,
		moeInter:   moeInter,
		hidden:     hidden,
		routerHost: make([]float32, numExperts*maxC),
		logitsCPU:  make([]float32, numExperts),
		probs:      make([]float32, numExperts),
		selIdx:     make([]int, topK),
		selW:       make([]float32, topK),
		allSel:     make([]int, maxC*topK),
		allW:       make([]float32, maxC*topK),
		counts:     make([]int, numExperts),
		offsets:    make([]int, numExperts),
		cursor:     make([]int, numExperts),
		allIdxCPU:  make([]int32, maxC*topK),
		allWCPU:    make([]float32, maxC*topK),
	}
	alloc := func(bytes int64) (uintptr, error) {
		return pool.alloc(bytes)
	}
	var err error
	if sc.routerLogitsDev, err = alloc(int64(numExperts) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.moeOut, err = alloc(int64(hidden) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupX, err = alloc(int64(hidden) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupGate, err = alloc(int64(moeInter) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupUp, err = alloc(int64(moeInter) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupOut, err = alloc(int64(hidden) * int64(maxC) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupIdxDev, err = alloc(int64(maxC) * int64(topK) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	if sc.groupWDev, err = alloc(int64(maxC) * int64(topK) * 4); err != nil {
		return cudaMoEScratch{}, err
	}
	return sc, nil
}

// moeForward runs one sparse MoE block for C tokens. xn is the post-attention
// normalized activation in dim-major layout [hidden][C]. The weighted expert
// sum is written to sc.moeOut ([hidden][C]); the caller adds the residual.
// Must be called inside withCtx.
func (m *cudaDenseModel) moeForward(ex *cudaRunState, l *cudaDenseLayer, xn uintptr, C int, sc *cudaMoEScratch) error {
	if sc == nil || sc.numExperts != m.numExperts || sc.maxC < C {
		return fmt.Errorf("cuda: MoE scratch is not initialized for %d tokens", C)
	}
	if C < 1 || C > cudaPrefillChunk {
		return fmt.Errorf("cuda: invalid MoE token count %d", C)
	}
	if err := ex.linear(l.routerW, xn, cudaVector{}, sc.routerLogitsDev, C); err != nil {
		return err
	}
	if r := ex.ctx.lib.cuStreamSynchronize(ex.stream); r != 0 {
		return ex.ctx.lib.err("cuStreamSynchronize", r)
	}
	if err := ex.ctx.copyDtoH(unsafe.Pointer(&sc.routerHost[0]), sc.routerLogitsDev, m.numExperts*C*4); err != nil {
		return err
	}
	for c := 0; c < C; c++ {
		for e := 0; e < m.numExperts; e++ {
			sc.logitsCPU[e] = sc.routerHost[e*C+c]
		}
		moeRoute(sc.logitsCPU, m.numExperts, m.topK, m.moeRouting, m.normTopKProb, l.routerBiasHost, sc.probs, sc.selIdx, sc.selW)
		copy(sc.allSel[c*m.topK:(c+1)*m.topK], sc.selIdx)
		copy(sc.allW[c*m.topK:(c+1)*m.topK], sc.selW)
	}
	for i := range sc.counts {
		sc.counts[i] = 0
	}
	for _, e := range sc.allSel[:C*m.topK] {
		sc.counts[e]++
	}
	total := 0
	for e := 0; e < m.numExperts; e++ {
		sc.offsets[e] = total
		sc.cursor[e] = total
		total += sc.counts[e]
	}
	for c := 0; c < C; c++ {
		for k := 0; k < m.topK; k++ {
			e := sc.allSel[c*m.topK+k]
			pos := sc.cursor[e]
			sc.cursor[e]++
			sc.allIdxCPU[pos] = int32(c)
			sc.allWCPU[pos] = sc.allW[c*m.topK+k]
		}
	}
	if total > 0 {
		if err := ex.ctx.copyHtoDAsync(ex.stream, sc.groupIdxDev, unsafe.Pointer(&sc.allIdxCPU[0]), total*4); err != nil {
			return err
		}
		if err := ex.ctx.copyHtoDAsync(ex.stream, sc.groupWDev, unsafe.Pointer(&sc.allWCPU[0]), total*4); err != nil {
			return err
		}
	}
	if err := ex.ctx.launch(ex.stream, "k_zero",
		cudaGrid1D(m.hidden*C, 256), 1, 1, 256, 1, 1,
		sc.moeOut, m.hidden*C); err != nil {
		return err
	}
	for e := 0; e < m.numExperts; e++ {
		G := sc.counts[e]
		if G == 0 {
			continue
		}
		off := sc.offsets[e]
		idxPtr := sc.groupIdxDev + uintptr(off*4)
		wPtr := sc.groupWDev + uintptr(off*4)
		if err := ex.ctx.launch(ex.stream, "k_gather_cols",
			cudaGrid1D(m.hidden*G, 256), 1, 1, 256, 1, 1,
			xn, idxPtr, sc.groupX, m.hidden, C, G); err != nil {
			return err
		}
		expert := &l.experts[e]
		if err := ex.linear(expert.gateW, sc.groupX, cudaVector{}, sc.groupGate, G); err != nil {
			return err
		}
		if err := ex.linear(expert.upW, sc.groupX, cudaVector{}, sc.groupUp, G); err != nil {
			return err
		}
		switch m.act {
		case "gelu_pytorch_tanh", "gelu_new", "gelu_tanh":
			if err := ex.gelu(sc.groupGate, m.moeInter*G); err != nil {
				return err
			}
		default:
			if err := ex.silu(sc.groupGate, m.moeInter*G); err != nil {
				return err
			}
		}
		if err := ex.mul(sc.groupGate, sc.groupUp, m.moeInter*G); err != nil {
			return err
		}
		if err := ex.linear(expert.downW, sc.groupGate, cudaVector{}, sc.groupOut, G); err != nil {
			return err
		}
		if err := ex.ctx.launch(ex.stream, "k_moe_scatter_add",
			cudaGrid1D(m.hidden*G, 256), 1, 1, 256, 1, 1,
			sc.moeOut, sc.groupOut, idxPtr, wPtr, m.hidden, G, C); err != nil {
			return err
		}
	}
	return nil
}
