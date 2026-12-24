package goformer

import "math"

// cpuPrefillChunk is the number of tokens processed together by the CPU
// batched prefill path. Keeping the chunk small bounds scratch memory while
// still reusing every weight row across several tokens.
const cpuPrefillChunk = 8

// cpuPrefillBuffers holds token-major scratch buffers ([C][dim]) for the CPU
// batched prefill path. They are allocated lazily on the first prefill.
type cpuPrefillBuffers struct {
	x, xn, tmp, residual []float32
	q, attn              []float32
	gate, up             []float32
	kTmp, vTmp           []float32
	moe                  moeCPUScratch
}

func (st *runState) ensurePrefill(hidden, inter, qDim, kvDim int) *cpuPrefillBuffers {
	if st.prefill != nil {
		return st.prefill
	}
	C := cpuPrefillChunk
	p := &cpuPrefillBuffers{
		x:        make([]float32, hidden*C),
		xn:       make([]float32, hidden*C),
		tmp:      make([]float32, hidden*C),
		residual: make([]float32, hidden*C),
		q:        make([]float32, qDim*C),
		attn:     make([]float32, qDim*C),
		gate:     make([]float32, inter*C),
		up:       make([]float32, inter*C),
		kTmp:     make([]float32, kvDim*C),
		vTmp:     make([]float32, kvDim*C),
	}
	st.prefill = p
	return p
}

// matmulCPU computes Y = W*X + bias for C tokens laid out token-major
// (X[c*cols+i], Y[c*rows+r]). Each weight row is loaded once and reused for
// all C tokens, which is the main win of batched prefill over token-by-token
// decoding on the CPU.
func matmulCPU(w *tensor, x, bias, y []float32, rows, cols, C int) {
	quant := w.dtype.quantized()
	parallelFor(rows, func(start, end int) {
		var rowF32 []float32
		rowBytes := 0
		if quant {
			rowF32 = getQuantScratch(cols)
			defer putQuantScratch(rowF32)
			rowBytes = w.dtype.rowBytes(cols)
		}
		for r := start; r < end; r++ {
			br := float32(0)
			if bias != nil {
				br = bias[r]
			}
			srcRow := w.rowIndex(r)
			if quant {
				row := w.raw[srcRow*rowBytes : (srcRow+1)*rowBytes]
				if err := dequantizeRow(w.dtype, row, rowF32); err != nil {
					panic(err)
				}
				for c := 0; c < C; c++ {
					xc := x[c*cols : (c+1)*cols]
					y[c*rows+r] = dotF32(rowF32, xc) + br
				}
				continue
			}
			off := srcRow * cols
			for c := 0; c < C; c++ {
				xc := x[c*cols : (c+1)*cols]
				var s float32
				switch w.dtype {
				case dtypeBF16:
					s = dotBF16(w.u16[off:off+cols], xc)
				case dtypeF16:
					s = dotF16(w.u16[off:off+cols], xc)
				default:
					s = dotF32(w.f32[off:off+cols], xc)
				}
				y[c*rows+r] = s + br
			}
		}
	})
}

// rmsNormRows applies RMSNorm independently to each of C token rows of length
// n. in and out may alias.
func rmsNormRows(in, weight, out []float32, C, n int, eps float32, addOne bool) {
	for c := 0; c < C; c++ {
		rmsNorm(in[c*n:(c+1)*n], weight, out[c*n:(c+1)*n], eps, addOne)
	}
}

// rmsNormHeadsRows applies per-head RMSNorm in place to C token rows, each
// containing numHeads heads of headDim elements.
func rmsNormHeadsRows(vec, weight []float32, numHeads, headDim, C int, eps float32, addOne bool) {
	rowLen := numHeads * headDim
	for c := 0; c < C; c++ {
		base := c * rowLen
		rmsNormHeads(vec[base:base+rowLen], weight, numHeads, headDim, eps, addOne)
	}
}

// attentionChunkCPU computes causal (optionally sliding-window) attention for
// C query tokens starting at startPos. q and out are token-major [C][numHeads*
// headDim]; the KV caches already contain the chunk's keys/values.
func attentionChunkCPU(q, out, kCache, vCache []float32, numHeads, numKVHeads, headDim, startPos, C, window int, scale, softcap float32, scores []float32) {
	group := numHeads / numKVHeads
	kvDim := numKVHeads * headDim
	qRow := numHeads * headDim
	for ci := 0; ci < C; ci++ {
		pos := startPos + ci
		start := 0
		if window > 0 && pos-window+1 > 0 {
			start = pos - window + 1
		}
		n := pos - start + 1
		qTok := q[ci*qRow : (ci+1)*qRow]
		outTok := out[ci*qRow : (ci+1)*qRow]
		for h := 0; h < numHeads; h++ {
			kvHead := h / group
			qHead := qTok[h*headDim : (h+1)*headDim]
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
			outHead := outTok[h*headDim : (h+1)*headDim]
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
}
