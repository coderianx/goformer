package goformer

import (
	"math"
)

// moeExpert holds the three projection matrices of one routed expert.
type moeExpert struct {
	gateW, upW, downW *tensor
}

// layerUsesMoE reports whether decoder layer idx uses the sparse MoE block
// according to the Qwen3-MoE configuration rules.
func layerUsesMoE(cfg *modelConfig, idx int) bool {
	if cfg.NumExperts <= 0 {
		return false
	}
	if cfg.ModelType == "minimax_m2" {
		return true
	}
	if cfg.ModelType != "qwen3_moe" {
		return false
	}
	for _, denseIdx := range cfg.MLPOnlyLayers {
		if denseIdx == idx {
			return false
		}
	}
	step := cfg.DecoderSparseStep
	if step <= 0 {
		step = 1
	}
	return (idx+1)%step == 0
}

func sigmoidFloat32(x float32) float32 {
	return float32(1 / (1 + math.Exp(-float64(x))))
}

// moeRoute applies the configured routing rule and writes top-k expert indices
// and normalized (or raw) weights. "sigmoid_bias" mirrors MiniMax-M2: sigmoid
// scores, top-k chosen by score + correction bias, weights normalized over the
// selected experts. Any other value uses Qwen3-MoE's softmax routing.
func moeRoute(logits []float32, numExperts, topK int, routing string, normTopK bool, bias []float32, probs []float32, selIdx []int, selW []float32) {
	if routing != "sigmoid_bias" {
		moeSoftmaxTopK(logits, numExperts, topK, normTopK, probs, selIdx, selW)
		return
	}
	for i := 0; i < numExperts; i++ {
		probs[i] = sigmoidFloat32(logits[i])
	}
	var sum float32
	for k := 0; k < topK; k++ {
		best := -1
		bestV := float32(math.Inf(-1))
		for i := 0; i < numExperts; i++ {
			used := false
			for j := 0; j < k; j++ {
				if selIdx[j] == i {
					used = true
					break
				}
			}
			if used {
				continue
			}
			v := probs[i]
			if i < len(bias) {
				v += bias[i]
			}
			if best < 0 || v > bestV {
				best = i
				bestV = v
			}
		}
		selIdx[k] = best
		selW[k] = probs[best]
		sum += probs[best]
	}
	if sum > 0 {
		inv := float32(1 / sum)
		for k := 0; k < topK; k++ {
			selW[k] *= inv
		}
	}
}

func mustMatrixAny(ws *weightStore, prefixes, suffixes []string, rows, cols int) (*tensor, error) {
	t, name, err := mustWeight(ws, prefixes, suffixes...)
	if err != nil {
		return nil, err
	}
	if err := checkMatrix(t, name, rows, cols); err != nil {
		return nil, err
	}
	return t, nil
}

func optionalVectorAny(ws *weightStore, prefixes, suffixes []string, n int) ([]float32, error) {
	t, name, ok := pickTensor(ws, prefixes, suffixes...)
	if !ok {
		return nil, nil
	}
	if err := checkVector(t, name, n); err != nil {
		return nil, err
	}
	return toFloat32Vec(t, name)
}

// moeSoftmaxTopK computes softmax over logits, selects the topK experts and
// writes their indices and (optionally normalized) weights. Ties are broken by
// the lower expert index. probs must have len >= numExperts.
func moeSoftmaxTopK(logits []float32, numExperts, topK int, normTopK bool, probs []float32, selIdx []int, selW []float32) {
	maxV := float32(math.Inf(-1))
	for i := 0; i < numExperts; i++ {
		if logits[i] > maxV {
			maxV = logits[i]
		}
	}
	var sum float64
	for i := 0; i < numExperts; i++ {
		e := math.Exp(float64(logits[i] - maxV))
		probs[i] = float32(e)
		sum += e
	}
	invSum := float32(1 / sum)
	for i := 0; i < numExperts; i++ {
		probs[i] *= invSum
	}
	var wsum float32
	for k := 0; k < topK; k++ {
		best := -1
		bestV := float32(-1)
		for i := 0; i < numExperts; i++ {
			used := false
			for j := 0; j < k; j++ {
				if selIdx[j] == i {
					used = true
					break
				}
			}
			if used {
				continue
			}
			if best < 0 || probs[i] > bestV {
				best = i
				bestV = probs[i]
			}
		}
		selIdx[k] = best
		selW[k] = probs[best]
		wsum += probs[best]
	}
	if normTopK && wsum > 0 {
		inv := float32(1 / wsum)
		for k := 0; k < topK; k++ {
			selW[k] *= inv
		}
	}
}

// moeCPUScratch holds reusable token-major scratch for CPU MoE batches.
type moeCPUScratch struct {
	maxC, numExperts, topK, moeInter, hidden int

	routerLogits []float32 // [C][numExperts]
	probs        []float32 // [numExperts]
	selIdx       []int     // [topK]
	selW         []float32 // [topK]
	allSel       []int     // [C][topK]
	allW         []float32 // [C][topK]
	counts       []int     // [numExperts]
	offsets      []int     // [numExperts+1]
	cursor       []int     // [numExperts]
	groupIdx     []int32   // [C*topK]
	groupW       []float32 // [C*topK]
	out          []float32 // [C][hidden]
	groupX       []float32 // [C][hidden]
	groupGate    []float32 // [C][moeInter]
	groupUp      []float32 // [C][moeInter]
	groupOut     []float32 // [C][hidden]
}

func (sc *moeCPUScratch) init(maxC, numExperts, topK, moeInter, hidden int) {
	if maxC < 1 {
		maxC = 1
	}
	if len(sc.out) >= maxC*hidden && sc.maxC >= maxC && sc.numExperts == numExperts &&
		sc.topK == topK && sc.moeInter == moeInter && sc.hidden == hidden {
		return
	}
	sc.maxC = maxC
	sc.numExperts = numExperts
	sc.topK = topK
	sc.moeInter = moeInter
	sc.hidden = hidden
	sc.routerLogits = make([]float32, maxC*numExperts)
	sc.probs = make([]float32, numExperts)
	sc.selIdx = make([]int, topK)
	sc.selW = make([]float32, topK)
	sc.allSel = make([]int, maxC*topK)
	sc.allW = make([]float32, maxC*topK)
	sc.counts = make([]int, numExperts)
	sc.offsets = make([]int, numExperts+1)
	sc.cursor = make([]int, numExperts)
	sc.groupIdx = make([]int32, maxC*topK)
	sc.groupW = make([]float32, maxC*topK)
	sc.out = make([]float32, maxC*hidden)
	sc.groupX = make([]float32, maxC*hidden)
	sc.groupGate = make([]float32, maxC*moeInter)
	sc.groupUp = make([]float32, maxC*moeInter)
	sc.groupOut = make([]float32, maxC*hidden)
}

// moeMLPBatchCPU runs the sparse MoE block for C token rows in xn
// (token-major [C][hidden]) and returns the weighted expert sum in a reusable
// scratch buffer ([C][hidden]). Routing is identical to transformers'
// Qwen3MoeTopKRouter + Qwen3MoeExperts.
func (m *denseModel) moeMLPBatchCPU(xn []float32, C int, l *denseLayer, sc *moeCPUScratch) []float32 {
	hidden := m.hidden
	numExperts := m.numExperts
	topK := m.topK
	moeInter := m.moeInter
	sc.init(C, numExperts, topK, moeInter, hidden)

	if C == 1 {
		l.routerW.matvec(xn[:hidden], sc.routerLogits[:numExperts])
	} else {
		matmulCPU(l.routerW, xn[:C*hidden], nil, sc.routerLogits, numExperts, hidden, C)
	}
	for c := 0; c < C; c++ {
		logits := sc.routerLogits[c*numExperts : (c+1)*numExperts]
		moeRoute(logits, numExperts, topK, m.moeRouting, m.normTopKProb, l.routerBias, sc.probs, sc.selIdx, sc.selW)
		copy(sc.allSel[c*topK:(c+1)*topK], sc.selIdx)
		copy(sc.allW[c*topK:(c+1)*topK], sc.selW)
	}

	for i := range sc.counts {
		sc.counts[i] = 0
	}
	for _, e := range sc.allSel[:C*topK] {
		sc.counts[e]++
	}
	total := 0
	for e := 0; e < numExperts; e++ {
		sc.offsets[e] = total
		sc.cursor[e] = total
		total += sc.counts[e]
	}
	sc.offsets[numExperts] = total
	for c := 0; c < C; c++ {
		for k := 0; k < topK; k++ {
			e := sc.allSel[c*topK+k]
			pos := sc.cursor[e]
			sc.cursor[e]++
			sc.groupIdx[pos] = int32(c)
			sc.groupW[pos] = sc.allW[c*topK+k]
		}
	}

	out := sc.out[:C*hidden]
	for i := range out {
		out[i] = 0
	}
	for e := 0; e < numExperts; e++ {
		G := sc.counts[e]
		if G == 0 {
			continue
		}
		off := sc.offsets[e]
		for g := 0; g < G; g++ {
			tok := int(sc.groupIdx[off+g])
			copy(sc.groupX[g*hidden:(g+1)*hidden], xn[tok*hidden:(tok+1)*hidden])
		}
		expert := &l.experts[e]
		matmulCPU(expert.gateW, sc.groupX[:G*hidden], nil, sc.groupGate, moeInter, hidden, G)
		matmulCPU(expert.upW, sc.groupX[:G*hidden], nil, sc.groupUp, moeInter, hidden, G)
		applyActivation(sc.groupGate[:G*moeInter], m.act)
		mulInPlace(sc.groupGate[:G*moeInter], sc.groupGate[:G*moeInter], sc.groupUp[:G*moeInter])
		matmulCPU(expert.downW, sc.groupGate[:G*moeInter], nil, sc.groupOut, hidden, moeInter, G)
		for g := 0; g < G; g++ {
			tok := int(sc.groupIdx[off+g])
			w := sc.groupW[off+g]
			addScaledInPlace(out[tok*hidden:(tok+1)*hidden], sc.groupOut[g*hidden:(g+1)*hidden], w)
		}
	}
	return out
}
