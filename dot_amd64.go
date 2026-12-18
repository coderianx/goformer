//go:build amd64

package goformer

import "golang.org/x/sys/cpu"

var hasAVX2FMA = cpu.X86.HasAVX2 && cpu.X86.HasFMA

// dotBF16AVX2 is implemented in dot_amd64.s. It computes the dot product of w
// (bf16 values stored as uint16) and x using AVX2 + FMA instructions. The
// caller must ensure len(x) >= len(w).
//
//go:noescape
func dotBF16AVX2(w []uint16, x []float32) float32

func bf16DotKernel(w []uint16, x []float32) float32 {
	if hasAVX2FMA && len(w) > 0 && len(x) >= len(w) {
		return dotBF16AVX2(w, x)
	}
	return dotBF16Scalar(w, x)
}
