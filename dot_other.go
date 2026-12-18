//go:build !amd64

package goformer

const hasAVX2FMA = false

func bf16DotKernel(w []uint16, x []float32) float32 {
	return dotBF16Scalar(w, x)
}
