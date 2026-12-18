package goformer

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestDotBF16MatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 896, 1024, 4864} {
		for trial := 0; trial < 5; trial++ {
			w := make([]uint16, n)
			x := make([]float32, n)
			for i := range w {
				// Random finite bf16 values in roughly [-4, 4].
				exp := uint16(125 + rng.IntN(10))
				mant := uint16(rng.IntN(128))
				sign := uint16(rng.IntN(2)) << 15
				w[i] = sign | exp<<7 | mant
				x[i] = float32(rng.NormFloat64() * 0.5)
			}
			want := dotBF16Scalar(w, x)
			got := dotBF16(w, x)
			if math.IsNaN(float64(got)) || math.Abs(float64(got-want)) > 1e-3*(1+math.Abs(float64(want))) {
				t.Fatalf("n=%d trial=%d: got %v, want %v", n, trial, got, want)
			}
		}
	}
}

func TestDotF32AndF16(t *testing.T) {
	if got := dotF32([]float32{1, 2, 3, 4, 5}, []float32{2, 3, 4, 5, 6}); got != 70 {
		t.Errorf("dotF32 = %v, want 70", got)
	}
	// f16: 1.0, 2.0, -4.0 times 2, 3, 0.5 -> 2 + 6 - 2 = 6
	got := dotF16([]uint16{0x3C00, 0x4000, 0xC400}, []float32{2, 3, 0.5})
	if got != 6 {
		t.Errorf("dotF16 = %v, want 6", got)
	}
}

func TestSoftmaxAndNorms(t *testing.T) {
	x := []float32{1, 2, 3}
	softmaxInPlace(x)
	sum := x[0] + x[1] + x[2]
	if math.Abs(float64(sum)-1) > 1e-5 || !(x[2] > x[1] && x[1] > x[0]) {
		t.Errorf("softmax = %v", x)
	}
	// RMSNorm without weights.
	in := []float32{3, 4}
	out := make([]float32, 2)
	rmsNorm(in, nil, out, 0, false)
	// rms = sqrt((9+16)/2) = sqrt(12.5)
	rms := float32(math.Sqrt(12.5))
	if math.Abs(float64(out[0]-3/rms)) > 1e-6 || math.Abs(float64(out[1]-4/rms)) > 1e-6 {
		t.Errorf("rmsNorm = %v", out)
	}
	// Gemma-style addOne weights: multiply by (1+w).
	rmsNorm(in, []float32{1, 0}, out, 0, true)
	if math.Abs(float64(out[0]-6/rms)) > 1e-5 || math.Abs(float64(out[1]-4/rms)) > 1e-6 {
		t.Errorf("rmsNorm addOne = %v", out)
	}
	// Activations.
	a := []float32{0, 1, -1}
	geluTanhInPlace(a)
	if a[0] != 0 || a[1] <= 0 || a[2] >= 0 {
		t.Errorf("geluTanh = %v", a)
	}
	b := []float32{0, 1, -1}
	siluInPlace(b)
	if b[0] != 0 || !(b[1] > 0 && b[1] < 1) || !(b[2] < 0 && b[2] > -1) {
		t.Errorf("silu = %v", b)
	}
}
