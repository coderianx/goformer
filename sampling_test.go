package goformer

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestArgmaxAndRepetitionPenalty(t *testing.T) {
	if got := argmaxFloat32([]float32{1, 3, 3, 2}); got != 1 {
		t.Errorf("argmax tie = %d, want lowest index 1", got)
	}
	logits := []float32{2, -2, 1, 0}
	applyRepetitionPenalty(logits, map[int]struct{}{0: {}, 1: {}, 2: {}, 0x7fffffff: {}}, 1.5)
	want := []float32{2.0 / 1.5, -3.0, 1.0 / 1.5, 0}
	for i := range want {
		if math.Abs(float64(logits[i]-want[i])) > 1e-6 {
			t.Errorf("penalized logits[%d] = %v, want %v", i, logits[i], want[i])
		}
	}
}

func TestSampleNextTokenTopKTopP(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	sc := &sampleScratch{}

	// top_k=1 must always pick the most likely token.
	s := genSettings{temperature: 1, topP: 1, topK: 1, doSample: true}
	for i := 0; i < 20; i++ {
		logits := []float32{0.1, 5.0, 2.0, 4.9}
		if got := sampleNextToken(logits, s, rng, sc); got != 1 {
			t.Fatalf("top_k=1 picked %d, want 1", got)
		}
	}
	// top_k=2 never picks tokens outside the top 2.
	s = genSettings{temperature: 1, topP: 1, topK: 2, doSample: true}
	for i := 0; i < 50; i++ {
		logits := []float32{0.0, 5.0, 2.0, 4.0}
		if got := sampleNextToken(logits, s, rng, sc); got != 1 && got != 3 {
			t.Fatalf("top_k=2 picked %d", got)
		}
	}
	// Very low temperature approaches greedy.
	s = genSettings{temperature: 0.01, topP: 1, topK: 0, doSample: true}
	for i := 0; i < 20; i++ {
		logits := []float32{2.0, 2.1, 1.0}
		if got := sampleNextToken(logits, s, rng, sc); got != 1 {
			t.Fatalf("low temperature picked %d, want 1", got)
		}
	}
	// top_p keeps only the dominant token when its mass already exceeds p.
	s = genSettings{temperature: 1, topP: 0.5, topK: 0, doSample: true}
	for i := 0; i < 20; i++ {
		logits := []float32{0, 0, 10, -5}
		if got := sampleNextToken(logits, s, rng, sc); got != 2 {
			t.Fatalf("top_p=0.5 picked %d, want 2", got)
		}
	}
	// top_p=0.9 with logits [0, ln(3)] should keep both tokens.
	// (softmax mass: 0.25 and 0.75; cumulative 0.75 <= 0.1 is false, both stay)
	s = genSettings{temperature: 1, topP: 0.9, topK: 0, doSample: true}
	seenHigh := false
	for i := 0; i < 200; i++ {
		logits := []float32{0, float32(math.Log(3))}
		if got := sampleNextToken(logits, s, rng, sc); got == 1 {
			seenHigh = true
		}
	}
	if !seenHigh {
		t.Error("top_p dropped the second token when it should have been kept")
	}
}

func TestSamplingDistributionAndDeterminism(t *testing.T) {
	sc := &sampleScratch{}
	s := genSettings{temperature: 1, topP: 1, topK: 0, doSample: true}
	rng := rand.New(rand.NewPCG(10, 20))
	counts := make([]int, 2)
	const draws = 4000
	for i := 0; i < draws; i++ {
		logits := []float32{0, 0}
		counts[sampleNextToken(logits, s, rng, sc)]++
	}
	if counts[0] < draws/2-200 || counts[0] > draws/2+200 {
		t.Errorf("uniform sampling distribution looks wrong: %v", counts)
	}

	// Same seed gives identical draws.
	run := func(seed int64) []int {
		r := rand.New(rand.NewPCG(uint64(seed), uint64(seed)^0x9e3779b97f4a7c15))
		out := make([]int, 16)
		for i := range out {
			logits := []float32{0, float32(math.Log(3))}
			out[i] = sampleNextToken(logits, s, r, sc)
		}
		return out
	}
	a := run(7)
	b := run(7)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("same seed produced different draws: %v vs %v", a, b)
		}
	}
}

func TestResolveGenSettings(t *testing.T) {
	m := &CausalLM{gen: genDefaults{
		doSample: true, temperature: 0.7, topP: 0.8, topK: 20,
		repetitionPenalty: 1.1, maxNewTokens: 50, eosIDs: []int{1, 2},
	}}
	got := m.resolveGenSettings(&generateParams{})
	if !got.doSample || got.temperature != 0.7 || got.topP != 0.8 || got.topK != 20 ||
		got.repetitionPenalty != 1.1 || got.maxNewTokens != 50 || !equalInts(got.eosIDs, []int{1, 2}) {
		t.Fatalf("defaults not copied: %+v", got)
	}
	params := &generateParams{}
	for _, o := range []GenerateOption{
		WithDoSample(false), WithTemperature(0.2), WithTopP(0.5), WithTopK(5),
		WithRepetitionPenalty(1.3), WithMaxNewTokens(9),
	} {
		o(params)
	}
	got = m.resolveGenSettings(params)
	if got.doSample || got.temperature != 0.2 || got.topP != 0.5 || got.topK != 5 ||
		got.repetitionPenalty != 1.3 || got.maxNewTokens != 9 {
		t.Fatalf("options not applied: %+v", got)
	}
	// The original defaults must not be mutated.
	if m.gen.temperature != 0.7 || m.gen.maxNewTokens != 50 {
		t.Fatalf("resolveGenSettings mutated model defaults: %+v", m.gen)
	}
}
