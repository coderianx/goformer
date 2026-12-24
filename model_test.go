package goformer

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func modelLogits(t *testing.T, m *CausalLM, ids []int) []float32 {
	t.Helper()
	st, err := m.model.newRunState(len(ids) + 1)
	if err != nil {
		t.Fatal(err)
	}
	defer st.close()
	if err := m.model.forwardTokens(ids, 0, st); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, m.model.vocabSize())
	if err := m.model.logits(st, out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestSyntheticModels(t *testing.T) {
	families := []string{"qwen2", "llama", "qwen3", "qwen3_moe", "nanbeige", "minimax_m2", "muse_glimmer", "mistral", "phi3", "gemma2", "gemma3cg", "olmo2", "granite", "smollm3"}
	for _, family := range families {
		t.Run(family, func(t *testing.T) {
			dir := writeSyntheticModelDir(t, family, "F32")
			tok, err := LoadTokenizer(dir)
			if err != nil {
				t.Fatalf("LoadTokenizer: %v", err)
			}
			m, err := LoadModel(dir)
			if err != nil {
				t.Fatalf("LoadModel: %v", err)
			}
			defer m.Close()
			if m.ModelType() != map[string]string{"gemma3cg": "gemma3"}[family] && m.ModelType() != family {
				t.Fatalf("ModelType() = %q, want %q", m.ModelType(), family)
			}
			if m.VocabSize() != synthVocab {
				t.Fatalf("VocabSize() = %d, want %d", m.VocabSize(), synthVocab)
			}
			if m.MaxPosition() != synthMaxPos {
				t.Fatalf("MaxPosition() = %d, want %d", m.MaxPosition(), synthMaxPos)
			}

			msgs := []Message{
				{Role: "user", Content: "hello world"},
				{Role: "assistant", Content: "hi"},
				{Role: "user", Content: "how are you?"},
			}
			prompt, err := tok.ApplyChatTemplate(msgs, WithAddGenerationPrompt(true))
			if err != nil {
				t.Fatalf("ApplyChatTemplate: %v", err)
			}
			if len(prompt) == 0 {
				t.Fatal("empty prompt")
			}

			out, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("Generate: %v", err)
			}
			gen := out[len(prompt):]
			if len(gen) < 1 || len(gen) > 6 {
				t.Fatalf("generated %d tokens, want 1..6", len(gen))
			}
			if !reflect.DeepEqual(out[:len(prompt)], prompt) {
				t.Fatal("Generate output does not start with the prompt tokens")
			}
			for _, id := range gen {
				if id < 0 || id >= synthVocab {
					t.Fatalf("generated invalid token id %d", id)
				}
			}
			// Greedy generation must be deterministic.
			out2, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(out, out2) {
				t.Fatalf("greedy generation is not deterministic:\n%v\n%v", out, out2)
			}
			// The default generation config (do_sample=false) must match explicit greedy.
			out3, err := m.Generate(prompt, WithMaxNewTokens(6))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(out, out3) {
				t.Fatalf("default settings differ from greedy:\n%v\n%v", out, out3)
			}

			// Greedy Chat and streamed sampled Chat.
			answerGreedy, err := m.Chat(tok, msgs, WithMaxNewTokens(6), WithDoSample(false))
			if err != nil {
				t.Fatalf("Chat greedy: %v", err)
			}
			if want := tok.Decode(out[len(prompt):], WithSkipSpecialTokens(true)); answerGreedy != want {
				t.Fatalf("Chat(greedy) = %q, want decoded generated tokens %q", answerGreedy, want)
			}
			var streamed strings.Builder
			answer, err := m.Chat(tok, msgs,
				WithMaxNewTokens(6),
				WithDoSample(true),
				WithSeed(42),
				WithStream(func(s string) bool { streamed.WriteString(s); return true }),
			)
			if err != nil {
				t.Fatalf("Chat sampled: %v", err)
			}
			if answer != streamed.String() {
				t.Fatalf("stream output %q differs from Chat result %q", streamed.String(), answer)
			}
			answer2, err := m.Chat(tok, msgs, WithMaxNewTokens(6), WithDoSample(true), WithSeed(42))
			if err != nil {
				t.Fatal(err)
			}
			if answer2 != answer {
				t.Fatalf("sampling with the same seed differs: %q vs %q", answer2, answer)
			}
			// The generate callback sees exactly the generated tokens.
			var seen []int
			out4, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false),
				WithOnToken(func(id int) bool { seen = append(seen, id); return true }))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(seen, out4[len(prompt):]) {
				t.Fatalf("onToken saw %v, generated %v", seen, out4[len(prompt):])
			}
			// Early stop from callback.
			count := 0
			out5, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false),
				WithOnToken(func(id int) bool { count++; return count < 2 }))
			if err != nil {
				t.Fatal(err)
			}
			// If the model chose EOS earlier, the full greedy run is shorter than 2.
			wantEarly := 2
			if len(out)-len(prompt) < wantEarly {
				wantEarly = len(out) - len(prompt)
			}
			if len(out5) != len(prompt)+wantEarly {
				t.Fatalf("early stop generated %d tokens, want %d", len(out5)-len(prompt), wantEarly)
			}

			// Sliding-window attention is exercised by a prompt longer than window=4.
			longPrompt := tok.Encode("the quick brown fox jumps over the lazy dog and keeps running", WithAddSpecialTokens(false))
			longOut, err := m.Generate(longPrompt, WithMaxNewTokens(3), WithDoSample(false))
			if err != nil {
				t.Fatalf("long Generate: %v", err)
			}
			if len(longOut) != len(longPrompt)+3 && len(longOut) < len(longPrompt)+1 {
				t.Fatalf("unexpected long Generate length %d", len(longOut))
			}

			// Closing releases resources and prevents further generation.
			if err := m.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			if _, err := m.Generate(prompt, WithMaxNewTokens(1)); err == nil {
				t.Fatal("Generate after Close succeeded, want error")
			}
			if _, err := m.Chat(tok, msgs, WithMaxNewTokens(1)); err == nil {
				t.Fatal("Chat after Close succeeded, want error")
			}
		})
	}
}

func TestBF16MatchesF32(t *testing.T) {
	dirF32 := writeSyntheticModelDir(t, "qwen2", "F32")
	dirBF16 := writeSyntheticModelDir(t, "qwen2", "BF16")
	m32, err := LoadModel(dirF32)
	if err != nil {
		t.Fatal(err)
	}
	defer m32.Close()
	m16, err := LoadModel(dirBF16)
	if err != nil {
		t.Fatal(err)
	}
	defer m16.Close()
	ids := []int{72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100}
	l32 := modelLogits(t, m32, ids)
	l16 := modelLogits(t, m16, ids)
	if len(l32) != len(l16) {
		t.Fatalf("logit length mismatch: %d vs %d", len(l32), len(l16))
	}
	var maxDiff float64
	var maxAbs float64
	for i := range l32 {
		d := math.Abs(float64(l32[i] - l16[i]))
		if d > maxDiff {
			maxDiff = d
		}
		if a := math.Abs(float64(l32[i])); a > maxAbs {
			maxAbs = a
		}
	}
	if maxDiff > 0.02*(1+maxAbs) {
		t.Fatalf("bf16 logits differ too much from f32: max diff %v (max abs %v)", maxDiff, maxAbs)
	}
}

func TestGenerateValidation(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := m.Generate(nil); err == nil {
		t.Error("Generate(nil) succeeded, want error")
	}
	if _, err := m.Generate([]int{0, -1}); err == nil {
		t.Error("negative token id accepted")
	}
	if _, err := m.Generate([]int{0, synthVocab}); err == nil {
		t.Error("out-of-range token id accepted")
	}
	if _, err := m.Generate([]int{1}, WithMaxNewTokens(0)); err == nil {
		t.Error("MaxNewTokens(0) accepted")
	}
	long := make([]int, synthMaxPos+1)
	for i := range long {
		long[i] = 65
	}
	if _, err := m.Generate(long, WithMaxNewTokens(1)); err == nil {
		t.Error("prompt longer than max positions accepted")
	}
	// max_new_tokens is clamped so the total sequence fits in max positions.
	out, err := m.Generate(long[:synthMaxPos-2], WithMaxNewTokens(10), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	if len(out) > synthMaxPos {
		t.Fatalf("output length %d exceeds max positions %d", len(out), synthMaxPos)
	}
	var nilModel *CausalLM
	if _, err := nilModel.Generate([]int{1}); err == nil {
		t.Error("nil model Generate succeeded")
	}
	if nilModel.ModelType() != "" || nilModel.VocabSize() != 0 || nilModel.MaxPosition() != 0 {
		t.Error("nil model metadata methods returned non-zero values")
	}
	if err := nilModel.Close(); err != nil {
		t.Errorf("nil Close: %v", err)
	}
}

func TestRunStateCacheGrowth(t *testing.T) {
	const layers, kvDim, limit = 2, 4, 700
	st := newBaseRunState(limit, 8, 16, 8, kvDim, layers)
	if st.cacheLimit != limit || st.cacheLen != 256 {
		t.Fatalf("initial cache: len=%d limit=%d, want 256/%d", st.cacheLen, st.cacheLimit, limit)
	}
	// Fill sentinel data in the first 256 positions.
	for l := 0; l < layers; l++ {
		for i := 0; i < 256*kvDim; i++ {
			st.kCache[l][i] = float32(l*100000 + i)
			st.vCache[l][i] = float32(-(l*100000 + i))
		}
	}
	for i := 0; i < 256; i++ {
		st.scores[i] = float32(i)
	}
	st.ensureKV(256) // grows to 512
	if st.cacheLen != 512 || len(st.kCache[0]) != 512*kvDim || len(st.scores) != 512 {
		t.Fatalf("after first growth: len=%d k=%d scores=%d", st.cacheLen, len(st.kCache[0]), len(st.scores))
	}
	st.ensureKV(600) // grows to limit
	if st.cacheLen != limit || len(st.kCache[1]) != limit*kvDim {
		t.Fatalf("after second growth: len=%d k=%d", st.cacheLen, len(st.kCache[1]))
	}
	for l := 0; l < layers; l++ {
		for i := 0; i < 256*kvDim; i++ {
			want := float32(l*100000 + i)
			if st.kCache[l][i] != want || st.vCache[l][i] != -want {
				t.Fatalf("layer %d index %d corrupted after growth: k=%v v=%v", l, i, st.kCache[l][i], st.vCache[l][i])
			}
			if st.kCache[l][256*kvDim+i] != 0 {
				t.Fatalf("new cache region is not zero-initialized")
			}
		}
	}
	for i := 0; i < 256; i++ {
		if st.scores[i] != float32(i) {
			t.Fatalf("scores[%d] corrupted after growth: %v", i, st.scores[i])
		}
	}
	st.ensureKV(699) // already large enough; must be a no-op
	if st.cacheLen != limit {
		t.Fatalf("ensureKV shrank or grew past limit: %d", st.cacheLen)
	}
}

func TestConcurrentGenerate(t *testing.T) {
	dir := writeSyntheticModelDir(t, "llama", "BF16")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	msgs := []Message{{Role: "user", Content: "hello"}}
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.ApplyChatTemplate(msgs, WithAddGenerationPrompt(true))
	if err != nil {
		t.Fatal(err)
	}
	want, err := m.Generate(prompt, WithMaxNewTokens(5), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	const workers = 4
	errs := make(chan error, workers)
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got, err := m.Generate(prompt, WithMaxNewTokens(5), WithDoSample(false))
			if err != nil {
				errs <- err
				return
			}
			if !reflect.DeepEqual(got, want) {
				errs <- fmt.Errorf("worker %d: got %v, want %v", i, got, want)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	// Streaming chats running concurrently must not interfere with each other.
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var streamed strings.Builder
			ans, err := m.Chat(tok, msgs, WithMaxNewTokens(4), WithDoSample(true), WithSeed(99), WithStream(func(s string) bool { streamed.WriteString(s); return true }))
			if err != nil {
				errs <- err
				return
			}
			if ans != streamed.String() {
				errs <- fmt.Errorf("stream mismatch %q vs %q", ans, streamed.String())
			}
		}()
	}
	wg.Wait()
}

func TestPrefillMatchesSequential(t *testing.T) {
	for _, family := range []string{"qwen2", "llama", "qwen3", "mistral", "phi3", "gemma2", "gemma3cg"} {
		t.Run(family, func(t *testing.T) {
			dir := writeSyntheticModelDir(t, family, "F32")
			m, err := LoadModel(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			// Length 21 exercises multiple prefill chunks and a partial tail;
			// then one more token exercises KV cache reuse after prefill.
			ids := []int{5, 10, 65, 70, 72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 33, 40, 41, 42, 43, 44}
			if family == "phi3" {
				// Keep the sequence at/below the synthetic LongRoPE switch point
				// (16) so batched prefill and sequential decode use the same
				// RoPE frequencies; crossing behavior is tested separately.
				ids = ids[:9]
			}
			batchLogits := modelLogits(t, m, ids)
			batchNext := modelLogits(t, m, append(append([]int{}, ids...), 45))

			st, err := m.model.newRunState(len(ids) + 2)
			if err != nil {
				t.Fatal(err)
			}
			defer st.close()
			for pos, id := range ids {
				if err := m.model.forwardToken(id, pos, st); err != nil {
					t.Fatal(err)
				}
			}
			seqLogits := make([]float32, m.model.vocabSize())
			if err := m.model.logits(st, seqLogits); err != nil {
				t.Fatal(err)
			}
			diff, at := maxAbsDiff(batchLogits, seqLogits)
			if diff > 1e-4 {
				t.Fatalf("prefill logits differ from sequential decode: max diff %v at %d", diff, at)
			}
			// Continue decoding one token from the batch-prefilled state.
			if err := m.model.forwardToken(45, len(ids), st); err != nil {
				t.Fatal(err)
			}
			nextLogits := make([]float32, m.model.vocabSize())
			if err := m.model.logits(st, nextLogits); err != nil {
				t.Fatal(err)
			}
			diff, at = maxAbsDiff(batchNext, nextLogits)
			if diff > 2e-4 {
				t.Fatalf("post-prefill decode logits differ: max diff %v at %d", diff, at)
			}
		})
	}
}

// TestPhi3LongRoPEBoundary verifies that generation switches from LongRoPE
// short factors to long factors when the sequence crosses
// original_max_position_embeddings (16 in the synthetic phi3 fixture). The
// expected tokens come from recomputing the full sequence at every step (the
// same semantics as Phi3ForCausalLM's cache invalidation in transformers).
func TestPhi3LongRoPEBoundary(t *testing.T) {
	dir := writeSyntheticModelDir(t, "phi3", "F32")
	cpu, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()

	prompt := []int{5, 10, 65, 70, 72, 101, 108, 108, 111} // 9 tokens, below switch point 16
	const steps = 14                                       // final sequence length 23 > 16
	seq := append([]int(nil), prompt...)
	want := make([]int, 0, steps)
	for i := 0; i < steps; i++ {
		logits := modelLogits(t, cpu, seq)
		tok := argmaxFloat32(logits)
		want = append(want, tok)
		seq = append(seq, tok)
	}

	devices := []string{"cpu"}
	if len(AvailableDevices()) > 0 {
		devices = append(devices, "cuda")
	}
	for _, dev := range devices {
		m := cpu
		if dev == "cuda" {
			m, err = LoadModel(dir, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load cuda model: %v", err)
			}
		}
		out, err := m.Generate(prompt, WithMaxNewTokens(steps), WithDoSample(false), WithRepetitionPenalty(1.0))
		if dev == "cuda" {
			m.Close()
		}
		if err != nil {
			t.Fatalf("%s Generate: %v", dev, err)
		}
		got := out[len(prompt):]
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("%s LongRoPE boundary generation mismatch:\n got %v\nwant %v", dev, got, want)
		}
	}
}
