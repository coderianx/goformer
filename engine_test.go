package goformer

import (
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestEngineOptionsAndClose(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, tc := range []struct {
		name string
		opts []EngineOption
	}{
		{"batch", []EngineOption{WithMaxBatchSize(0)}},
		{"page", []EngineOption{WithKVPageSize(0)}},
		{"blocks", []EngineOption{WithMaxKVBlocks(0)}},
	} {
		if _, err := m.NewEngine(tc.opts...); err == nil {
			t.Errorf("%s: NewEngine accepted invalid option", tc.name)
		}
	}
	eng, err := m.NewEngine(WithMaxBatchSize(2), WithKVPageSize(8), WithMaxKVBlocks(16))
	if err != nil {
		t.Fatal(err)
	}
	st := eng.Stats()
	if st.MaxBatch != 2 || st.PageSize != 8 || st.MaxKVBlocks != 16 || st.FreeKVBlocks != 16 || st.ActiveRequests != 0 || st.PendingRequests != 0 {
		t.Fatalf("unexpected initial stats: %+v", st)
	}
	if _, err := eng.Generate(nil); err == nil {
		t.Error("Generate(nil) succeeded")
	}
	if _, err := eng.Generate([]int{0}, WithMaxNewTokens(0)); err == nil {
		t.Error("maxNewTokens=0 succeeded")
	}
	if _, err := eng.Generate([]int{-1}); err == nil {
		t.Error("invalid token succeeded")
	}
	if _, err := eng.GenerateBatch(nil); err == nil {
		t.Error("empty batch succeeded")
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := eng.Generate([]int{0}, WithMaxNewTokens(1)); err == nil {
		t.Error("Generate after Close succeeded")
	}
	if _, err := eng.Chat(nil, nil); err == nil {
		t.Error("Chat after Close succeeded")
	}
}

func TestEngineMatchesGenerateCPU(t *testing.T) {
	families := []string{"qwen2", "llama", "qwen3", "qwen3_moe", "nanbeige", "minimax_m2", "muse_glimmer", "mistral", "phi3", "gemma2", "gemma3cg", "olmo2", "granite", "smollm3"}
	for _, family := range families {
		t.Run(family, func(t *testing.T) {
			dir := writeSyntheticModelDir(t, family, "F32")
			m, err := LoadModel(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			tok, err := LoadTokenizer(dir)
			if err != nil {
				t.Fatal(err)
			}
			prompt := tok.Encode("the quick brown fox jumps over the lazy dog", WithAddSpecialTokens(false))
			// Long enough to span more than one prefill chunk and the
			// synthetic sliding window.
			out, err := m.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("Generate: %v", err)
			}
			eng, err := m.NewEngine(WithMaxBatchSize(4), WithKVPageSize(4), WithMaxKVBlocks(64))
			if err != nil {
				t.Fatalf("NewEngine: %v", err)
			}
			got, err := eng.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("Engine.Generate: %v", err)
			}
			if !reflect.DeepEqual(got, out) {
				t.Fatalf("Engine output differs from Generate:\nengine=%v\nwant  =%v", got, out)
			}
			st := eng.Stats()
			if st.FreeKVBlocks != st.MaxKVBlocks || st.ActiveRequests != 0 || st.PendingRequests != 0 {
				t.Fatalf("KV pages not released after generation: %+v", st)
			}
			if err := eng.Close(); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestEngineLongRoPEBoundary(t *testing.T) {
	dir := writeSyntheticModelDir(t, "phi3", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	// Synthetic Phi-3 switches LongRoPE at original_max_position_embeddings=16.
	prompt := []int{72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100}
	want, err := m.Generate(prompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if len(want) != len(prompt)+15 {
		t.Fatalf("test setup: generated %d tokens, want 15", len(want)-len(prompt))
	}
	eng, err := m.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	got, err := eng.Generate(prompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("LongRoPE rebuild output differs:\nengine=%v\nwant  =%v", got, want)
	}
	// Also verify batching across the LongRoPE boundary with a second sequence
	// that remains on the short (original context) RoPE path: with a 2-token
	// prompt and 15 new tokens, its last processed position is 15 < 16.
	shortPrompt := []int{72, 101}
	shortWant, err := m.Generate(shortPrompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	batch, err := eng.GenerateBatch([][]int{prompt, shortPrompt}, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(batch[0], want) {
		t.Fatalf("batched LongRoPE output differs:\nengine=%v\nwant  =%v", batch[0], want)
	}
	if !reflect.DeepEqual(batch[1], shortWant) {
		t.Fatalf("batched short-context output differs:\nengine=%v\nwant  =%v", batch[1], shortWant)
	}
	// A prompt already longer than the original context uses long-context
	// frequencies for every prompt token right from prefill.
	longPrompt := []int{72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 32, 108, 101, 116, 115, 32, 103, 111, 33}
	longWant, err := m.Generate(longPrompt, WithMaxNewTokens(3), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	longGot, err := eng.Generate(longPrompt, WithMaxNewTokens(3), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(longGot, longWant) {
		t.Fatalf("long-prompt LongRoPE output differs:\nengine=%v\nwant  =%v", longGot, longWant)
	}
}

func TestEngineBatchConcurrentAndChat(t *testing.T) {
	dir := writeSyntheticModelDir(t, "granite", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	eng, err := m.NewEngine(WithMaxBatchSize(4), WithKVPageSize(4), WithMaxKVBlocks(128))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	prompts := [][]int{
		tok.Encode("hello world", WithAddSpecialTokens(false)),
		tok.Encode("the quick brown fox", WithAddSpecialTokens(false)),
		tok.Encode("a b c d e f g", WithAddSpecialTokens(false)),
		tok.Encode("goformer engine test", WithAddSpecialTokens(false)),
	}
	wants := make([][]int, len(prompts))
	for i, p := range prompts {
		wants[i], err = m.Generate(p, WithMaxNewTokens(10), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatal(err)
		}
	}
	got, err := eng.GenerateBatch(prompts, WithMaxNewTokens(10), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	for i := range prompts {
		if !reflect.DeepEqual(got[i], wants[i]) {
			t.Fatalf("batch[%d] differs:\nengine=%v\nwant  =%v", i, got[i], wants[i])
		}
	}

	// Concurrent Generate calls are batched by the same scheduler and must
	// produce the same results as serial calls.
	var wg sync.WaitGroup
	results := make([][]int, len(prompts))
	errs := make([]error, len(prompts))
	for i := range prompts {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			var seen []int
			results[i], errs[i] = eng.Generate(prompts[i], WithMaxNewTokens(10), WithDoSample(false), WithRepetitionPenalty(1.0),
				WithOnToken(func(id int) bool { seen = append(seen, id); return true }))
			if errs[i] == nil && !reflect.DeepEqual(seen, results[i][len(prompts[i]):]) {
				t.Errorf("onToken mismatch for %d", i)
			}
		}(i)
	}
	wg.Wait()
	for i := range prompts {
		if errs[i] != nil {
			t.Fatalf("concurrent Generate[%d]: %v", i, errs[i])
		}
		if !reflect.DeepEqual(results[i], wants[i]) {
			t.Fatalf("concurrent[%d] differs:\nengine=%v\nwant  =%v", i, results[i], wants[i])
		}
	}

	// Chat streaming through the Engine matches CausalLM.Chat when using the
	// same seed (each request owns its RNG).
	msgs := []Message{{Role: "user", Content: "hello world"}}
	var streamed strings.Builder
	gotChat, err := eng.Chat(tok, msgs, WithMaxNewTokens(8), WithDoSample(true), WithSeed(123),
		WithStream(func(s string) bool { streamed.WriteString(s); return true }))
	if err != nil {
		t.Fatalf("Engine.Chat: %v", err)
	}
	if gotChat != streamed.String() {
		t.Fatalf("Engine stream %q differs from Chat %q", streamed.String(), gotChat)
	}
	wantChat, err := m.Chat(tok, msgs, WithMaxNewTokens(8), WithDoSample(true), WithSeed(123))
	if err != nil {
		t.Fatal(err)
	}
	if gotChat != wantChat {
		t.Fatalf("Engine.Chat = %q, want %q", gotChat, wantChat)
	}

	// Early-stop callbacks work in the Engine too.
	count := 0
	early, err := eng.Generate(prompts[0], WithMaxNewTokens(10), WithDoSample(false),
		WithOnToken(func(id int) bool { count++; return count < 2 }))
	if err != nil {
		t.Fatal(err)
	}
	if len(early) != len(prompts[0])+2 {
		t.Fatalf("early stop generated %d tokens, want 2", len(early)-len(prompts[0]))
	}
}

func TestEngineKVExhaustionAndReuse(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	// Two pages of 4 tokens = 8 positions total.
	eng, err := m.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(2))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()

	// A 9-token prompt needs 3 pages and cannot fit.
	if _, err := eng.Generate(make([]int, 9), WithMaxNewTokens(1)); err == nil || !strings.Contains(err.Error(), "KV cache exhausted") {
		t.Fatalf("oversized prompt error = %v, want KV cache exhausted", err)
	}
	if st := eng.Stats(); st.FreeKVBlocks != 2 {
		t.Fatalf("free blocks after prompt rejection = %d, want 2", st.FreeKVBlocks)
	}
	// Repeated sequential requests reuse the same two physical pages.
	prompt := []int{72, 101, 108, 108, 111}
	for i := 0; i < 4; i++ {
		out, err := eng.Generate(prompt, WithMaxNewTokens(2), WithDoSample(false))
		if err != nil {
			t.Fatalf("sequential request %d: %v", i, err)
		}
		if len(out) < len(prompt)+1 {
			t.Fatalf("request %d generated no tokens", i)
		}
		if st := eng.Stats(); st.FreeKVBlocks != 2 || st.ActiveRequests != 0 || st.PendingRequests != 0 {
			t.Fatalf("after request %d stats = %+v", i, st)
		}
	}
	// Growing beyond the 8 available positions fails cleanly with a clear
	// error and releases the pages.
	if _, err := eng.Generate(prompt, WithMaxNewTokens(10), WithDoSample(false)); err == nil || !strings.Contains(err.Error(), "KV cache exhausted") {
		t.Fatalf("decode exhaustion error = %v, want KV cache exhausted", err)
	}
	if st := eng.Stats(); st.FreeKVBlocks != 2 || st.ActiveRequests != 0 || st.PendingRequests != 0 {
		t.Fatalf("stats after decode exhaustion = %+v", st)
	}
	// Engine still works after a failed request.
	if _, err := eng.Generate(prompt, WithMaxNewTokens(2), WithDoSample(false)); err != nil {
		t.Fatalf("request after failure: %v", err)
	}
	// GenerateBatch waits for the feasible request, surfaces the KV-exhaustion
	// error from the oversized request and releases all pages.
	_, err = eng.GenerateBatch([][]int{prompt, make([]int, 9)}, WithMaxNewTokens(1), WithDoSample(false))
	if err == nil || !strings.Contains(err.Error(), "KV cache exhausted") {
		t.Fatalf("GenerateBatch error = %v, want KV cache exhausted", err)
	}
	if st := eng.Stats(); st.FreeKVBlocks != 2 || st.ActiveRequests != 0 || st.PendingRequests != 0 {
		t.Fatalf("stats after failed batch = %+v", st)
	}
}

func TestEnginePrefillChunkBoundaries(t *testing.T) {
	dir := writeSyntheticModelDir(t, "gemma3cg", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	// Prompt is longer than the CPU prefill chunk (8) and spans several KV
	// pages; compare against non-batched generation.
	prompt := make([]int, 0, 24)
	for i := 0; i < 24; i++ {
		prompt = append(prompt, (i*7+3)%256)
	}
	want, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	for _, pageSize := range []int{1, 3, 8, 16} {
		eng, err := m.NewEngine(WithMaxBatchSize(2), WithKVPageSize(pageSize), WithMaxKVBlocks(64))
		if err != nil {
			t.Fatal(err)
		}
		got, err := eng.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false))
		eng.Close()
		if err != nil {
			t.Fatalf("pageSize %d: %v", pageSize, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("pageSize %d output differs:\nengine=%v\nwant  =%v", pageSize, got, want)
		}
	}
}

func TestCUDAEngineContinuousBatching(t *testing.T) {
	cudaAvailable(t)
	families := []string{"qwen2", "llama", "qwen3", "qwen3_moe", "nanbeige", "minimax_m2", "muse_glimmer", "mistral", "phi3", "gemma2", "gemma3cg", "olmo2", "granite", "smollm3"}
	for _, family := range families {
		t.Run(family, func(t *testing.T) {
			dir := writeSyntheticModelDir(t, family, "BF16")
			cpu, err := LoadModel(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer cpu.Close()
			gpu, err := LoadModel(dir, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load CUDA model: %v", err)
			}
			defer gpu.Close()
			tok, err := LoadTokenizer(dir)
			if err != nil {
				t.Fatal(err)
			}
			prompt := tok.Encode("the quick brown fox jumps over the lazy dog", WithAddSpecialTokens(false))
			prompt2 := tok.Encode("goformer paged kv engine", WithAddSpecialTokens(false))

			cpuEng, err := cpu.NewEngine(WithMaxBatchSize(4), WithKVPageSize(4), WithMaxKVBlocks(64))
			if err != nil {
				t.Fatal(err)
			}
			defer cpuEng.Close()
			gpuEng, err := gpu.NewEngine(WithMaxBatchSize(4), WithKVPageSize(4), WithMaxKVBlocks(64))
			if err != nil {
				t.Fatal(err)
			}
			defer gpuEng.Close()

			cpuWant, err := cpu.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			gpuWant, err := gpu.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			cpuGot, err := cpuEng.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CPU engine: %v", err)
			}
			gpuGot, err := gpuEng.Generate(prompt, WithMaxNewTokens(12), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CUDA engine: %v", err)
			}
			if !reflect.DeepEqual(cpuGot, cpuWant) {
				t.Fatalf("CPU engine differs from Generate:\nengine=%v\nwant  =%v", cpuGot, cpuWant)
			}
			if !reflect.DeepEqual(gpuGot, gpuWant) {
				t.Logf("CPU ref: %v", cpuWant)
				t.Fatalf("CUDA engine differs from Generate:\nengine=%v\nwant  =%v", gpuGot, gpuWant)
			}

			// A prompt spanning multiple prefill chunks (more than 16 tokens)
			// exercises paged chunked prefill and host staging reuse on GPU.
			longPrompt := tok.Encode("a quick brown fox jumps over the lazy dog", WithAddSpecialTokens(false))
			if len(longPrompt) <= cudaPrefillChunk {
				t.Fatalf("test prompt has %d tokens, want > %d", len(longPrompt), cudaPrefillChunk)
			}
			longWant, err := gpu.Generate(longPrompt, WithMaxNewTokens(6), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			longGot, err := gpuEng.Generate(longPrompt, WithMaxNewTokens(6), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CUDA long prefill: %v", err)
			}
			if !reflect.DeepEqual(longGot, longWant) {
				t.Fatalf("CUDA long prefill differs:\nengine=%v\nwant  =%v", longGot, longWant)
			}

			// Batched prefill + decode across two prompts on GPU.
			batch, err := gpuEng.GenerateBatch([][]int{prompt, prompt2}, WithMaxNewTokens(8), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CUDA GenerateBatch: %v", err)
			}
			gpuWant2, err := gpu.Generate(prompt2, WithMaxNewTokens(8), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			gpuWant1, err := gpu.Generate(prompt, WithMaxNewTokens(8), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(batch[0], gpuWant1) || !reflect.DeepEqual(batch[1], gpuWant2) {
				t.Fatalf("CUDA batch outputs differ:\nbatch0=%v\nwant0 =%v\nbatch1=%v\nwant1 =%v",
					batch[0], gpuWant1, batch[1], gpuWant2)
			}
			if st := gpuEng.Stats(); st.FreeKVBlocks != st.MaxKVBlocks {
				t.Fatalf("CUDA KV pages not released: %+v", st)
			}
		})
	}
}

func TestCUDAEngineLongRoPEAndExhaustion(t *testing.T) {
	cudaAvailable(t)
	dir := writeSyntheticModelDir(t, "phi3", "BF16")
	gpu, err := LoadModel(dir, WithDevice("cuda"))
	if err != nil {
		t.Fatal(err)
	}
	defer gpu.Close()
	prompt := []int{72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100}
	want, err := gpu.Generate(prompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	eng, err := gpu.NewEngine(WithMaxBatchSize(4), WithKVPageSize(4), WithMaxKVBlocks(64))
	if err != nil {
		t.Fatal(err)
	}
	got, err := eng.Generate(prompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("CUDA LongRoPE output differs:\nengine=%v\nwant  =%v", got, want)
	}
	shortPrompt := []int{72, 101}
	shortWant, err := gpu.Generate(shortPrompt, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	batch, err := eng.GenerateBatch([][]int{prompt, shortPrompt}, WithMaxNewTokens(15), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(batch[0], want) || !reflect.DeepEqual(batch[1], shortWant) {
		t.Fatalf("CUDA mixed LongRoPE batch differs:\nbatch0=%v\nwant0 =%v\nbatch1=%v\nwant1 =%v",
			batch[0], want, batch[1], shortWant)
	}
	eng.Close()

	tiny, err := gpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(2))
	if err != nil {
		t.Fatal(err)
	}
	defer tiny.Close()
	if _, err := tiny.Generate(make([]int, 9), WithMaxNewTokens(1)); err == nil || !strings.Contains(err.Error(), "KV cache exhausted") {
		t.Fatalf("CUDA oversized prompt error = %v, want KV cache exhausted", err)
	}
	if _, err := tiny.Generate([]int{72, 101, 108, 108}, WithMaxNewTokens(10), WithDoSample(false)); err == nil || !strings.Contains(err.Error(), "KV cache exhausted") {
		t.Fatalf("CUDA decode exhaustion error = %v, want KV cache exhausted", err)
	}
	if st := tiny.Stats(); st.FreeKVBlocks != 2 || st.ActiveRequests != 0 {
		t.Fatalf("stats after CUDA exhaustion = %+v", st)
	}
}
