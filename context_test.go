package goformer

import (
	"context"
	"errors"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func waitForEngineStats(t *testing.T, eng *Engine, cond func(EngineStats) bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for {
		st := eng.Stats()
		if cond(st) {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for engine stats; last=%+v", st)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestGenerateAndChatContext(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{72, 101, 108, 108, 111}

	want, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.GenerateContext(context.Background(), prompt, WithMaxNewTokens(6), WithDoSample(false))
	if err != nil {
		t.Fatalf("GenerateContext: %v", err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("GenerateContext = %v, want %v", got, want)
	}
	got, err = m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false), WithContext(context.Background()))
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("Generate WithContext = %v, %v; want %v", got, err, want)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.GenerateContext(canceled, prompt, WithMaxNewTokens(4)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled GenerateContext error = %v, want context.Canceled", err)
	}
	if _, err := m.Generate(prompt, WithMaxNewTokens(4), WithContext(canceled)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Generate WithContext error = %v, want context.Canceled", err)
	}
	expired, cancelExpired := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancelExpired()
	if _, err := m.GenerateContext(expired, prompt, WithMaxNewTokens(4)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expired GenerateContext error = %v, want context.DeadlineExceeded", err)
	}

	// Cancellation after the first generated token stops before the next one.
	ctx, cancelMid := context.WithCancel(context.Background())
	var calls atomic.Int32
	_, err = m.GenerateContext(ctx, prompt, WithMaxNewTokens(8), WithDoSample(false),
		WithOnToken(func(int) bool {
			calls.Add(1)
			cancelMid()
			return true
		}))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-generation cancel error = %v, want context.Canceled", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("mid-generation cancel generated %d tokens, want 1", calls.Load())
	}

	msgs := []Message{{Role: "user", Content: "hello world"}}
	wantChat, err := m.Chat(tok, msgs, WithMaxNewTokens(4), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	gotChat, err := m.ChatContext(context.Background(), tok, msgs, WithMaxNewTokens(4), WithDoSample(false))
	if err != nil || gotChat != wantChat {
		t.Fatalf("ChatContext = %q, %v; want %q", gotChat, err, wantChat)
	}
	if _, err := m.ChatContext(canceled, tok, msgs, WithMaxNewTokens(4)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled ChatContext error = %v, want context.Canceled", err)
	}
}

func TestEngineContext(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	eng, err := m.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(32))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	prompt := []int{72, 101, 108, 108, 111}

	want, err := m.Generate(prompt, WithMaxNewTokens(6), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	got, err := eng.GenerateContext(context.Background(), prompt, WithMaxNewTokens(6), WithDoSample(false))
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("Engine.GenerateContext = %v, %v; want %v", got, err, want)
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := eng.GenerateContext(canceled, prompt, WithMaxNewTokens(4)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Engine.GenerateContext error = %v, want context.Canceled", err)
	}
	if _, err := eng.GenerateBatchContext(canceled, [][]int{prompt}, WithMaxNewTokens(4)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Engine.GenerateBatchContext error = %v, want context.Canceled", err)
	}
	if _, err := eng.ChatContext(canceled, tok, []Message{{Role: "user", Content: "hello"}}, WithMaxNewTokens(4)); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Engine.ChatContext error = %v, want context.Canceled", err)
	}

	// An active request whose context is canceled from its callback stops with
	// the context error and returns its KV pages to the pool.
	ctx, cancelMid := context.WithCancel(context.Background())
	var calls atomic.Int32
	_, err = eng.GenerateContext(ctx, prompt, WithMaxNewTokens(8), WithDoSample(false),
		WithOnToken(func(int) bool {
			calls.Add(1)
			cancelMid()
			return true
		}))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Engine mid-generation cancel error = %v, want context.Canceled", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("Engine mid-generation cancel generated %d tokens, want 1", calls.Load())
	}
	waitForEngineStats(t, eng, func(st EngineStats) bool {
		return st.ActiveRequests == 0 && st.PendingRequests == 0 && st.FreeKVBlocks == st.MaxKVBlocks
	})

	msgs := []Message{{Role: "user", Content: "hello world"}}
	wantChat, err := m.Chat(tok, msgs, WithMaxNewTokens(4), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	gotChat, err := eng.ChatContext(context.Background(), tok, msgs, WithMaxNewTokens(4), WithDoSample(false))
	if err != nil || gotChat != wantChat {
		t.Fatalf("Engine.ChatContext = %q, %v; want %q", gotChat, err, wantChat)
	}
	waitForEngineStats(t, eng, func(st EngineStats) bool {
		return st.ActiveRequests == 0 && st.PendingRequests == 0 && st.FreeKVBlocks == st.MaxKVBlocks
	})
}

func TestEngineCancelPendingAndQueueLimit(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	eng, err := m.NewEngine(WithMaxBatchSize(1), WithKVPageSize(4), WithMaxKVBlocks(32), WithMaxQueueSize(1))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	if st := eng.Stats(); st.MaxQueueSize != 1 {
		t.Fatalf("Stats.MaxQueueSize = %d, want 1", st.MaxQueueSize)
	}
	prompt := []int{72, 101}

	started := make(chan struct{})
	release := make(chan struct{})
	var startOnce sync.Once
	firstDone := make(chan error, 1)
	go func() {
		_, err := eng.Generate(prompt, WithMaxNewTokens(4), WithDoSample(false),
			WithOnToken(func(int) bool {
				startOnce.Do(func() { close(started) })
				<-release
				return true
			}))
		firstDone <- err
	}()
	<-started

	// The second request occupies the single pending queue slot.
	ctx2, cancel2 := context.WithCancel(context.Background())
	secondDone := make(chan error, 1)
	go func() {
		_, err := eng.GenerateContext(ctx2, prompt, WithMaxNewTokens(4), WithDoSample(false))
		secondDone <- err
	}()
	waitForEngineStats(t, eng, func(st EngineStats) bool { return st.PendingRequests == 1 })

	// The third request is rejected immediately with ErrEngineQueueFull.
	if _, err := eng.Generate(prompt, WithMaxNewTokens(1)); !errors.Is(err, ErrEngineQueueFull) {
		t.Fatalf("queue-full error = %v, want ErrEngineQueueFull", err)
	}

	// Canceling the pending request returns promptly even while the scheduler
	// is blocked in the active request's callback.
	cancel2()
	select {
	case err := <-secondDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled pending request error = %v, want context.Canceled", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("canceled pending request did not return promptly")
	}

	close(release)
	if err := <-firstDone; err != nil {
		t.Fatalf("first request failed: %v", err)
	}
	// The scheduler later removes the canceled queue entry and releases pages.
	waitForEngineStats(t, eng, func(st EngineStats) bool {
		return st.ActiveRequests == 0 && st.PendingRequests == 0 && st.FreeKVBlocks == st.MaxKVBlocks
	})
	// The queue slot is reusable after cleanup.
	if _, err := eng.Generate(prompt, WithMaxNewTokens(2), WithDoSample(false)); err != nil {
		t.Fatalf("request after canceled queue entry: %v", err)
	}
}

func TestEnginePriority(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	eng, err := m.NewEngine(WithMaxBatchSize(1), WithKVPageSize(4), WithMaxKVBlocks(32))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	prompt := []int{72, 101}

	started := make(chan struct{})
	release := make(chan struct{})
	blockerDone := make(chan error, 1)
	go func() {
		_, err := eng.Generate(prompt, WithMaxNewTokens(1), WithDoSample(false),
			WithOnToken(func(int) bool {
				select {
				case <-started:
				default:
					close(started)
				}
				<-release
				return true
			}))
		blockerDone <- err
	}()
	<-started

	order := make(chan string, 16)
	lowDone := make(chan error, 1)
	highDone := make(chan error, 1)
	go func() {
		_, err := eng.Generate(prompt, WithMaxNewTokens(2), WithDoSample(false), WithPriority(0),
			WithOnToken(func(int) bool { order <- "low"; return true }))
		lowDone <- err
	}()
	go func() {
		_, err := eng.Generate(prompt, WithMaxNewTokens(2), WithDoSample(false), WithPriority(10),
			WithOnToken(func(int) bool { order <- "high"; return true }))
		highDone <- err
	}()
	waitForEngineStats(t, eng, func(st EngineStats) bool { return st.PendingRequests == 2 })

	close(release)
	if err := <-blockerDone; err != nil {
		t.Fatalf("blocker request failed: %v", err)
	}
	if err := <-highDone; err != nil {
		t.Fatalf("high-priority request failed: %v", err)
	}
	if err := <-lowDone; err != nil {
		t.Fatalf("low-priority request failed: %v", err)
	}

	var sequence []string
	for {
		select {
		case s := <-order:
			sequence = append(sequence, s)
			continue
		default:
		}
		break
	}
	if len(sequence) < 2 || sequence[0] != "high" {
		t.Fatalf("priority order = %v, want high before low", sequence)
	}
	seenLow := false
	high, low := 0, 0
	for _, s := range sequence {
		switch s {
		case "high":
			if seenLow {
				t.Fatalf("high-priority token ran after low-priority token: %v", sequence)
			}
			high++
		case "low":
			seenLow = true
			low++
		}
	}
	if high == 0 || low == 0 {
		t.Fatalf("expected both high and low tokens, got %v", sequence)
	}
	waitForEngineStats(t, eng, func(st EngineStats) bool {
		return st.ActiveRequests == 0 && st.PendingRequests == 0 && st.FreeKVBlocks == st.MaxKVBlocks
	})
}

func TestEngineRequestTimeout(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "F32")
	m, err := LoadModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := m.NewEngine(WithMaxQueueSize(-1)); err == nil {
		t.Error("NewEngine accepted negative WithMaxQueueSize")
	}
	if _, err := m.NewEngine(WithRequestTimeout(-time.Second)); err == nil {
		t.Error("NewEngine accepted negative WithRequestTimeout")
	}
	eng, err := m.NewEngine(WithMaxBatchSize(1), WithKVPageSize(4), WithMaxKVBlocks(32), WithRequestTimeout(30*time.Millisecond))
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	prompt := []int{72, 101}

	started := make(chan struct{})
	release := make(chan struct{})
	var startOnce sync.Once
	done := make(chan error, 1)
	go func() {
		_, err := eng.Generate(prompt, WithMaxNewTokens(8), WithDoSample(false),
			WithOnToken(func(int) bool {
				startOnce.Do(func() { close(started) })
				<-release
				return true
			}))
		done <- err
	}()
	<-started
	// Hold the scheduler past the request timeout, then let it resume.
	time.Sleep(120 * time.Millisecond)
	close(release)
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("request timeout error = %v, want context.DeadlineExceeded", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for request timeout result")
	}
	waitForEngineStats(t, eng, func(st EngineStats) bool {
		return st.ActiveRequests == 0 && st.PendingRequests == 0 && st.FreeKVBlocks == st.MaxKVBlocks
	})
}
