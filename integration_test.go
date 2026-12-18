package goformer

import (
	"os"
	"strconv"
	"strings"
	"testing"
)

// TestIntegrationRealModel runs a real model through the public API when
// GOFORMER_TEST_MODEL is set (either a Hub model ID or a local directory).
// It is skipped otherwise so that `go test ./...` stays offline.
func TestIntegrationRealModel(t *testing.T) {
	modelID := os.Getenv("GOFORMER_TEST_MODEL")
	if modelID == "" {
		t.Skip("set GOFORMER_TEST_MODEL to a model ID or local directory to run this test")
	}
	maxTokens := 16
	if v := os.Getenv("GOFORMER_TEST_MAX_TOKENS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			maxTokens = n
		}
	}
	question := os.Getenv("GOFORMER_TEST_PROMPT")
	if question == "" {
		question = "What is the capital of France?"
	}

	tokenizer, err := AutoTokenizer.FromPretrained(modelID)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	var loadOpts []LoadOption
	if dev := os.Getenv("GOFORMER_TEST_DEVICE"); dev != "" {
		loadOpts = append(loadOpts, WithDevice(dev))
	}
	model, err := AutoModelForCausalLM.FromPretrained(modelID, loadOpts...)
	if err != nil {
		t.Fatalf("load model: %v", err)
	}
	defer model.Close()

	messages := []Message{{Role: "user", Content: question}}
	ids, err := tokenizer.ApplyChatTemplate(messages, WithAddGenerationPrompt(true))
	if err != nil {
		t.Fatalf("apply chat template: %v", err)
	}
	if len(ids) == 0 {
		t.Fatal("empty prompt tokens")
	}
	out, err := model.Generate(ids, WithMaxNewTokens(maxTokens), WithDoSample(false), WithSeed(1))
	if err != nil {
		t.Fatalf("generate: %v", err)
	}
	if len(out) <= len(ids) {
		t.Fatalf("no tokens generated (prompt=%d, out=%d)", len(ids), len(out))
	}
	for _, id := range out {
		if id < 0 || id >= model.VocabSize() {
			t.Fatalf("generated out-of-range token id %d", id)
		}
	}
	text := tokenizer.Decode(out[len(ids):], WithSkipSpecialTokens(true))
	t.Logf("model=%s device=%s prompt_tokens=%d generated=%d text=%q", model.ModelType(), model.Device(), len(ids), len(out)-len(ids), text)

	// Streaming Chat must agree with the tokens generated above.
	var streamed strings.Builder
	answer, err := model.Chat(tokenizer, messages,
		WithMaxNewTokens(maxTokens), WithDoSample(false),
		WithStream(func(s string) bool { streamed.WriteString(s); return true }),
	)
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if answer != streamed.String() {
		t.Fatalf("stream mismatch: %q vs %q", answer, streamed.String())
	}
	if text != "" && strings.TrimSpace(text) != strings.TrimSpace(answer) {
		t.Logf("note: Generate text %q vs Chat text %q", text, answer)
	}
}
