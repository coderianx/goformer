package goformer

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestSyntheticTokenizer(t *testing.T) {
	dir := t.TempDir()
	writeSyntheticTokenizer(t, dir)
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}

	// Plain byte-level encoding with and without post-processor special tokens.
	if got, want := tok.Encode("Hi"), []int{258, 'H', 'i'}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(Hi) = %v, want %v", got, want)
	}
	if got, want := tok.Encode("Hi", WithAddSpecialTokens(false)), []int{'H', 'i'}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(Hi, no special) = %v, want %v", got, want)
	}
	// Multi-byte UTF-8 becomes one token per byte.
	if got, want := tok.Encode("ü", WithAddSpecialTokens(false)), []int{0xC3, 0xBC}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(ü) = %v, want %v", got, want)
	}
	// Added tokens are split out before byte-level tokenization.
	if got, want := tok.Encode("a<|im_end|>b", WithAddSpecialTokens(false)), []int{'a', 257, 'b'}; !reflect.DeepEqual(got, want) {
		t.Errorf("added token split = %v, want %v", got, want)
	}

	// Decoding.
	if got, want := tok.Decode([]int{258, 72, 105, 257}), "<|bos|>Hi<|im_end|>"; got != want {
		t.Errorf("Decode = %q, want %q", got, want)
	}
	if got, want := tok.Decode([]int{258, 72, 105, 257}, WithSkipSpecialTokens(true)), "Hi"; got != want {
		t.Errorf("Decode(skip special) = %q, want %q", got, want)
	}
	if got := tok.Decode([]int{0xC3, 0xBC}); got != "ü" {
		t.Errorf("Decode(UTF-8 bytes) = %q, want ü", got)
	}
	if got := tok.Decode([]int{999, 'H'}); got != "H" {
		t.Errorf("Decode with unknown id = %q, want H", got)
	}

	// Metadata.
	if tok.VocabSize() != 259 {
		t.Errorf("VocabSize = %d, want 259", tok.VocabSize())
	}
	if tok.BOSTokenID() != 258 || tok.EOSTokenID() != 257 {
		t.Errorf("BOS/EOS ids = %d/%d, want 258/257", tok.BOSTokenID(), tok.EOSTokenID())
	}
	if got := tok.EOSIDs(); !reflect.DeepEqual(got, []int{257}) {
		t.Errorf("EOSIDs = %v", got)
	}
	if id, ok := tok.TokenToID("<|im_end|>"); !ok || id != 257 {
		t.Errorf("TokenToID(<|im_end|>) = %d, %v", id, ok)
	}
	if id, ok := tok.TokenToID("H"); !ok || id != 72 {
		t.Errorf("TokenToID(H) = %d, %v", id, ok)
	}
	if _, ok := tok.TokenToID("does-not-exist"); ok {
		t.Error("TokenToID found a nonexistent token")
	}
	if s, ok := tok.IDToToken(72); !ok || s != "H" {
		t.Errorf("IDToToken(72) = %q, %v", s, ok)
	}
	if s, ok := tok.IDToToken(257); !ok || s != "<|im_end|>" {
		t.Errorf("IDToToken(257) = %q, %v", s, ok)
	}
	if _, ok := tok.IDToToken(9999); ok {
		t.Error("IDToToken succeeded for an out-of-range id")
	}
	if !strings.Contains(tok.ChatTemplate(), "assistant") {
		t.Errorf("ChatTemplate = %q", tok.ChatTemplate())
	}

	// Incremental stream decoder holds back incomplete UTF-8 sequences and
	// skips special tokens.
	stream := &textStreamDecoder{t: tok, skipSpecial: true}
	var pieces []string
	for _, id := range []int{258, 0xC3, 0xBC, 257, 72, 105, 0xC3} {
		if p := stream.add(id); p != "" {
			pieces = append(pieces, p)
		}
	}
	if !reflect.DeepEqual(pieces, []string{"ü", "H", "i"}) {
		t.Errorf("stream pieces = %v, want [ü H i]", pieces)
	}
	if tail := stream.flush(); tail != "\uFFFD" {
		t.Errorf("flush tail = %q, want replacement char", tail)
	}
}

func TestTokenizerChatTemplateOptions(t *testing.T) {
	dir := t.TempDir()
	writeSyntheticTokenizer(t, dir)
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	rendered, err := tok.RenderChatTemplate(msgs, WithAddGenerationPrompt(true))
	if err != nil {
		t.Fatal(err)
	}
	if want := "user: hi\nassistant: "; rendered != want {
		t.Errorf("rendered = %q, want %q", rendered, want)
	}
	ids, err := tok.ApplyChatTemplate(msgs, WithAddGenerationPrompt(true))
	if err != nil {
		t.Fatal(err)
	}
	wantIDs := tok.Encode(rendered, WithAddSpecialTokens(false))
	if !reflect.DeepEqual(ids, wantIDs) {
		t.Errorf("ApplyChatTemplate ids = %v, want %v", ids, wantIDs)
	}
	rendered, err = tok.RenderChatTemplate(msgs)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(rendered, "assistant:") {
		t.Errorf("generation prompt present by default: %q", rendered)
	}
}

// TestGemmaStyleTokenizer checks a SentencePiece-like Gemma tokenizer fixture:
// space replacement normalizer, byte-fallback BPE, a multi-stage decoder and
// TemplateProcessing post-processor.
func TestGemmaStyleTokenizer(t *testing.T) {
	dir := t.TempDir()
	vocab := map[string]int{
		"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
		"▁": 4, "H": 5, "i": 6, "Hi": 7, "t": 8, "h": 9, "e": 10, "r": 11,
		"▁t": 12, "▁th": 13, "▁the": 14, "▁ther": 15, "▁there": 16,
		"<0x0A>": 17,
	}
	merges := [][2]string{
		{"H", "i"}, {"▁", "t"}, {"▁t", "h"}, {"▁th", "e"}, {"▁the", "r"}, {"▁ther", "e"},
	}
	tokJSON := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 0, "content": "<pad>", "special": true},
			{"id": 1, "content": "<bos>", "special": true},
			{"id": 2, "content": "<eos>", "special": true},
			{"id": 3, "content": "<unk>", "special": true},
		},
		"normalizer": map[string]any{
			"type":    "Replace",
			"pattern": map[string]any{"String": " "},
			"content": "▁",
		},
		"pre_tokenizer": map[string]any{
			"type":     "Split",
			"pattern":  map[string]any{"String": " "},
			"behavior": "MergedWithPrevious",
			"invert":   false,
		},
		"post_processor": map[string]any{
			"type": "TemplateProcessing",
			"single": []any{
				map[string]any{"SpecialToken": map[string]any{"id": "<bos>", "type_id": 0}},
				map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}},
			},
			"special_tokens": map[string]any{
				"<bos>": map[string]any{"id": "<bos>", "ids": []int{1}, "tokens": []string{"<bos>"}},
			},
		},
		"decoder": map[string]any{
			"type": "Sequence",
			"decoders": []any{
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
				map[string]any{"type": "ByteFallback"},
				map[string]any{"type": "Fuse"},
			},
		},
		"model": map[string]any{
			"type":          "BPE",
			"unk_token":     "<unk>",
			"byte_fallback": true,
			"fuse_unk":      true,
			"vocab":         vocab,
			"merges":        merges,
		},
	}
	writeJSON(t, dir+"/tokenizer.json", tokJSON)
	tokCfg := map[string]any{
		"bos_token":                    "<bos>",
		"eos_token":                    "<eos>",
		"unk_token":                    "<unk>",
		"pad_token":                    "<pad>",
		"clean_up_tokenization_spaces": false,
	}
	writeJSON(t, dir+"/tokenizer_config.json", tokCfg)

	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := tok.Encode("Hi there\n"), []int{1, 7, 16, 17}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(Hi there\\n) = %v, want %v", got, want)
	}
	if got, want := tok.Encode("Hi there\n", WithAddSpecialTokens(false)), []int{7, 16, 17}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(no special) = %v, want %v", got, want)
	}
	if got, want := tok.Decode([]int{1, 7, 16, 17, 2}, WithSkipSpecialTokens(true)), "Hi there\n"; got != want {
		t.Errorf("Decode = %q, want %q", got, want)
	}
	if got, want := tok.Decode([]int{1, 7, 16, 17, 2}), "<bos>Hi there\n<eos>"; got != want {
		t.Errorf("Decode(no skip) = %q, want %q", got, want)
	}
}

// TestMistralStyleTokenizer exercises the SentencePiece-like components used
// by Mistral checkpoints: Metaspace pre-tokenizer (prepend_scheme=first),
// byte-fallback BPE and a Sequence decoder ending in Strip(" ", start=1).
func TestMistralStyleTokenizer(t *testing.T) {
	dir := t.TempDir()
	vocab := map[string]int{
		"<s>": 0, "</s>": 1, "<unk>": 2,
		"▁": 3, "H": 4, "e": 5, "l": 6, "o": 7, "w": 8, "r": 9, "d": 10,
		"<0xC3>": 11, "<0xBC>": 12,
	}
	tokJSON := map[string]any{
		"version": "1.0",
		"added_tokens": []map[string]any{
			{"id": 0, "content": "<s>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
			{"id": 1, "content": "</s>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
			{"id": 2, "content": "<unk>", "special": true, "lstrip": false, "rstrip": false, "normalized": false, "single_word": false},
		},
		"normalizer": nil,
		"pre_tokenizer": map[string]any{
			"type":           "Metaspace",
			"replacement":    "▁",
			"prepend_scheme": "first",
			"split":          false,
		},
		"post_processor": map[string]any{
			"type": "TemplateProcessing",
			"single": []any{
				map[string]any{"SpecialToken": map[string]any{"id": "<s>", "type_id": 0}},
				map[string]any{"Sequence": map[string]any{"id": "A", "type_id": 0}},
			},
			"special_tokens": map[string]any{
				"<s>": map[string]any{"id": "<s>", "ids": []int{0}, "tokens": []string{"<s>"}},
			},
		},
		"decoder": map[string]any{
			"type": "Sequence",
			"decoders": []any{
				map[string]any{"type": "Replace", "pattern": map[string]any{"String": "▁"}, "content": " "},
				map[string]any{"type": "ByteFallback"},
				map[string]any{"type": "Fuse"},
				map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 0},
			},
		},
		"model": map[string]any{
			"type":          "BPE",
			"unk_token":     "<unk>",
			"byte_fallback": true,
			"vocab":         vocab,
			"merges":        []any{},
		},
	}
	writeJSON(t, dir+"/tokenizer.json", tokJSON)
	writeJSON(t, dir+"/tokenizer_config.json", map[string]any{
		"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
		"clean_up_tokenization_spaces": false,
	})
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}

	helloWorld := []int{3, 4, 5, 6, 6, 7, 3, 8, 7, 9, 6, 10} // ▁Hello▁world
	if got := tok.Encode("Hello world", WithAddSpecialTokens(false)); !reflect.DeepEqual(got, helloWorld) {
		t.Errorf("Encode(no special) = %v, want %v", got, helloWorld)
	}
	if got, want := tok.Encode("Hello world"), append([]int{0}, helloWorld...); !reflect.DeepEqual(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
	// Strip removes the leading ▁ space only when no special token leads.
	wrap := func(ids []int) []int { return append(append([]int{0}, ids...), 1) }
	if got, want := tok.Decode(wrap(helloWorld)), "<s> Hello world</s>"; got != want {
		t.Errorf("Decode = %q, want %q", got, want)
	}
	if got, want := tok.Decode(wrap(helloWorld), WithSkipSpecialTokens(true)), "Hello world"; got != want {
		t.Errorf("Decode(skip special) = %q, want %q", got, want)
	}
	// Byte fallback for a character outside the vocabulary.
	if got, want := tok.Encode("ü", WithAddSpecialTokens(false)), []int{3, 11, 12}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode(ü) = %v, want %v", got, want)
	}
	if got := tok.Decode([]int{3, 11, 12}); got != "ü" {
		t.Errorf("Decode(byte fallback) = %q, want ü", got)
	}
	// A normal chunk following an added token is not at the start of the
	// input, so Metaspace prepend_scheme=first must not prepend a second ▁.
	splitIDs := []int{3, 4, 5, 6, 6, 7, 3, 0, 8, 7, 9, 6, 10}
	if got := tok.Encode("Hello <s>world", WithAddSpecialTokens(false)); !reflect.DeepEqual(got, splitIDs) {
		t.Errorf("Encode after added token = %v, want %v", got, splitIDs)
	}
	if got, want := tok.Decode(splitIDs), "Hello <s>world"; got != want {
		t.Errorf("Decode after added token = %q, want %q", got, want)
	}
	if got, want := tok.Decode(splitIDs, WithSkipSpecialTokens(true)), "Hello world"; got != want {
		t.Errorf("Decode(skip special after added token) = %q, want %q", got, want)
	}

	// Incremental streaming decode must match Decode, including Strip and
	// multi-byte UTF-8 held back across byte-fallback tokens.
	for _, ids := range [][]int{wrap(helloWorld), splitIDs, {3, 11, 12}} {
		for _, skip := range []bool{false, true} {
			want := tok.Decode(ids, WithSkipSpecialTokens(skip))
			sd := &textStreamDecoder{t: tok, skipSpecial: skip}
			var got string
			for _, id := range ids {
				got += sd.add(id)
			}
			got += sd.flush()
			if got != want {
				t.Errorf("stream skip=%v ids=%v: got %q, want %q", skip, ids, got, want)
			}
		}
	}
}

// TestTokenizerSplitInvertAndRegexp2Fallback covers cl100k/o200k-style
// pre-tokenizers (Split with invert=true and behavior=Removed) and patterns
// with lookahead that require the regexp2 fallback.
func TestTokenizerSplitInvertAndRegexp2Fallback(t *testing.T) {
	dir := t.TempDir()
	tokJSON := map[string]any{
		"version":      "1.0",
		"added_tokens": []any{},
		"normalizer":   nil,
		"pre_tokenizer": map[string]any{
			"type":     "Split",
			"pattern":  map[string]any{"Regex": `[A-Za-z]+(?= )|[0-9]+`},
			"behavior": "Removed",
			"invert":   true,
		},
		"post_processor": nil,
		"decoder":        nil,
		"model": map[string]any{
			"type":          "BPE",
			"ignore_merges": true,
			"vocab": map[string]int{
				"foo": 0, "bar": 1, "123": 2, "baz": 3,
				"f": 4, "o": 5, "b": 6, "a": 7, "r": 8, "1": 9, "2": 10, "3": 11,
			},
			"merges": []any{},
		},
	}
	writeJSON(t, dir+"/tokenizer.json", tokJSON)
	writeJSON(t, dir+"/tokenizer_config.json", map[string]any{})
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	// "baz" is not followed by a space, so the lookahead pattern does not
	// match it; gaps and non-matches are dropped by invert+Removed.
	if got, want := tok.Encode("foo bar 123 baz", WithAddSpecialTokens(false)), []int{0, 1, 2}; !reflect.DeepEqual(got, want) {
		t.Errorf("Encode = %v, want %v", got, want)
	}
	if got := tok.Decode([]int{0, 1, 2}); got != "foobar123" {
		t.Errorf("Decode = %q, want foobar123", got)
	}

	// Lookahead is not supported by Go's regexp (RE2): parsePattern must fall
	// back to regexp2 and report byte spans.
	pat, err := parsePattern(json.RawMessage(`{"Regex":"[A-Za-z]+(?= )"}`))
	if err != nil {
		t.Fatal(err)
	}
	if pat.re2 == nil {
		t.Fatal("lookahead pattern did not use regexp2 fallback")
	}
	if spans := pat.findAll("foo bar baz"); !reflect.DeepEqual(spans, [][2]int{{0, 3}, {4, 7}}) {
		t.Errorf("lookahead findAll = %v, want [[0 3] [4 7]]", spans)
	}

	// Unsupported pre-tokenizer combinations are rejected.
	for _, raw := range []string{
		`{"type":"Split","pattern":{"Regex":"\\w+"},"behavior":"Isolated","invert":true}`,
		`{"type":"Metaspace","split":true}`,
	} {
		if _, err := parsePreTokenizer(json.RawMessage(raw)); err == nil {
			t.Errorf("parsePreTokenizer(%s) succeeded, want error", raw)
		}
	}
}

// TestStripDecoder checks the Strip decoder finalizer semantics directly.
func TestStripDecoder(t *testing.T) {
	res, err := parseDecoder(json.RawMessage(`{"type":"Strip","content":" ","start":1,"stop":1}`))
	if err != nil {
		t.Fatal(err)
	}
	if res.finalize == nil || !res.strip || res.stripFrom != 1 || res.stripTo != 1 {
		t.Fatalf("parsed Strip decoder = %+v", res)
	}
	if got, want := string(res.finalize([]byte("  hi  "))), " hi "; got != want {
		t.Errorf("Strip(start=1,stop=1) = %q, want %q", got, want)
	}
	if got := string(res.finalize([]byte("hi"))); got != "hi" {
		t.Errorf("Strip on unmatched bytes = %q, want hi", got)
	}
	res, err = parseDecoder(json.RawMessage(`{"type":"Strip","content":"ab","start":2,"stop":0}`))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := string(res.finalize([]byte("ababxab"))), "xab"; got != want {
		t.Errorf("Strip(start=2,content=ab) = %q, want %q", got, want)
	}
	// Streaming decode must hold back a possible trailing Strip and emit it
	// (stripped) only at flush.
	tok := &Tokenizer{
		idToToken:    []string{" ", "a", "b"},
		stripContent: []byte(" "),
		stripStart:   1,
		stripStop:    1,
	}
	sd := &textStreamDecoder{t: tok}
	var out string
	for _, id := range []int{0, 1, 0, 2, 0} { // " a b "
		out += sd.add(id)
	}
	out += sd.flush()
	if want := "a b"; out != want {
		t.Errorf("stream Strip(start=1,stop=1) = %q, want %q", out, want)
	}
}

func TestBPEModelMergesAndFallback(t *testing.T) {
	build := func(extra map[string]any, merges any) *bpeModel {
		t.Helper()
		m := map[string]any{
			"type":          "BPE",
			"unk_token":     "<unk>",
			"byte_fallback": true,
			"vocab": map[string]int{
				"H": 0, "e": 1, "l": 2, "o": 3, "He": 4, "ll": 5, "llo": 6, "Hello": 7,
				"<0x41>": 9, "<0x0A>": 10, "<unk>": 11,
				"<0xF0>": 12, "<0x9F>": 13, "<0x98>": 14, "<0x80>": 15,
			},
			"merges": merges,
		}
		for k, v := range extra {
			m[k] = v
		}
		raw, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		b, err := parseBPEModel(raw)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}

	b := build(nil, []string{"H e", "l l", "ll o"})
	if got, want := b.tokenize("Hello", nil, 11), []int{4, 6}; !reflect.DeepEqual(got, want) {
		t.Errorf("BPE merges = %v, want %v", got, want)
	}
	// ignore_merges: whole piece present in vocab is not split or merged.
	b = build(map[string]any{"ignore_merges": true}, []string{"H e", "l l", "ll o"})
	if got, want := b.tokenize("Hello", nil, 11), []int{7}; !reflect.DeepEqual(got, want) {
		t.Errorf("ignore_merges = %v, want %v", got, want)
	}
	// Legacy string merges and array merges are both supported.
	b = build(nil, [][2]string{{"H", "e"}, {"l", "l"}, {"ll", "o"}})
	if got, want := b.tokenize("Hello", nil, 11), []int{4, 6}; !reflect.DeepEqual(got, want) {
		t.Errorf("array merges = %v, want %v", got, want)
	}
	// Byte fallback for characters missing from the vocabulary.
	b = build(nil, []string{})
	if got, want := b.tokenize("A\n😀", nil, 11), []int{9, 10, 12, 13, 14, 15}; !reflect.DeepEqual(got, want) {
		t.Errorf("byte fallback = %v, want %v", got, want)
	}
	// Unknown characters without byte fallback map to the unknown token.
	b = build(map[string]any{"byte_fallback": false}, []string{})
	if got, want := b.tokenize("A?", nil, 11), []int{11, 11}; !reflect.DeepEqual(got, want) {
		t.Errorf("unk fallback = %v, want %v", got, want)
	}
}

func TestGPT2LikeScanner(t *testing.T) {
	pieces := func(s string, maxDigits int) []string {
		var out []string
		for _, sp := range scanGPT2Like(s, maxDigits) {
			out = append(out, s[sp[0]:sp[1]])
		}
		return out
	}
	cases := []struct {
		s         string
		maxDigits int
		want      []string
	}{
		{"Hello world", 1, []string{"Hello", " world"}},
		{" a", 1, []string{" a"}},
		{"  hello", 1, []string{" ", " hello"}},
		{"1234", 1, []string{"1", "2", "3", "4"}},
		{"1234", 3, []string{"123", "4"}},
		{"don't", 1, []string{"don", "'t"}},
		{"  ", 1, []string{"  "}},
		{"a  b", 1, []string{"a", " ", " b"}},
		{"foo\n\nbar  ", 1, []string{"foo", "\n\n", "bar", "  "}},
		{"x1y2", 1, []string{"x", "1", "y", "2"}},
		{"Zürich's", 1, []string{"Zürich", "'s"}},
		{"Français: (test)!", 1, []string{"Français", ":", " (", "test", ")!"}},
	}
	for _, tc := range cases {
		if got := pieces(tc.s, tc.maxDigits); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("scanGPT2Like(%q, %d) = %q, want %q", tc.s, tc.maxDigits, got, tc.want)
		}
	}
}

func TestTokenizerErrors(t *testing.T) {
	// Empty directory: no tokenizer.json.
	if _, err := LoadTokenizer(t.TempDir()); err == nil {
		t.Error("LoadTokenizer on empty dir succeeded")
	}
	// Unsupported model type.
	dir := t.TempDir()
	writeJSON(t, dir+"/tokenizer.json", map[string]any{
		"model": map[string]any{"type": "WordPiece", "vocab": map[string]int{"a": 0}},
	})
	if _, err := LoadTokenizer(dir); err == nil || !strings.Contains(err.Error(), "unsupported tokenizer model type") {
		t.Errorf("expected unsupported model type error, got %v", err)
	}
	// Missing chat template.
	dir2 := t.TempDir()
	writeSyntheticTokenizer(t, dir2)
	writeJSON(t, dir2+"/tokenizer_config.json", map[string]any{"bos_token": "<|bos|>"})
	tok, err := LoadTokenizer(dir2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tok.RenderChatTemplate([]Message{{Role: "user", Content: "x"}}); err == nil {
		t.Error("RenderChatTemplate without template succeeded")
	}
	// Nonexistent local path.
	if _, err := LoadTokenizer("/definitely/not/a/model/dir"); err == nil {
		t.Error("LoadTokenizer on nonexistent path succeeded")
	}
}
