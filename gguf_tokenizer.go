package goformer

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"

	"golang.org/x/text/unicode/norm"
)

// Tokenizer metadata presets for GPT-2-style GGUF tokenizers. The patterns
// mirror the pre-tokenizer regexes in the corresponding Hugging Face
// tokenizer.json files.
const (
	ggufQwen2Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

	ggufLlama3Pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

	// Phi-4-mini / o200k-style pattern (case-aware letter classes).
	ggufPhi4MiniPattern = `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

type ggufPreConfig struct {
	normalizerNFC bool
	regex         string
	splitInvert   bool
	splitBehavior string // "Isolated" or "Removed"
	byteLevel     bool
	gpt2Old       bool // legacy ByteLevel(use_regex=true) GPT-2 regex
	defaultAddBOS bool
}

func ggufPreTokenizerConfig(pre string, arch string, vocabLen int) (ggufPreConfig, error) {
	switch pre {
	case "qwen2":
		return ggufPreConfig{
			normalizerNFC: true,
			regex:         ggufQwen2Pattern,
			splitBehavior: "Isolated",
			byteLevel:     true,
		}, nil
	case "llama-bpe", "llama3", "llama-v3", "llama":
		return ggufPreConfig{
			regex:         ggufLlama3Pattern,
			splitBehavior: "Isolated",
			byteLevel:     true,
			defaultAddBOS: true,
		}, nil
	case "dbrx", "olmo2":
		// OLMo 2 is exported with the DBRX pre-tokenizer label, which uses
		// the Llama-3 regex with the matches kept (Split invert + Removed).
		return ggufPreConfig{
			regex:         ggufLlama3Pattern,
			splitInvert:   true,
			splitBehavior: "Removed",
			byteLevel:     true,
		}, nil
	case "smaug-bpe", "smollm3":
		// SmolLM3's tokenizer is a Llama-3-style Split + ByteLevel tokenizer
		// without an automatically prepended BOS token.
		return ggufPreConfig{
			regex:         ggufLlama3Pattern,
			splitBehavior: "Isolated",
			byteLevel:     true,
		}, nil
	case "refact", "gpt-2", "gpt2":
		// Granite's tokenizer.json uses the legacy ByteLevel pre-tokenizer
		// with use_regex=true (the original GPT-2 pattern).
		return ggufPreConfig{
			gpt2Old:       true,
			byteLevel:     true,
			defaultAddBOS: false,
		}, nil
	case "phi-4", "phi4", "phi-4-mini", "phi4-mini", "gpt-4o", "gpt4o":
		// Phi-4 (100k vocab) uses the GPT-2/Llama-3 regex, while Phi-4-mini
		// (200k vocab) uses the case-aware o200k-style regex. Both use
		// Split behavior=Removed invert=true + ByteLevel.
		re := ggufPhi4MiniPattern
		if vocabLen > 0 && vocabLen < 150000 {
			re = ggufLlama3Pattern
		}
		return ggufPreConfig{
			regex:         re,
			splitInvert:   true,
			splitBehavior: "Removed",
			byteLevel:     true,
		}, nil
	case "minimax-m2", "minimax_m2":
		return ggufPreConfig{
			normalizerNFC: true,
			regex:         ggufPhi4MiniPattern,
			splitInvert:   true,
			splitBehavior: "Removed",
			byteLevel:     true,
		}, nil
	case "inkling2":
		return ggufPreConfig{
			regex:         ggufPhi4MiniPattern,
			splitBehavior: "Isolated",
			byteLevel:     true,
		}, nil
	case "":
		// Some converters omit tokenizer.ggml.pre; infer from architecture.
		switch arch {
		case "qwen2", "qwen3", "qwen3moe":
			return ggufPreConfig{normalizerNFC: true, regex: ggufQwen2Pattern, splitBehavior: "Isolated", byteLevel: true}, nil
		case "minimax-m2":
			return ggufPreConfig{normalizerNFC: true, regex: ggufPhi4MiniPattern, splitInvert: true, splitBehavior: "Removed", byteLevel: true}, nil
		case "muse-glimmer":
			return ggufPreConfig{regex: ggufPhi4MiniPattern, splitBehavior: "Isolated", byteLevel: true}, nil
		case "llama":
			return ggufPreConfig{regex: ggufLlama3Pattern, splitBehavior: "Isolated", byteLevel: true, defaultAddBOS: true}, nil
		case "olmo2":
			return ggufPreConfig{regex: ggufLlama3Pattern, splitInvert: true, splitBehavior: "Removed", byteLevel: true}, nil
		case "granite":
			return ggufPreConfig{gpt2Old: true, byteLevel: true}, nil
		case "smollm3":
			return ggufPreConfig{regex: ggufLlama3Pattern, splitBehavior: "Isolated", byteLevel: true}, nil
		}
	}
	return ggufPreConfig{}, fmt.Errorf("unsupported GGUF tokenizer pre-tokenizer %q; place a tokenizer.json next to the GGUF file or load the tokenizer from the original repository", pre)
}

func compileGGUFRegex(re string) (*patternSpec, error) {
	raw, err := json.Marshal(patternJSON{Regex: &re})
	if err != nil {
		return nil, err
	}
	return parsePattern(raw)
}

func ggufIntArray(g *ggufFile, key string) ([]int64, bool) {
	v, ok := g.meta[key]
	if !ok {
		return nil, false
	}
	switch x := v.v.(type) {
	case []int64:
		return x, true
	case []uint64:
		out := make([]int64, len(x))
		for i, u := range x {
			out[i] = int64(u)
		}
		return out, true
	}
	return nil, false
}

// tokenizerFromGGUF builds a Tokenizer from GGUF metadata.
func tokenizerFromGGUF(g *ggufFile) (*Tokenizer, error) {
	modelType, _ := g.getString("tokenizer.ggml.model")
	switch modelType {
	case "gpt2":
		return gpt2TokenizerFromGGUF(g)
	case "llama", "":
		return llamaTokenizerFromGGUF(g)
	default:
		return nil, fmt.Errorf("unsupported GGUF tokenizer model %q", modelType)
	}
}

func gpt2TokenizerFromGGUF(g *ggufFile) (*Tokenizer, error) {
	tokens, ok := g.getStrings("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		return nil, fmt.Errorf("GGUF tokenizer metadata is missing tokenizer.ggml.tokens")
	}
	types, _ := ggufIntArray(g, "tokenizer.ggml.token_type")
	merges, _ := g.getStrings("tokenizer.ggml.merges")
	pre, _ := g.getString("tokenizer.ggml.pre")
	arch, _ := g.getString("general.architecture")
	pcfg, err := ggufPreTokenizerConfig(pre, arch, len(tokens))
	if err != nil {
		return nil, err
	}

	// Normal tokens form the BPE vocabulary. CONTROL/USER_DEFINED tokens
	// become added tokens (special and non-special respectively); UNUSED
	// padding slots are skipped.
	vocab := make(map[string]int, len(tokens))
	type addSpec struct {
		id      int
		content string
		special bool
	}
	var adds []addSpec
	for i, tok := range tokens {
		typ := int64(1)
		if i < len(types) {
			typ = types[i]
		}
		switch typ {
		case 1, 6: // normal / byte token
			vocab[tok] = i
		case 2, 3: // unknown / control
			adds = append(adds, addSpec{id: i, content: tok, special: true})
		case 4: // user-defined
			adds = append(adds, addSpec{id: i, content: tok, special: false})
		case 5: // unused padding slot
		default:
			vocab[tok] = i
		}
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("GGUF tokenizer has no normal tokens")
	}
	bpe := newBPEModelFromParts(vocab, merges, false, false, false, "")

	t := &Tokenizer{
		dir:            filepath.Dir(g.path),
		vocab:          vocab,
		bpe:            bpe,
		addedByID:      make(map[int]*addedToken),
		addedByContent: make(map[string]*addedToken),
		bosID:          -1,
		eosID:          -1,
		unkID:          -1,
		bosToken:       "",
		eosToken:       "",
	}
	maxID := -1
	for _, id := range vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range adds {
		t.addAddedToken(&addedToken{ID: a.id, Content: a.content, Special: a.special})
		if a.id > maxID {
			maxID = a.id
		}
	}
	t.idToToken = make([]string, maxID+1)
	for tok, id := range vocab {
		if id >= 0 && id < len(t.idToToken) {
			t.idToToken[id] = tok
		}
	}
	for _, a := range t.added {
		if a.ID >= 0 && a.ID < len(t.idToToken) {
			t.idToToken[a.ID] = a.Content
		}
	}

	if pcfg.normalizerNFC {
		t.normalizer = normalizerFunc(func(s string) string { return norm.NFC.String(s) })
	}
	if pcfg.gpt2Old {
		t.preTokenizer = &byteLevelPreTokenizer{addPrefixSpace: false, useRegex: true}
		t.decoder = decoderFunc(func(tok string) []byte { return byteLevelDecodeToken(tok) })
	} else if pcfg.regex != "" {
		pat, err := compileGGUFRegex(pcfg.regex)
		if err != nil {
			return nil, fmt.Errorf("compile GGUF pre-tokenizer regex: %w", err)
		}
		split := &splitPreTokenizer{pat: pat, behavior: pcfg.splitBehavior, invert: pcfg.splitInvert}
		var stages []preTokenizer
		stages = append(stages, split)
		if pcfg.byteLevel {
			stages = append(stages, &byteLevelPreTokenizer{addPrefixSpace: false, useRegex: false})
		}
		t.preTokenizer = preTokenizerFunc(func(s string, atStart bool) []string {
			pieces := []string{s}
			for si, st := range stages {
				next := make([]string, 0, len(pieces))
				for pi, p := range pieces {
					if p == "" {
						continue
					}
					next = append(next, st.preTokenize(p, atStart && si == 0 && pi == 0)...)
				}
				pieces = next
			}
			return pieces
		})
		t.decoder = decoderFunc(func(tok string) []byte { return byteLevelDecodeToken(tok) })
	}

	// Special token IDs and names.
	getID := func(key string) int {
		if id, ok := g.getInt(key); ok && id >= 0 && id < len(tokens) {
			return id
		}
		return -1
	}
	if id := getID("tokenizer.ggml.bos_token_id"); id >= 0 {
		t.bosID = id
		t.bosToken = tokens[id]
	}
	if id := getID("tokenizer.ggml.eos_token_id"); id >= 0 {
		t.eosID = id
		t.eosToken = tokens[id]
		t.eosIDs = []int{id}
	}
	if id := getID("tokenizer.ggml.unknown_token_id"); id >= 0 {
		t.unkID = id
	}

	addBOS := pcfg.defaultAddBOS
	if v, ok := g.getBool("tokenizer.ggml.add_bos_token"); ok {
		addBOS = v
	}
	addEOS := false
	if v, ok := g.getBool("tokenizer.ggml.add_eos_token"); ok {
		addEOS = v
	}
	if addBOS || addEOS {
		var items [][]int
		if addBOS && t.bosID >= 0 {
			items = append(items, []int{t.bosID})
		}
		items = append(items, nil)
		if addEOS && t.eosID >= 0 {
			items = append(items, []int{t.eosID})
		}
		t.postProcessor = &templatePostProcessor{items: items}
	}

	if tmpl, ok := g.getString("tokenizer.chat_template"); ok && strings.TrimSpace(tmpl) != "" {
		t.chatTemplate = tmpl
	}
	t.finalizeAddedTokens()
	return t, nil
}

// llamaTokenizerFromGGUF builds a SentencePiece-style BPE tokenizer from GGUF
// metadata (tokenizer.ggml.model = "llama"). Token scores define merge
// priority, which matches the exported tokenizer.json merge order for
// Mistral and Phi-3/Phi-3.5 checkpoints.
func llamaTokenizerFromGGUF(g *ggufFile) (*Tokenizer, error) {
	arch, _ := g.getString("general.architecture")
	name, _ := g.getString("general.name")
	lowerName := strings.ToLower(name)
	if arch == "gemma2" || arch == "gemma3" || strings.Contains(lowerName, "gemma") {
		return nil, fmt.Errorf("GGUF SentencePiece tokenizer metadata for Gemma is not reconstructed directly; place a tokenizer.json next to the GGUF file or load the tokenizer from the original Hugging Face repository")
	}
	tokens, ok := g.getStrings("tokenizer.ggml.tokens")
	if !ok || len(tokens) == 0 {
		return nil, fmt.Errorf("GGUF tokenizer metadata is missing tokenizer.ggml.tokens")
	}
	types, _ := ggufIntArray(g, "tokenizer.ggml.token_type")
	scoresRaw, ok := g.meta["tokenizer.ggml.scores"]
	if !ok {
		return nil, fmt.Errorf("GGUF tokenizer metadata is missing tokenizer.ggml.scores")
	}
	var scores []float64
	switch x := scoresRaw.v.(type) {
	case []float64:
		scores = x
	default:
		return nil, fmt.Errorf("GGUF tokenizer scores have unsupported type")
	}
	if len(scores) != len(tokens) {
		return nil, fmt.Errorf("GGUF tokenizer has %d tokens but %d scores", len(tokens), len(scores))
	}

	isPhi3 := arch == "phi3"
	isMistral := arch == "llama" && (strings.Contains(lowerName, "mistral") || strings.Contains(lowerName, "ministral"))

	vocab := make(map[string]int, len(tokens))
	idToken := make([]string, len(tokens))
	type addSpec struct {
		id      int
		content string
		special bool
		rstrip  bool
	}
	var adds []addSpec
	for i, tok := range tokens {
		typ := int64(1)
		if i < len(types) {
			typ = types[i]
		}
		switch typ {
		case 1, 6: // normal / byte fallback token
			vocab[tok] = i
			idToken[i] = tok
		case 2, 3: // unknown / control
			rstrip := false
			if isPhi3 && (strings.HasPrefix(tok, "<|") || tok == "</s>") && tok != "<|endoftext|>" {
				rstrip = true
			}
			adds = append(adds, addSpec{id: i, content: tok, special: true, rstrip: rstrip})
		case 4: // user-defined
			rstrip := false
			if isPhi3 && strings.HasPrefix(tok, "<|") && tok != "<|endoftext|>" {
				rstrip = true
			}
			adds = append(adds, addSpec{id: i, content: tok, special: false, rstrip: rstrip})
		case 5: // unused padding slot
		default:
			vocab[tok] = i
			idToken[i] = tok
		}
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("GGUF tokenizer has no normal tokens")
	}

	bpe := newScoreBPEFromParts(vocab, scores, idToken, true, true, "<unk>")
	t := &Tokenizer{
		dir:            filepath.Dir(g.path),
		vocab:          vocab,
		bpe:            bpe,
		addedByID:      make(map[int]*addedToken),
		addedByContent: make(map[string]*addedToken),
		bosID:          -1,
		eosID:          -1,
		unkID:          -1,
	}
	maxID := -1
	for _, id := range vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range adds {
		t.addAddedToken(&addedToken{ID: a.id, Content: a.content, Special: a.special, Rstrip: a.rstrip})
		if a.id > maxID {
			maxID = a.id
		}
	}
	t.idToToken = make([]string, maxID+1)
	for tok, id := range vocab {
		if id >= 0 && id < len(t.idToToken) {
			t.idToToken[id] = tok
		}
	}
	for _, a := range t.added {
		if a.ID >= 0 && a.ID < len(t.idToToken) {
			t.idToToken[a.ID] = a.Content
		}
	}

	if isPhi3 {
		// SentencePiece-style normalizer: prepend ▁ and replace spaces.
		t.normalizer = normalizerFunc(func(s string) string {
			return "▁" + strings.ReplaceAll(s, " ", "▁")
		})
	} else if isMistral || arch == "llama" || arch == "nanbeige" {
		t.preTokenizer = &metaspacePreTokenizer{replacement: "▁", prependScheme: "first"}
	} else {
		return nil, fmt.Errorf("unsupported GGUF llama-tokenizer architecture %q", arch)
	}

	decRes, err := parseDecoder(json.RawMessage(`{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}`))
	if err != nil {
		return nil, err
	}
	t.decoder = decRes.tok
	t.decoderFinalize = decRes.finalize
	if decRes.strip {
		t.stripContent = decRes.stripData
		t.stripStart = decRes.stripFrom
		t.stripStop = decRes.stripTo
	}

	getID := func(key string) int {
		if id, ok := g.getInt(key); ok && id >= 0 && id < len(tokens) {
			return id
		}
		return -1
	}
	if id := getID("tokenizer.ggml.bos_token_id"); id >= 0 {
		t.bosID = id
		t.bosToken = tokens[id]
	}
	if id := getID("tokenizer.ggml.eos_token_id"); id >= 0 {
		t.eosID = id
		t.eosToken = tokens[id]
		t.eosIDs = []int{id}
	}
	if id := getID("tokenizer.ggml.unknown_token_id"); id >= 0 {
		t.unkID = id
	}

	addBOS := false
	if v, ok := g.getBool("tokenizer.ggml.add_bos_token"); ok {
		addBOS = v
	}
	addEOS := false
	if v, ok := g.getBool("tokenizer.ggml.add_eos_token"); ok {
		addEOS = v
	}
	if addBOS || addEOS {
		var items [][]int
		if addBOS && t.bosID >= 0 {
			items = append(items, []int{t.bosID})
		}
		items = append(items, nil)
		if addEOS && t.eosID >= 0 {
			items = append(items, []int{t.eosID})
		}
		t.postProcessor = &templatePostProcessor{items: items}
	}
	if tmpl, ok := g.getString("tokenizer.chat_template"); ok && strings.TrimSpace(tmpl) != "" {
		t.chatTemplate = tmpl
	}
	t.finalizeAddedTokens()
	return t, nil
}
