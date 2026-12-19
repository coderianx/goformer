package goformer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Message is a single chat message used by chat templates.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	Name    string `json:"name,omitempty"`
}

// Tokenizer converts between text and token IDs and renders chat templates.
// It is loaded from a Hugging Face fast-tokenizer (tokenizer.json) and is safe
// for concurrent use.
type Tokenizer struct {
	dir string

	vocab     map[string]int
	idToToken []string
	bpe       *bpeModel

	added          []*addedToken
	addedByID      map[int]*addedToken
	addedByContent map[string]*addedToken
	addedByFirst   [256][]*addedToken

	normalizer      normalizer
	preTokenizer    preTokenizer
	postProcessor   postProcessor
	decoder         tokenDecoder
	decoderFinalize decoderFinalizer
	stripContent    []byte
	stripStart      int
	stripStop       int

	bosToken string
	eosToken string
	bosID    int
	eosID    int
	eosIDs   []int
	unkID    int

	cleanUpSpaces bool

	chatTemplate string
}

type addedToken struct {
	ID         int
	Content    string
	Special    bool
	Lstrip     bool
	Rstrip     bool
	SingleWord bool
	Normalized bool
}

// LoadTokenizer loads a tokenizer by Hugging Face model ID, or from a local
// directory containing tokenizer.json. It is equivalent to
// AutoTokenizer.FromPretrained.
func LoadTokenizer(modelID string, opts ...LoadOption) (*Tokenizer, error) {
	cfg := defaultLoadConfig()
	for _, o := range opts {
		if o != nil {
			o(cfg)
		}
	}
	if filePath, isFile, err := localGGUFFileInput(modelID); err != nil {
		return nil, err
	} else if isFile {
		if localFileExists(filepath.Dir(filePath), "tokenizer.json") {
			return loadTokenizerFromDir(filepath.Dir(filePath))
		}
		return loadGGUFTokenizerFile(filePath)
	}
	dir, local, err := resolveModelDir(modelID, cfg)
	if err != nil {
		return nil, err
	}
	if cfg.ggufFile != "" {
		ggufPath, safe, err := resolveGGUFFilePath(dir, cfg.ggufFile)
		if err != nil {
			return nil, err
		}
		if !local {
			files := []remoteFile{
				{name: safe},
				{name: "tokenizer.json", optional: true},
				{name: "tokenizer_config.json", optional: true},
				{name: "chat_template.jinja", optional: true},
				{name: "chat_template.json", optional: true},
			}
			if err := cfg.ensureFiles(dir, modelID, files); err != nil {
				return nil, err
			}
		}
		// Prefer a real tokenizer.json when it exists next to the GGUF file
		// (for example the original repository files); otherwise synthesize
		// from GGUF tokenizer metadata.
		if localFileExists(dir, "tokenizer.json") {
			return loadTokenizerFromDir(dir)
		}
		if !localFileExists(dir, safe) {
			return nil, fmt.Errorf("GGUF file not found: %s", ggufPath)
		}
		return loadGGUFTokenizerFile(ggufPath)
	}
	if !local {
		files := []remoteFile{
			{name: "tokenizer.json"},
			{name: "tokenizer_config.json", optional: true},
			{name: "chat_template.jinja", optional: true},
			{name: "chat_template.json", optional: true},
		}
		if err := cfg.ensureFiles(dir, modelID, files); err != nil {
			return nil, err
		}
		return loadTokenizerFromDir(dir)
	}
	if localFileExists(dir, "tokenizer.json") {
		return loadTokenizerFromDir(dir)
	}
	name, err := singleLocalGGUF(dir)
	if err != nil {
		return nil, err
	}
	if name != "" {
		return loadGGUFTokenizerFile(filepath.Join(dir, name))
	}
	return loadTokenizerFromDir(dir)
}

func loadTokenizerFromDir(dir string) (*Tokenizer, error) {
	tokPath := filepath.Join(dir, "tokenizer.json")
	if !localFileExists(dir, "tokenizer.json") {
		return nil, fmt.Errorf("tokenizer.json not found in %s (only fast tokenizers with tokenizer.json are supported)", dir)
	}
	raw, err := os.ReadFile(tokPath)
	if err != nil {
		return nil, err
	}
	var tj tokenizerFileJSON
	if err := json.Unmarshal(raw, &tj); err != nil {
		return nil, fmt.Errorf("parse %s: %w", tokPath, err)
	}

	t := &Tokenizer{
		dir:            dir,
		addedByID:      make(map[int]*addedToken),
		addedByContent: make(map[string]*addedToken),
		bosID:          -1,
		eosID:          -1,
		unkID:          -1,
	}

	// Parse the BPE model first: it provides the base vocabulary.
	bpe, err := parseBPEModel(tj.Model)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	t.bpe = bpe
	t.vocab = bpe.vocab

	// Added / special tokens from tokenizer.json.
	for _, at := range tj.AddedTokens {
		t.addAddedToken(&addedToken{
			ID: at.ID, Content: at.Content, Special: at.Special,
			Lstrip: at.Lstrip, Rstrip: at.Rstrip, SingleWord: at.SingleWord, Normalized: at.Normalized,
		})
	}

	// Optional tokenizer_config.json: extra special tokens, bos/eos, chat template.
	var tc tokenizerConfigJSON
	haveTokConfig := false
	if localFileExists(dir, "tokenizer_config.json") {
		if err := readJSONFile(filepath.Join(dir, "tokenizer_config.json"), &tc); err != nil {
			return nil, err
		}
		haveTokConfig = true
		for idStr, dec := range tc.AddedTokensDecoder {
			var id int
			if _, err := fmt.Sscanf(idStr, "%d", &id); err != nil {
				continue
			}
			if dec.ID != 0 && dec.ID != id {
				id = dec.ID
			}
			if _, exists := t.addedByID[id]; exists {
				continue
			}
			if _, exists := t.addedByContent[dec.Content]; exists {
				continue
			}
			t.addAddedToken(&addedToken{
				ID: id, Content: dec.Content, Special: dec.Special,
				Lstrip: dec.Lstrip, Rstrip: dec.Rstrip, SingleWord: dec.SingleWord, Normalized: dec.Normalized,
			})
		}
	}

	// Build the ID -> token table (large enough for base vocab and added tokens).
	maxID := -1
	for _, id := range t.vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range t.added {
		if a.ID > maxID {
			maxID = a.ID
		}
	}
	t.idToToken = make([]string, maxID+1)
	for tok, id := range t.vocab {
		if id >= 0 {
			t.idToToken[id] = tok
		}
	}
	for _, a := range t.added {
		if a.ID >= 0 && a.ID < len(t.idToToken) {
			t.idToToken[a.ID] = a.Content
		}
	}

	// Tokenizer components.
	if t.normalizer, err = parseNormalizer(tj.Normalizer); err != nil {
		return nil, fmt.Errorf("tokenizer.json normalizer: %w", err)
	}
	if t.preTokenizer, err = parsePreTokenizer(tj.PreTokenizer); err != nil {
		return nil, fmt.Errorf("tokenizer.json pre_tokenizer: %w", err)
	}
	if t.postProcessor, err = parsePostProcessor(tj.PostProcessor); err != nil {
		return nil, fmt.Errorf("tokenizer.json post_processor: %w", err)
	}
	decRes, err := parseDecoder(tj.Decoder)
	if err != nil {
		return nil, fmt.Errorf("tokenizer.json decoder: %w", err)
	}
	t.decoder = decRes.tok
	t.decoderFinalize = decRes.finalize
	if decRes.strip {
		t.stripContent = decRes.stripData
		t.stripStart = decRes.stripFrom
		t.stripStop = decRes.stripTo
	}

	// Special token metadata from tokenizer_config.json.
	if haveTokConfig {
		t.bosToken = tokenRefString(tc.BosToken)
		t.eosToken = tokenRefString(tc.EosToken)
		if tc.CleanUpTokenizationSpaces != nil {
			t.cleanUpSpaces = *tc.CleanUpTokenizationSpaces
		}
		if unk := tokenRefString(tc.UnkToken); unk != "" {
			if id, ok := t.TokenToID(unk); ok {
				t.unkID = id
			}
		}
		// The raw tokenizer.json usually marks the unk token as well.
		if t.unkID < 0 && bpe.unkToken != "" {
			if id, ok := t.TokenToID(bpe.unkToken); ok {
				t.unkID = id
			}
		}
	}
	if t.unkID < 0 && bpe.unkToken != "" {
		if id, ok := t.TokenToID(bpe.unkToken); ok {
			t.unkID = id
		}
	}
	if t.bosToken != "" {
		if id, ok := t.TokenToID(t.bosToken); ok {
			t.bosID = id
		}
	}
	if t.eosToken != "" {
		if id, ok := t.TokenToID(t.eosToken); ok {
			t.eosID = id
			t.eosIDs = []int{id}
		}
	}

	// Chat template: prefer the standalone jinja file, then tokenizer_config.json,
	// then chat_template.json.
	t.chatTemplate = loadChatTemplate(dir, &tc, haveTokConfig)
	t.finalizeAddedTokens()
	return t, nil
}

func (t *Tokenizer) addAddedToken(a *addedToken) {
	t.added = append(t.added, a)
	t.addedByID[a.ID] = a
	t.addedByContent[a.Content] = a
}

func (t *Tokenizer) finalizeAddedTokens() {
	// Longest tokens first so that matching picks the longest added token.
	sort.SliceStable(t.added, func(i, j int) bool {
		if len(t.added[i].Content) != len(t.added[j].Content) {
			return len(t.added[i].Content) > len(t.added[j].Content)
		}
		return t.added[i].ID < t.added[j].ID
	})
	for b := range t.addedByFirst {
		t.addedByFirst[b] = nil
	}
	for _, a := range t.added {
		if a.Content == "" {
			continue
		}
		t.addedByFirst[a.Content[0]] = append(t.addedByFirst[a.Content[0]], a)
	}
}

type tokenizerConfigJSON struct {
	BosToken                  json.RawMessage           `json:"bos_token"`
	EosToken                  json.RawMessage           `json:"eos_token"`
	PadToken                  json.RawMessage           `json:"pad_token"`
	UnkToken                  json.RawMessage           `json:"unk_token"`
	ChatTemplate              json.RawMessage           `json:"chat_template"`
	AddedTokensDecoder        map[string]addedTokenJSON `json:"added_tokens_decoder"`
	CleanUpTokenizationSpaces *bool                     `json:"clean_up_tokenization_spaces"`
}

// tokenRefString extracts the textual token from a tokenizer_config token field,
// which may be a plain string, {"content": "..."} or null.
func tokenRefString(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var obj struct {
		Content string `json:"content"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil {
		return obj.Content
	}
	return ""
}

func loadChatTemplate(dir string, tc *tokenizerConfigJSON, haveTokConfig bool) string {
	if p := filepath.Join(dir, "chat_template.jinja"); localFileExists(dir, "chat_template.jinja") {
		if b, err := os.ReadFile(p); err == nil {
			if s := strings.TrimSpace(string(b)); s != "" {
				return string(b)
			}
		}
	}
	if haveTokConfig {
		if s := chatTemplateFromRaw(tc.ChatTemplate); s != "" {
			return s
		}
	}
	if localFileExists(dir, "chat_template.json") {
		var cj struct {
			ChatTemplate json.RawMessage `json:"chat_template"`
		}
		if err := readJSONFile(filepath.Join(dir, "chat_template.json"), &cj); err == nil {
			if s := chatTemplateFromRaw(cj.ChatTemplate); s != "" {
				return s
			}
		}
	}
	return ""
}

func chatTemplateFromRaw(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s
	}
	var entries []struct {
		Name     string `json:"name"`
		Template string `json:"template"`
	}
	if err := json.Unmarshal(raw, &entries); err == nil && len(entries) > 0 {
		for _, e := range entries {
			if e.Name == "default" {
				return e.Template
			}
		}
		return entries[0].Template
	}
	return ""
}

// ChatTemplate returns the raw chat template (Jinja) of the tokenizer.
func (t *Tokenizer) ChatTemplate() string { return t.chatTemplate }

// VocabSize returns the number of token IDs known to the tokenizer
// (including added tokens).
func (t *Tokenizer) VocabSize() int { return len(t.idToToken) }

// BOSTokenID returns the beginning-of-sequence token ID, or -1 if none.
func (t *Tokenizer) BOSTokenID() int { return t.bosID }

// EOSTokenID returns the end-of-sequence token ID, or -1 if none.
func (t *Tokenizer) EOSTokenID() int { return t.eosID }

// EOSIDs returns all end-of-sequence token IDs configured on the tokenizer.
func (t *Tokenizer) EOSIDs() []int {
	out := make([]int, len(t.eosIDs))
	copy(out, t.eosIDs)
	return out
}

// TokenToID looks up the ID of a token string (vocabulary or added token).
func (t *Tokenizer) TokenToID(token string) (int, bool) {
	if a, ok := t.addedByContent[token]; ok {
		return a.ID, true
	}
	id, ok := t.vocab[token]
	return id, ok
}

// IDToToken returns the string form of a token ID.
func (t *Tokenizer) IDToToken(id int) (string, bool) {
	if a, ok := t.addedByID[id]; ok {
		return a.Content, true
	}
	if id >= 0 && id < len(t.idToToken) && t.idToToken[id] != "" {
		return t.idToToken[id], true
	}
	return "", false
}

// EncodeOption configures Encode.
type EncodeOption func(*encodeConfig)

type encodeConfig struct {
	addSpecialTokens bool
}

// WithAddSpecialTokens controls whether the tokenizer's post-processor adds
// special tokens (such as BOS) while encoding. Defaults to true.
func WithAddSpecialTokens(add bool) EncodeOption {
	return func(c *encodeConfig) { c.addSpecialTokens = add }
}

// Encode converts text into token IDs.
func (t *Tokenizer) Encode(text string, opts ...EncodeOption) []int {
	cfg := encodeConfig{addSpecialTokens: true}
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	return t.encode(text, cfg.addSpecialTokens)
}

type textChunk struct {
	text  string
	added *addedToken
}

func (t *Tokenizer) matchAddedToken(text string, i int) (*addedToken, int) {
	cands := t.addedByFirst[text[i]]
	for _, a := range cands {
		if !strings.HasPrefix(text[i:], a.Content) {
			continue
		}
		if a.SingleWord {
			if i > 0 {
				r, _ := utf8.DecodeLastRuneInString(text[:i])
				if unicode.IsLetter(r) || unicode.IsNumber(r) {
					continue
				}
			}
			if end := i + len(a.Content); end < len(text) {
				r, _ := utf8.DecodeRuneInString(text[end:])
				if unicode.IsLetter(r) || unicode.IsNumber(r) {
					continue
				}
			}
		}
		return a, len(a.Content)
	}
	return nil, 0
}

// splitAdded splits text into normal chunks and added-token chunks.
func (t *Tokenizer) splitAdded(text string) []textChunk {
	if len(t.added) == 0 {
		return []textChunk{{text: text}}
	}
	var chunks []textChunk
	var normal strings.Builder
	flush := func() {
		if normal.Len() > 0 {
			chunks = append(chunks, textChunk{text: normal.String()})
			normal.Reset()
		}
	}
	i := 0
	for i < len(text) {
		if a, n := t.matchAddedToken(text, i); a != nil {
			if a.Lstrip {
				trimmed := strings.TrimRightFunc(normal.String(), unicode.IsSpace)
				normal.Reset()
				normal.WriteString(trimmed)
			}
			flush()
			chunks = append(chunks, textChunk{added: a})
			i += n
			if a.Rstrip {
				for i < len(text) {
					r, sz := utf8.DecodeRuneInString(text[i:])
					if !unicode.IsSpace(r) {
						break
					}
					i += sz
				}
			}
			continue
		}
		r, sz := utf8.DecodeRuneInString(text[i:])
		normal.WriteRune(r)
		i += sz
	}
	flush()
	return chunks
}

func (t *Tokenizer) encode(text string, addSpecialTokens bool) []int {
	if text == "" {
		if addSpecialTokens && t.postProcessor != nil {
			return t.postProcessor.process(nil)
		}
		return nil
	}
	ids := make([]int, 0, len(text)/3+8)
	atStart := true // the next normal chunk starts at the beginning of the input
	for _, ch := range t.splitAdded(text) {
		if ch.added != nil {
			atStart = false
			ids = append(ids, ch.added.ID)
			continue
		}
		normText := ch.text
		if t.normalizer != nil {
			normText = t.normalizer.normalize(normText)
		}
		if normText == "" {
			continue
		}
		var pieces []string
		if t.preTokenizer != nil {
			pieces = t.preTokenizer.preTokenize(normText, atStart)
		} else {
			pieces = []string{normText}
		}
		atStart = false
		for _, p := range pieces {
			if p == "" {
				continue
			}
			ids = t.bpe.tokenize(p, ids, t.unkID)
		}
	}
	if addSpecialTokens && t.postProcessor != nil {
		ids = t.postProcessor.process(ids)
	}
	return ids
}

// DecodeOption configures Decode.
type DecodeOption func(*decodeConfig)

type decodeConfig struct {
	skipSpecialTokens bool
}

// WithSkipSpecialTokens controls whether special tokens are omitted from the
// decoded text. Defaults to false (like Hugging Face tokenizers).
func WithSkipSpecialTokens(skip bool) DecodeOption {
	return func(c *decodeConfig) { c.skipSpecialTokens = skip }
}

// Decode converts token IDs back into text.
func (t *Tokenizer) Decode(ids []int, opts ...DecodeOption) string {
	cfg := decodeConfig{}
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	b := t.decodeBytes(ids, cfg.skipSpecialTokens)
	if t.decoderFinalize != nil {
		b = t.decoderFinalize(b)
	}
	s := string(b)
	if !utf8.ValidString(s) {
		s = strings.ToValidUTF8(s, "\uFFFD")
	}
	if t.cleanUpSpaces {
		s = cleanUpTokenizationSpaces(s)
	}
	return s
}

func cleanUpTokenizationSpaces(s string) string {
	return strings.NewReplacer(
		" .", ".",
		" ?", "?",
		" !", "!",
		" ,", ",",
		" ' ", "'",
		" n't", "n't",
		" 'm", "'m",
		" 's", "'s",
		" 've", "'ve",
		" 're", "'re",
	).Replace(s)
}

func (t *Tokenizer) appendDecodedToken(out []byte, id int, skipSpecial bool) []byte {
	if a, ok := t.addedByID[id]; ok && a.Special {
		if skipSpecial {
			return out
		}
		// Special tokens are emitted verbatim, bypassing the decoder.
		return append(out, a.Content...)
	}
	var tok string
	if a, ok := t.addedByID[id]; ok {
		// Non-special added tokens are decoded like regular vocabulary tokens
		// (for example Gemma tokenizers register some learned tokens such as
		// "▁▁" as non-special added tokens).
		tok = a.Content
	} else {
		if id < 0 || id >= len(t.idToToken) {
			return out
		}
		tok = t.idToToken[id]
		if tok == "" {
			return out
		}
	}
	if t.decoder != nil {
		return append(out, t.decoder.decodeToken(tok)...)
	}
	return append(out, tok...)
}

func (t *Tokenizer) decodeBytes(ids []int, skipSpecial bool) []byte {
	out := make([]byte, 0, len(ids)*3)
	for _, id := range ids {
		out = t.appendDecodedToken(out, id, skipSpecial)
	}
	return out
}

// textStreamDecoder incrementally decodes token IDs, holding back incomplete
// UTF-8 sequences until they are completed by following tokens. Invalid byte
// sequences are rendered as U+FFFD replacement characters. A leading Strip
// decoder (e.g. SentencePiece-style tokenizers) is applied incrementally.
type textStreamDecoder struct {
	t           *Tokenizer
	skipSpecial bool
	pending     []byte

	prefixStripped int
	prefixDone     bool
}

func (d *textStreamDecoder) add(id int) string {
	d.pending = d.t.appendDecodedToken(d.pending, id, d.skipSpecial)
	return d.decode(false)
}

func (d *textStreamDecoder) flush() string {
	return d.decode(true)
}

// stripLeading removes up to stripStart leading copies of the tokenizer's
// strip content from the start of the stream.
func (d *textStreamDecoder) stripLeading(b []byte, final bool) ([]byte, bool) {
	content := d.t.stripContent
	if d.prefixDone || len(content) == 0 || d.t.stripStart == 0 {
		d.prefixDone = true
		return b, true
	}
	for d.prefixStripped < d.t.stripStart {
		if len(b) == 0 {
			if final {
				d.prefixDone = true
				break
			}
			return b, false // wait for more bytes
		}
		if len(b) < len(content) && bytes.HasPrefix(content, b) && !final {
			return b, false
		}
		if bytes.HasPrefix(b, content) {
			b = b[len(content):]
			d.prefixStripped++
			continue
		}
		// Stream does not start with the strip content: stop trying.
		d.prefixStripped = d.t.stripStart
		break
	}
	d.prefixDone = true
	return b, true
}

func (d *textStreamDecoder) decode(final bool) string {
	b := d.pending
	if len(b) == 0 {
		if final {
			d.pending = nil
		}
		return ""
	}
	// Apply a leading Strip incrementally so streaming matches Decode.
	if stripped, ready := d.stripLeading(b, final); !ready {
		d.pending = b
		return ""
	} else {
		b = stripped
	}
	if len(b) == 0 {
		d.pending = d.pending[:0]
		return ""
	}
	stripContent := d.t.stripContent
	hasStripTail := d.t.stripStop > 0 && len(stripContent) > 0
	if final && hasStripTail {
		for i := 0; i < d.t.stripStop; i++ {
			if bytes.HasSuffix(b, stripContent) {
				b = b[:len(b)-len(stripContent)]
			} else {
				break
			}
		}
		if len(b) == 0 {
			d.pending = d.pending[:0]
			return ""
		}
	}
	work := b
	var hold []byte
	if !final && hasStripTail {
		// Hold back enough trailing bytes that a trailing Strip can still be
		// applied when the stream ends; otherwise already-emitted text could
		// not be retracted.
		maxTail := d.t.stripStop * len(stripContent)
		if len(work) > maxTail {
			cut := len(work) - maxTail
			hold = work[cut:]
			work = work[:cut]
		} else {
			hold = work
			work = nil
		}
	}
	var sb strings.Builder
	i := 0
	for i < len(work) {
		c := work[i]
		if c < utf8.RuneSelf {
			sb.WriteByte(c)
			i++
			continue
		}
		if !utf8.FullRune(work[i:]) {
			if !final {
				break
			}
			// Incomplete trailing sequence: replace it like Decode does.
			sb.WriteString(strings.ToValidUTF8(string(work[i:]), "\uFFFD"))
			i = len(work)
			break
		}
		r, sz := utf8.DecodeRune(work[i:])
		if r == utf8.RuneError && sz == 1 {
			// Consume a maximal run of invalid bytes and emit one replacement.
			j := i
			for j < len(work) {
				if work[j] < utf8.RuneSelf || !utf8.FullRune(work[j:]) {
					break
				}
				r2, sz2 := utf8.DecodeRune(work[j:])
				if r2 != utf8.RuneError || sz2 != 1 {
					break
				}
				j++
			}
			sb.WriteRune(utf8.RuneError)
			i = j
			continue
		}
		sb.Write(work[i : i+sz])
		i += sz
	}
	rem := work[i:]
	if len(rem) > 0 || len(hold) > 0 {
		next := make([]byte, 0, len(rem)+len(hold))
		next = append(next, rem...)
		next = append(next, hold...)
		d.pending = next
	} else {
		d.pending = d.pending[:0]
	}
	return sb.String()
}
