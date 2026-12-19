package goformer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/dlclark/regexp2"
	"golang.org/x/text/unicode/norm"
)

// ---------------------------------------------------------------------------
// tokenizer.json structure
// ---------------------------------------------------------------------------

type addedTokenJSON struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	Lstrip     bool   `json:"lstrip"`
	Rstrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
	Special    bool   `json:"special"`
}

type tokenizerFileJSON struct {
	AddedTokens   []addedTokenJSON `json:"added_tokens"`
	Normalizer    json.RawMessage  `json:"normalizer"`
	PreTokenizer  json.RawMessage  `json:"pre_tokenizer"`
	PostProcessor json.RawMessage  `json:"post_processor"`
	Decoder       json.RawMessage  `json:"decoder"`
	Model         json.RawMessage  `json:"model"`
}

type rawComponent struct {
	Type          string            `json:"type"`
	Normalizers   []json.RawMessage `json:"normalizers"`
	Pretokenizers []json.RawMessage `json:"pretokenizers"`
	Decoders      []json.RawMessage `json:"decoders"`
	Processors    []json.RawMessage `json:"processors"`

	Pattern json.RawMessage `json:"pattern"`
	Content *string         `json:"content"`
	Prepend *string         `json:"prepend"`

	Behavior         string `json:"behavior"`
	Invert           bool   `json:"invert"`
	AddPrefixSpace   bool   `json:"add_prefix_space"`
	UseRegex         bool   `json:"use_regex"`
	TrimOffsets      bool   `json:"trim_offsets"`
	IndividualDigits bool   `json:"individual_digits"`

	Replacement   string `json:"replacement"`
	PrependScheme string `json:"prepend_scheme"`
	Split         *bool  `json:"split"`
	Start         *int   `json:"start"`
	Stop          *int   `json:"stop"`

	Single        []postItemJSON              `json:"single"`
	Pair          []postItemJSON              `json:"pair"`
	SpecialTokens map[string]templateTokenRef `json:"special_tokens"`
}

type postItemJSON struct {
	SpecialToken *struct {
		ID string `json:"id"`
	} `json:"SpecialToken"`
	Sequence *struct {
		ID string `json:"id"`
	} `json:"Sequence"`
}

type templateTokenRef struct {
	ID     string   `json:"id"`
	IDs    []int    `json:"ids"`
	Tokens []string `json:"tokens"`
}

type patternJSON struct {
	String *string `json:"String"`
	Regex  *string `json:"Regex"`
}

// ---------------------------------------------------------------------------
// BPE model
// ---------------------------------------------------------------------------

type mergeInfo struct {
	rank   int32
	merged int32
}

type bpeModel struct {
	vocab        map[string]int
	merges       map[[2]int32]mergeInfo
	byteFallback bool
	fuseUnk      bool
	ignoreMerges bool
	unkToken     string
	byteTokenIDs [256]int32

	// scoreMode enables SentencePiece-style merging with GGUF token scores
	// instead of an explicit merge rank table (used by GGUF "llama"
	// tokenizers such as Mistral and Phi-3/3.5).
	scoreMode bool
	scores    []float64
	idToken   []string
}

func parseBPEModel(raw json.RawMessage) (*bpeModel, error) {
	var m struct {
		Type         string            `json:"type"`
		UnkToken     *string           `json:"unk_token"`
		FuseUnk      bool              `json:"fuse_unk"`
		ByteFallback bool              `json:"byte_fallback"`
		IgnoreMerges bool              `json:"ignore_merges"`
		Vocab        map[string]int    `json:"vocab"`
		Merges       []json.RawMessage `json:"merges"`
	}
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("parse model: %w", err)
	}
	if m.Type != "BPE" {
		return nil, fmt.Errorf("unsupported tokenizer model type %q (only BPE is supported)", m.Type)
	}
	if len(m.Vocab) == 0 {
		return nil, fmt.Errorf("BPE model has an empty vocabulary")
	}
	b := &bpeModel{
		vocab:        m.Vocab,
		merges:       make(map[[2]int32]mergeInfo),
		byteFallback: m.ByteFallback,
		fuseUnk:      m.FuseUnk,
		ignoreMerges: m.IgnoreMerges,
	}
	if m.UnkToken != nil {
		b.unkToken = *m.UnkToken
	}
	for i := 0; i < 256; i++ {
		b.byteTokenIDs[i] = -1
	}

	for _, rawMerge := range m.Merges {
		var a, c string
		var pair [2]string
		trimmed := strings.TrimSpace(string(rawMerge))
		if strings.HasPrefix(trimmed, "[") {
			if err := json.Unmarshal(rawMerge, &pair); err != nil {
				return nil, fmt.Errorf("invalid merge entry %s: %w", trimmed, err)
			}
			a, c = pair[0], pair[1]
		} else {
			var s string
			if err := json.Unmarshal(rawMerge, &s); err != nil {
				return nil, fmt.Errorf("invalid merge entry %s: %w", trimmed, err)
			}
			var ok bool
			a, c, ok = strings.Cut(s, " ")
			if !ok {
				return nil, fmt.Errorf("invalid merge entry %q: expected two tokens separated by a space", s)
			}
		}
		idA, okA := b.vocab[a]
		idB, okB := b.vocab[c]
		idM, okM := b.vocab[a+c]
		if !okA || !okB || !okM {
			continue
		}
		key := [2]int32{int32(idA), int32(idB)}
		if _, exists := b.merges[key]; !exists {
			b.merges[key] = mergeInfo{rank: int32(len(b.merges)), merged: int32(idM)}
		}
	}

	for i := 0; i < 256; i++ {
		tok := fmt.Sprintf("<0x%02X>", i)
		if id, ok := b.vocab[tok]; ok {
			b.byteTokenIDs[i] = int32(id)
		}
	}
	return b, nil
}

// newBPEModelFromParts builds a BPE model from a vocabulary and merge strings
// (the same representation as tokenizer.json's BPE model).
func newBPEModelFromParts(vocab map[string]int, merges []string, byteFallback, fuseUnk, ignoreMerges bool, unkToken string) *bpeModel {
	b := &bpeModel{
		vocab:        vocab,
		merges:       make(map[[2]int32]mergeInfo),
		byteFallback: byteFallback,
		fuseUnk:      fuseUnk,
		ignoreMerges: ignoreMerges,
		unkToken:     unkToken,
	}
	for i := 0; i < 256; i++ {
		b.byteTokenIDs[i] = -1
	}
	for _, s := range merges {
		a, c, ok := strings.Cut(s, " ")
		if !ok {
			continue
		}
		idA, okA := vocab[a]
		idB, okB := vocab[c]
		idM, okM := vocab[a+c]
		if !okA || !okB || !okM {
			continue
		}
		key := [2]int32{int32(idA), int32(idB)}
		if _, exists := b.merges[key]; !exists {
			b.merges[key] = mergeInfo{rank: int32(len(b.merges)), merged: int32(idM)}
		}
	}
	for i := 0; i < 256; i++ {
		tok := fmt.Sprintf("<0x%02X>", i)
		if id, ok := vocab[tok]; ok {
			b.byteTokenIDs[i] = int32(id)
		}
	}
	return b
}

// newScoreBPEFromParts builds a SentencePiece-style BPE model that merges the
// adjacent pair whose concatenated token has the highest score. This matches
// Hugging Face BPE merges exported from SentencePiece models when scores are
// decoded from GGUF tokenizer metadata.
func newScoreBPEFromParts(vocab map[string]int, scores []float64, idToken []string, byteFallback, fuseUnk bool, unkToken string) *bpeModel {
	b := &bpeModel{
		vocab:        vocab,
		merges:       make(map[[2]int32]mergeInfo),
		byteFallback: byteFallback,
		fuseUnk:      fuseUnk,
		unkToken:     unkToken,
		scoreMode:    true,
		scores:       scores,
		idToken:      idToken,
	}
	for i := 0; i < 256; i++ {
		b.byteTokenIDs[i] = -1
	}
	for i := 0; i < 256; i++ {
		tok := fmt.Sprintf("<0x%02X>", i)
		if id, ok := vocab[tok]; ok {
			b.byteTokenIDs[i] = int32(id)
		}
	}
	return b
}

func (b *bpeModel) tokenizeScore(syms []int32, dst []int) []int {
	for len(syms) >= 2 {
		bestScore := math.Inf(-1)
		bestPos := -1
		var bestID int32 = -1
		for i := 0; i+1 < len(syms); i++ {
			a, c := syms[i], syms[i+1]
			if int(a) >= len(b.idToken) || int(c) >= len(b.idToken) {
				continue
			}
			sa, sc := b.idToken[a], b.idToken[c]
			if sa == "" || sc == "" {
				continue
			}
			id, ok := b.vocab[sa+sc]
			if !ok || id < 0 || id >= len(b.scores) {
				continue
			}
			score := b.scores[id]
			if score > bestScore {
				bestScore = score
				bestPos = i
				bestID = int32(id)
			}
		}
		if bestPos < 0 {
			break
		}
		syms[bestPos] = bestID
		copy(syms[bestPos+1:], syms[bestPos+2:])
		syms = syms[:len(syms)-1]
	}
	for _, id := range syms {
		dst = append(dst, int(id))
	}
	return dst
}

// tokenize applies the BPE model to one pre-tokenized piece and appends the
// resulting token IDs to dst.
func (b *bpeModel) tokenize(piece string, dst []int, unkID int) []int {
	if piece == "" {
		return dst
	}
	if b.ignoreMerges {
		if id, ok := b.vocab[piece]; ok {
			return append(dst, id)
		}
	}

	// Initial symbols: one per Unicode code point. Unknown characters are
	// either byte-fallback tokens or the unknown token.
	syms := make([]int32, 0, utf8.RuneCountInString(piece))
	for _, r := range piece {
		if id, ok := b.vocab[string(r)]; ok {
			syms = append(syms, int32(id))
			continue
		}
		if b.byteFallback {
			var buf [utf8.UTFMax]byte
			n := utf8.EncodeRune(buf[:], r)
			for _, by := range buf[:n] {
				if id := b.byteTokenIDs[by]; id >= 0 {
					syms = append(syms, id)
				} else if b.unkToken != "" {
					if id, ok := b.vocab[b.unkToken]; ok {
						syms = append(syms, int32(id))
					}
				}
			}
			continue
		}
		if unkID >= 0 {
			syms = append(syms, int32(unkID))
		}
	}
	if len(syms) == 0 {
		return dst
	}

	if b.scoreMode {
		return b.tokenizeScore(syms, dst)
	}

	// Iteratively merge the lowest-rank adjacent pair.
	for len(syms) >= 2 {
		bestRank := int32(1<<31 - 1)
		bestPos := -1
		for i := 0; i+1 < len(syms); i++ {
			if info, ok := b.merges[[2]int32{syms[i], syms[i+1]}]; ok {
				if info.rank < bestRank {
					bestRank = info.rank
					bestPos = i
				}
			}
		}
		if bestPos < 0 {
			break
		}
		pair := [2]int32{syms[bestPos], syms[bestPos+1]}
		merged := b.merges[pair].merged
		w := 0
		for i := 0; i < len(syms); {
			if i+1 < len(syms) && syms[i] == pair[0] && syms[i+1] == pair[1] {
				syms[w] = merged
				w++
				i += 2
			} else {
				syms[w] = syms[i]
				w++
				i++
			}
		}
		syms = syms[:w]
	}
	for _, id := range syms {
		dst = append(dst, int(id))
	}
	return dst
}

// ---------------------------------------------------------------------------
// Byte-level encoding (GPT-2 style bytes <-> unicode mapping)
// ---------------------------------------------------------------------------

var (
	byteLevelEncodeTable [256]rune
	byteLevelDecodeTable [512]int16
)

func init() {
	var bs, cs []int
	for i := 33; i <= 126; i++ {
		bs = append(bs, i)
		cs = append(cs, i)
	}
	for i := 161; i <= 172; i++ {
		bs = append(bs, i)
		cs = append(cs, i)
	}
	for i := 174; i <= 255; i++ {
		bs = append(bs, i)
		cs = append(cs, i)
	}
	var inBS [256]bool
	for _, b := range bs {
		inBS[b] = true
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !inBS[b] {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	for i := range byteLevelDecodeTable {
		byteLevelDecodeTable[i] = -1
	}
	for i, b := range bs {
		byteLevelEncodeTable[b] = rune(cs[i])
		byteLevelDecodeTable[cs[i]] = int16(b)
	}
}

func byteLevelEncode(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) * 2)
	for i := 0; i < len(s); i++ {
		sb.WriteRune(byteLevelEncodeTable[s[i]])
	}
	return sb.String()
}

func byteLevelDecodeToken(tok string) []byte {
	out := make([]byte, 0, len(tok))
	for _, r := range tok {
		if int(r) < len(byteLevelDecodeTable) && byteLevelDecodeTable[r] >= 0 {
			out = append(out, byte(byteLevelDecodeTable[r]))
		} else {
			out = append(out, []byte(string(r))...)
		}
	}
	return out
}

// ---------------------------------------------------------------------------
// Normalizers
// ---------------------------------------------------------------------------

type normalizer interface {
	normalize(string) string
}

type normalizerFunc func(string) string

func (f normalizerFunc) normalize(s string) string { return f(s) }

func parseNormalizer(raw json.RawMessage) (normalizer, error) {
	if isJSONNull(raw) {
		return nil, nil
	}
	var c rawComponent
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	switch c.Type {
	case "NFC":
		return normalizerFunc(func(s string) string { return norm.NFC.String(s) }), nil
	case "NFD":
		return normalizerFunc(func(s string) string { return norm.NFD.String(s) }), nil
	case "NFKC":
		return normalizerFunc(func(s string) string { return norm.NFKC.String(s) }), nil
	case "NFKD":
		return normalizerFunc(func(s string) string { return norm.NFKD.String(s) }), nil
	case "Lowercase":
		return normalizerFunc(func(s string) string { return strings.ToLower(s) }), nil
	case "Strip":
		return normalizerFunc(func(s string) string { return strings.TrimSpace(s) }), nil
	case "Prepend":
		prepend := ""
		if c.Prepend != nil {
			prepend = *c.Prepend
		}
		return normalizerFunc(func(s string) string { return prepend + s }), nil
	case "Replace":
		pat, err := parsePattern(c.Pattern)
		if err != nil {
			return nil, fmt.Errorf("Replace normalizer: %w", err)
		}
		replacement := ""
		if c.Content != nil {
			replacement = *c.Content
		}
		return normalizerFunc(func(s string) string {
			return pat.replace(s, replacement)
		}), nil
	case "Sequence":
		var stages []normalizer
		for _, r := range c.Normalizers {
			n, err := parseNormalizer(r)
			if err != nil {
				return nil, err
			}
			if n != nil {
				stages = append(stages, n)
			}
		}
		return normalizerFunc(func(s string) string {
			for _, st := range stages {
				s = st.normalize(s)
			}
			return s
		}), nil
	default:
		return nil, fmt.Errorf("unsupported normalizer type %q", c.Type)
	}
}

func isJSONNull(raw json.RawMessage) bool {
	t := strings.TrimSpace(string(raw))
	return t == "" || t == "null"
}

// ---------------------------------------------------------------------------
// Patterns and pre-tokenizers
// ---------------------------------------------------------------------------

type patternSpec struct {
	literal   *string
	re        *regexp.Regexp
	re2       *regexp2.Regexp
	regexStr  string
	gpt2Like  bool
	maxDigits int
}

func parsePattern(raw json.RawMessage) (*patternSpec, error) {
	var p patternJSON
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, err
	}
	if p.String != nil {
		if *p.String == "" {
			return nil, fmt.Errorf("empty string pattern is not supported")
		}
		return &patternSpec{literal: p.String}, nil
	}
	if p.Regex != nil {
		rs := *p.Regex
		spec := &patternSpec{regexStr: rs}
		if isGPT2LikePattern(rs) {
			spec.gpt2Like = true
			spec.maxDigits = 1
			if strings.Contains(rs, `\p{N}{1,3}`) {
				spec.maxDigits = 3
			}
			return spec, nil
		}
		re, err := regexp.Compile(rs)
		if err == nil {
			spec.re = re
			return spec, nil
		}
		// Go's regexp (RE2) does not support lookaround or backtracking
		// constructs used by some newer tokenizers (e.g. cl100k/o200k-style
		// patterns). Fall back to the pure Go backtracking engine regexp2.
		re2, err2 := regexp2.Compile(rs, 0)
		if err2 != nil {
			return nil, fmt.Errorf("compile regex %q: %w (and regexp2: %v)", rs, err, err2)
		}
		spec.re2 = re2
		return spec, nil
	}
	return nil, fmt.Errorf("pattern must contain String or Regex")
}

func isGPT2LikePattern(rs string) bool {
	return strings.Contains(rs, `\s+(?!\S)`) &&
		strings.Contains(rs, `\p{L}`) &&
		strings.Contains(rs, `[^\r\n\p{L}\p{N}]?\p{L}+`) &&
		strings.Contains(rs, ` ?[^\s\p{L}\p{N}]+[\r\n]*`) &&
		strings.Contains(rs, `\s*[\r\n]+`)
}

// findAll returns non-overlapping [start,end) byte spans of all matches.
// replacePattern applies a Replace-style substitution using the compiled
// pattern, supporting both stdlib regexp and regexp2 fallback patterns.
func (p *patternSpec) replace(s, replacement string) string {
	if p.literal != nil {
		return strings.ReplaceAll(s, *p.literal, replacement)
	}
	if p.re != nil {
		return p.re.ReplaceAllString(s, replacement)
	}
	if p.re2 != nil {
		out, err := p.re2.Replace(s, replacement, -1, -1)
		if err == nil {
			return out
		}
	}
	return s
}

func (p *patternSpec) findAll(s string) [][2]int {
	if p.literal != nil {
		lit := *p.literal
		var spans [][2]int
		pos := 0
		for pos <= len(s)-len(lit) {
			idx := strings.Index(s[pos:], lit)
			if idx < 0 {
				break
			}
			start := pos + idx
			spans = append(spans, [2]int{start, start + len(lit)})
			pos = start + len(lit)
		}
		return spans
	}
	if p.gpt2Like {
		return scanGPT2Like(s, p.maxDigits)
	}
	if p.re2 != nil {
		return regexp2FindAll(p.re2, s)
	}
	raw := p.re.FindAllStringIndex(s, -1)
	spans := make([][2]int, len(raw))
	for i, m := range raw {
		spans[i] = [2]int{m[0], m[1]}
	}
	return spans
}

// regexp2FindAll returns non-overlapping [start,end) byte spans for all
// matches. regexp2 reports rune indices, so they are converted to byte offsets.
func regexp2FindAll(re *regexp2.Regexp, s string) [][2]int {
	offsets := make([]int, 0, utf8.RuneCountInString(s)+1)
	for i := range s {
		offsets = append(offsets, i)
	}
	offsets = append(offsets, len(s))
	var spans [][2]int
	m, err := re.FindStringMatch(s)
	for err == nil && m != nil {
		startR, endR := m.Index, m.Index+m.Length
		if startR >= 0 && endR >= startR && endR < len(offsets) {
			spans = append(spans, [2]int{offsets[startR], offsets[endR]})
		}
		m, err = re.FindNextMatch(m)
	}
	return spans
}

// scanGPT2Like implements the GPT-2 / Llama-3 style pre-tokenization regex
// used by transformers tokenizers:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//	 ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// Go's regexp (RE2) does not support negative lookahead, so the scanner below
// reproduces the regex searching semantics by hand. maxDigits is the maximum
// number of digits consumed by the digit branch (1 for Qwen, 3 for Llama 3).
func scanGPT2Like(s string, maxDigits int) [][2]int {
	var spans [][2]int
	for i := 0; i < len(s); {
		n := matchGPT2LikeAt(s, i, maxDigits)
		if n > 0 {
			spans = append(spans, [2]int{i, i + n})
			i += n
			continue
		}
		_, sz := utf8.DecodeRuneInString(s[i:])
		if sz == 0 {
			break
		}
		i += sz
	}
	return spans
}

func asciiFoldEqual(a, b string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := 0; i < len(a); i++ {
		ca, cb := a[i], b[i]
		if ca >= 'A' && ca <= 'Z' {
			ca += 'a' - 'A'
		}
		if cb >= 'A' && cb <= 'Z' {
			cb += 'a' - 'A'
		}
		if ca != cb {
			return false
		}
	}
	return true
}

func isLetterRune(r rune) bool { return unicode.IsLetter(r) }
func isNumberRune(r rune) bool { return unicode.IsNumber(r) }
func isSpaceRune(r rune) bool  { return unicode.IsSpace(r) }
func isOtherRune(r rune) bool {
	return !isSpaceRune(r) && !isLetterRune(r) && !isNumberRune(r)
}

func matchGPT2LikeAt(s string, i, maxDigits int) int {
	r, sz := utf8.DecodeRuneInString(s[i:])
	if sz == 0 {
		return 0
	}

	// 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
	if r == '\'' {
		rest := s[i+1:]
		for _, c := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
			if len(rest) >= len(c) && asciiFoldEqual(rest[:len(c)], c) {
				return 1 + len(c)
			}
		}
	}

	// 2. [^\r\n\p{L}\p{N}]?\p{L}+
	if isLetterRune(r) {
		j := i
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !isLetterRune(rj) {
				break
			}
			j += szj
		}
		return j - i
	}
	if r != '\r' && r != '\n' && !isNumberRune(r) {
		r2, sz2 := utf8.DecodeRuneInString(s[i+sz:])
		if sz2 > 0 && isLetterRune(r2) {
			j := i + sz
			for j < len(s) {
				rj, szj := utf8.DecodeRuneInString(s[j:])
				if !isLetterRune(rj) {
					break
				}
				j += szj
			}
			return j - i
		}
	}

	// 3. \p{N}{1,maxDigits}
	if isNumberRune(r) {
		j := i
		count := 0
		for j < len(s) && count < maxDigits {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !isNumberRune(rj) {
				break
			}
			j += szj
			count++
		}
		return j - i
	}

	// 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
	otherStart := -1
	if isOtherRune(r) {
		otherStart = i
	} else if r == ' ' {
		r2, sz2 := utf8.DecodeRuneInString(s[i+sz:])
		if sz2 > 0 && isOtherRune(r2) {
			otherStart = i + sz
		}
	}
	if otherStart >= 0 {
		j := otherStart
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !isOtherRune(rj) {
				break
			}
			j += szj
		}
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if rj != '\r' && rj != '\n' {
				break
			}
			j += szj
		}
		return j - i
	}

	// 5. \s*[\r\n]+ : up to and including the last CR/LF in the whitespace run.
	if isSpaceRune(r) {
		j := i
		lastNL := -1
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !isSpaceRune(rj) {
				break
			}
			j += szj
			if rj == '\r' || rj == '\n' {
				lastNL = j
			}
		}
		if lastNL > i {
			return lastNL - i
		}
		// 6. \s+(?!\S): whole run at end of string, otherwise all but the last rune.
		if j == len(s) {
			return j - i
		}
		lastStart := i
		for k := i; k < j; {
			_, szk := utf8.DecodeRuneInString(s[k:])
			lastStart = k
			k += szk
		}
		if lastStart > i {
			return lastStart - i
		}
		// 7. \s+
		return j - i
	}

	return 0
}

type preTokenizer interface {
	// preTokenize splits s into pieces. atStart reports whether s begins at
	// the very start of the original input (used by Metaspace "first").
	preTokenize(s string, atStart bool) []string
}

type preTokenizerFunc func(string, bool) []string

func (f preTokenizerFunc) preTokenize(s string, atStart bool) []string { return f(s, atStart) }

type splitPreTokenizer struct {
	pat      *patternSpec
	behavior string
	invert   bool
}

func (p *splitPreTokenizer) preTokenize(text string, _ bool) []string {
	matches := p.pat.findAll(text)
	if p.invert && p.behavior == "Removed" {
		// Inverted Split with "Removed" keeps the original pattern matches and
		// drops the gaps (cl100k/o200k-style pre-tokenizers use this form).
		out := make([]string, 0, len(matches))
		for _, m := range matches {
			if m[1] > m[0] {
				out = append(out, text[m[0]:m[1]])
			}
		}
		return out
	}
	if len(matches) == 0 {
		return []string{text}
	}
	out := make([]string, 0, len(matches)*2+1)
	switch p.behavior {
	case "Removed":
		prev := 0
		for _, m := range matches {
			if m[0] > prev {
				out = append(out, text[prev:m[0]])
			}
			prev = m[1]
		}
		if prev < len(text) {
			out = append(out, text[prev:])
		}
	case "MergedWithPrevious":
		prev := 0
		for _, m := range matches {
			gap := text[prev:m[0]]
			piece := gap + text[m[0]:m[1]]
			if piece != "" {
				if gap == "" && len(out) > 0 {
					out[len(out)-1] += piece
				} else {
					out = append(out, piece)
				}
			}
			prev = m[1]
		}
		if prev < len(text) {
			out = append(out, text[prev:])
		}
	case "MergedWithNext":
		prev := 0
		for idx, m := range matches {
			if m[0] > prev {
				out = append(out, text[prev:m[0]])
			}
			nextStart := len(text)
			if idx+1 < len(matches) {
				nextStart = matches[idx+1][0]
			}
			if seg := text[m[0]:nextStart]; seg != "" {
				out = append(out, seg)
			}
			prev = nextStart
		}
		if prev < len(text) {
			out = append(out, text[prev:])
		}
	default: // "Isolated"
		prev := 0
		for _, m := range matches {
			if m[0] > prev {
				out = append(out, text[prev:m[0]])
			}
			if m[1] > m[0] {
				out = append(out, text[m[0]:m[1]])
			}
			prev = m[1]
		}
		if prev < len(text) {
			out = append(out, text[prev:])
		}
	}
	return out
}

type byteLevelPreTokenizer struct {
	addPrefixSpace bool
	useRegex       bool
}

func (p *byteLevelPreTokenizer) preTokenize(s string, _ bool) []string {
	if p.addPrefixSpace && !strings.HasPrefix(s, " ") {
		s = " " + s
	}
	if p.useRegex {
		// Older tokenizer.json files apply the original GPT-2 regex inside the
		// ByteLevel pre-tokenizer (use_regex=true).
		spans := scanGPT2Old(s)
		out := make([]string, 0, len(spans))
		for _, sp := range spans {
			out = append(out, byteLevelEncode(s[sp[0]:sp[1]]))
		}
		return out
	}
	return []string{byteLevelEncode(s)}
}

// digitsPreTokenizer isolates digits (optionally one by one) from text, like
// the "Digits" pre-tokenizer in Hugging Face tokenizers.
type digitsPreTokenizer struct {
	individual bool
}

func (p *digitsPreTokenizer) preTokenize(s string, _ bool) []string {
	var out []string
	start := 0
	i := 0
	for i < len(s) {
		r, sz := utf8.DecodeRuneInString(s[i:])
		if !unicode.IsNumber(r) {
			i += sz
			continue
		}
		if i > start {
			out = append(out, s[start:i])
		}
		j := i
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !unicode.IsNumber(rj) {
				break
			}
			if p.individual && j > i {
				break
			}
			j += szj
		}
		out = append(out, s[i:j])
		i = j
		start = j
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

// scanGPT2Old scans text with the original GPT-2 pre-tokenization regex:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
func scanGPT2Old(s string) [][2]int {
	var spans [][2]int
	for i := 0; i < len(s); {
		n := matchGPT2OldAt(s, i)
		if n <= 0 {
			_, sz := utf8.DecodeRuneInString(s[i:])
			if sz == 0 {
				break
			}
			spans = append(spans, [2]int{i, i + sz})
			i += sz
			continue
		}
		spans = append(spans, [2]int{i, i + n})
		i += n
	}
	return spans
}

func matchGPT2OldAt(s string, i int) int {
	r, sz := utf8.DecodeRuneInString(s[i:])
	if sz == 0 {
		return 0
	}
	if r == '\'' {
		rest := s[i+1:]
		for _, c := range []string{"s", "t", "re", "ve", "m", "ll", "d"} {
			if strings.HasPrefix(rest, c) {
				return 1 + len(c)
			}
		}
	}
	runWhile := func(start int, pred func(rune) bool) int {
		j := start
		for j < len(s) {
			rj, szj := utf8.DecodeRuneInString(s[j:])
			if !pred(rj) {
				break
			}
			j += szj
		}
		return j
	}
	optionalSpaceThen := func(pred func(rune) bool) int {
		if pred(r) {
			return runWhile(i, pred) - i
		}
		if r == ' ' {
			r2, sz2 := utf8.DecodeRuneInString(s[i+sz:])
			if sz2 > 0 && pred(r2) {
				return runWhile(i+sz, pred) - i
			}
		}
		return -1
	}
	if n := optionalSpaceThen(isLetterRune); n > 0 {
		return n
	}
	if n := optionalSpaceThen(isNumberRune); n > 0 {
		return n
	}
	if n := optionalSpaceThen(isOtherRune); n > 0 {
		return n
	}
	if isSpaceRune(r) {
		j := runWhile(i, isSpaceRune)
		if j == len(s) {
			return j - i
		}
		lastStart := i
		for k := i; k < j; {
			_, szk := utf8.DecodeRuneInString(s[k:])
			lastStart = k
			k += szk
		}
		if lastStart > i {
			return lastStart - i
		}
		return j - i
	}
	return 0
}

// metaspacePreTokenizer implements the SentencePiece-style Metaspace
// pre-tokenizer (used by Mistral and other Llama-2 tokenizer derivatives).
type metaspacePreTokenizer struct {
	replacement   string
	prependScheme string
}

func (p *metaspacePreTokenizer) preTokenize(s string, atStart bool) []string {
	if s == "" {
		return nil
	}
	t := strings.ReplaceAll(s, " ", p.replacement)
	switch p.prependScheme {
	case "always":
		t = p.replacement + t
	case "first":
		if atStart && !strings.HasPrefix(t, p.replacement) {
			t = p.replacement + t
		}
	}
	return []string{t}
}

func parsePreTokenizer(raw json.RawMessage) (preTokenizer, error) {
	if isJSONNull(raw) {
		return nil, nil
	}
	var c rawComponent
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	switch c.Type {
	case "Sequence":
		var stages []preTokenizer
		for _, r := range c.Pretokenizers {
			st, err := parsePreTokenizer(r)
			if err != nil {
				return nil, err
			}
			if st != nil {
				stages = append(stages, st)
			}
		}
		return preTokenizerFunc(func(s string, atStart bool) []string {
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
		}), nil
	case "Split":
		pat, err := parsePattern(c.Pattern)
		if err != nil {
			return nil, err
		}
		behavior := c.Behavior
		if behavior == "" {
			behavior = "Isolated"
		}
		if c.Invert && behavior != "Removed" {
			return nil, fmt.Errorf("Split pre-tokenizer with invert=true and behavior=%q is not supported", behavior)
		}
		return &splitPreTokenizer{pat: pat, behavior: behavior, invert: c.Invert}, nil
	case "ByteLevel":
		return &byteLevelPreTokenizer{addPrefixSpace: c.AddPrefixSpace, useRegex: c.UseRegex}, nil
	case "Digits":
		return &digitsPreTokenizer{individual: c.IndividualDigits}, nil
	case "Metaspace":
		replacement := c.Replacement
		if replacement == "" {
			replacement = "▁"
		}
		scheme := c.PrependScheme
		if scheme == "" {
			scheme = "always"
		}
		if c.Split != nil && *c.Split {
			return nil, fmt.Errorf("Metaspace pre-tokenizer with split=true is not supported")
		}
		return &metaspacePreTokenizer{replacement: replacement, prependScheme: scheme}, nil
	default:
		return nil, fmt.Errorf("unsupported pre-tokenizer type %q", c.Type)
	}
}

// ---------------------------------------------------------------------------
// Post-processors
// ---------------------------------------------------------------------------

type postProcessor interface {
	process(ids []int) []int
}

type noopPostProcessor struct{}

func (noopPostProcessor) process(ids []int) []int { return ids }

type sequencePostProcessor []postProcessor

func (s sequencePostProcessor) process(ids []int) []int {
	for _, p := range s {
		ids = p.process(ids)
	}
	return ids
}

type templatePostProcessor struct {
	// single describes the output layout for a single sequence. Special token
	// items carry fixed IDs; the sequence item is represented by nil.
	items [][]int
}

func (p *templatePostProcessor) process(ids []int) []int {
	total := len(ids)
	for _, it := range p.items {
		total += len(it)
	}
	out := make([]int, 0, total)
	for _, it := range p.items {
		if it == nil {
			out = append(out, ids...)
		} else {
			out = append(out, it...)
		}
	}
	return out
}

func parsePostProcessor(raw json.RawMessage) (postProcessor, error) {
	if isJSONNull(raw) {
		return nil, nil
	}
	var c rawComponent
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	switch c.Type {
	case "ByteLevel":
		// The ByteLevel post-processor only computes offsets/trimming; it
		// does not change token IDs.
		return noopPostProcessor{}, nil
	case "Sequence":
		var procs []postProcessor
		for _, r := range c.Processors {
			p, err := parsePostProcessor(r)
			if err != nil {
				return nil, err
			}
			if p != nil {
				procs = append(procs, p)
			}
		}
		return sequencePostProcessor(procs), nil
	case "TemplateProcessing":
		tp := &templatePostProcessor{}
		for _, item := range c.Single {
			switch {
			case item.SpecialToken != nil:
				ref, ok := c.SpecialTokens[item.SpecialToken.ID]
				if !ok {
					return nil, fmt.Errorf("TemplateProcessing references unknown special token %q", item.SpecialToken.ID)
				}
				tp.items = append(tp.items, append([]int(nil), ref.IDs...))
			case item.Sequence != nil:
				tp.items = append(tp.items, nil)
			}
		}
		if len(tp.items) == 0 {
			tp.items = [][]int{nil}
		}
		return tp, nil
	default:
		return nil, fmt.Errorf("unsupported post-processor type %q", c.Type)
	}
}

// ---------------------------------------------------------------------------
// Decoders
// ---------------------------------------------------------------------------

type tokenDecoder interface {
	decodeToken(tok string) []byte
}

type decoderFunc func(string) []byte

func (f decoderFunc) decodeToken(tok string) []byte { return f(tok) }

type decoderFinalizer func([]byte) []byte

// decoderResult is the parsed decoder: a per-token decoder plus an optional
// finalizer that runs once on the concatenated decoded bytes (used by Strip).
type decoderResult struct {
	tok       tokenDecoder
	finalize  decoderFinalizer
	strip     bool
	stripData []byte
	stripFrom int
	stripTo   int
}

func parseDecoder(raw json.RawMessage) (decoderResult, error) {
	if isJSONNull(raw) {
		return decoderResult{}, nil
	}
	var c rawComponent
	if err := json.Unmarshal(raw, &c); err != nil {
		return decoderResult{}, err
	}
	switch c.Type {
	case "ByteLevel":
		return decoderResult{tok: decoderFunc(func(tok string) []byte { return byteLevelDecodeToken(tok) })}, nil
	case "Replace":
		pat, err := parsePattern(c.Pattern)
		if err != nil {
			return decoderResult{}, err
		}
		content := ""
		if c.Content != nil {
			content = *c.Content
		}
		return decoderResult{tok: decoderFunc(func(tok string) []byte {
			return []byte(pat.replace(tok, content))
		})}, nil
	case "ByteFallback":
		return decoderResult{tok: decoderFunc(func(tok string) []byte {
			if b, ok := parseByteFallbackToken(tok); ok {
				return []byte{b}
			}
			return []byte(tok)
		})}, nil
	case "Fuse":
		return decoderResult{tok: decoderFunc(func(tok string) []byte { return []byte(tok) })}, nil
	case "Strip":
		content := ""
		if c.Content != nil {
			content = *c.Content
		}
		start, stop := 0, 0
		if c.Start != nil {
			start = *c.Start
		}
		if c.Stop != nil {
			stop = *c.Stop
		}
		cs := []byte(content)
		fin := func(b []byte) []byte {
			if len(cs) == 0 {
				return b
			}
			for i := 0; i < start; i++ {
				if bytes.HasPrefix(b, cs) {
					b = b[len(cs):]
				} else {
					break
				}
			}
			for i := 0; i < stop; i++ {
				if bytes.HasSuffix(b, cs) {
					b = b[:len(b)-len(cs)]
				} else {
					break
				}
			}
			return b
		}
		return decoderResult{
			tok:       decoderFunc(func(tok string) []byte { return []byte(tok) }),
			finalize:  fin,
			strip:     true,
			stripData: cs,
			stripFrom: start,
			stripTo:   stop,
		}, nil
	case "Sequence":
		res := decoderResult{tok: decoderFunc(func(tok string) []byte { return []byte(tok) })}
		var stages []tokenDecoder
		var fins []decoderFinalizer
		for _, r := range c.Decoders {
			st, err := parseDecoder(r)
			if err != nil {
				return decoderResult{}, err
			}
			if st.tok != nil {
				stages = append(stages, st.tok)
			}
			if st.finalize != nil {
				fins = append(fins, st.finalize)
			}
			if st.strip {
				res.strip = true
				res.stripData = st.stripData
				res.stripFrom = st.stripFrom
				res.stripTo = st.stripTo
			}
		}
		res.tok = decoderFunc(func(tok string) []byte {
			b := []byte(tok)
			for _, st := range stages {
				b = st.decodeToken(string(b))
			}
			return b
		})
		if len(fins) > 0 {
			res.finalize = func(b []byte) []byte {
				for _, f := range fins {
					b = f(b)
				}
				return b
			}
		}
		return res, nil
	default:
		return decoderResult{}, fmt.Errorf("unsupported decoder type %q", c.Type)
	}
}

func parseByteFallbackToken(tok string) (byte, bool) {
	if len(tok) != 6 || !strings.HasPrefix(tok, "<0x") || tok[5] != '>' {
		return 0, false
	}
	v, err := strconv.ParseUint(tok[3:5], 16, 8)
	if err != nil {
		return 0, false
	}
	return byte(v), true
}
