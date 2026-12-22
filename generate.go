package goformer

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"sync/atomic"
	"time"
)

// GenerateOption configures Generate and Chat.
type GenerateOption func(*generateParams)

type generateParams struct {
	maxNewTokens      *int
	temperature       *float64
	topP              *float64
	topK              *int
	repetitionPenalty *float64
	doSample          *bool
	seed              *int64
	onToken           func(tokenID int) bool
	stream            func(text string) bool
	ctx               context.Context
	priority          int
}

func contextOrBackground(ctx context.Context) context.Context {
	if ctx == nil {
		return context.Background()
	}
	return ctx
}

// WithMaxNewTokens sets the maximum number of tokens to generate.
// Defaults to generation_config.json's max_new_tokens, or 128.
func WithMaxNewTokens(n int) GenerateOption {
	return func(p *generateParams) { p.maxNewTokens = &n }
}

// WithTemperature sets the sampling temperature. Values <= 0 make generation
// greedy.
func WithTemperature(t float64) GenerateOption {
	return func(p *generateParams) { p.temperature = &t }
}

// WithTopP sets nucleus sampling probability mass (0 < p <= 1).
func WithTopP(v float64) GenerateOption {
	return func(p *generateParams) { p.topP = &v }
}

// WithTopK limits sampling to the k most likely tokens (0 disables the limit).
func WithTopK(k int) GenerateOption {
	return func(p *generateParams) { p.topK = &k }
}

// WithRepetitionPenalty penalizes tokens that already appeared (1.0
// disables the penalty).
func WithRepetitionPenalty(v float64) GenerateOption {
	return func(p *generateParams) { p.repetitionPenalty = &v }
}

// WithDoSample enables or disables sampling. When false, generation is greedy.
// Defaults to generation_config.json's do_sample, or false.
func WithDoSample(sample bool) GenerateOption {
	return func(p *generateParams) { p.doSample = &sample }
}

// WithSeed sets the random seed used for sampling. By default a time-based
// seed is used.
func WithSeed(seed int64) GenerateOption {
	return func(p *generateParams) { p.seed = &seed }
}

// WithOnToken registers a callback invoked for every generated token ID.
// Returning false stops generation after that token.
func WithOnToken(fn func(tokenID int) bool) GenerateOption {
	return func(p *generateParams) { p.onToken = fn }
}

// WithStream registers a callback invoked with decoded text chunks as they are
// generated. It is used by Chat. Returning false stops generation.
func WithStream(fn func(text string) bool) GenerateOption {
	return func(p *generateParams) { p.stream = fn }
}

// WithContext attaches a context to Generate, Chat, GenerateBatch and the
// Engine variants. Canceling the context stops generation at the next token
// boundary (or removes a queued Engine request) and returns the context's
// error. A nil context is treated as context.Background().
func WithContext(ctx context.Context) GenerateOption {
	return func(p *generateParams) { p.ctx = ctx }
}

// WithPriority sets the scheduling priority for Engine requests. Higher
// values are admitted first; requests with equal priority are served in FIFO
// order. It has no effect on CausalLM.Generate and CausalLM.Chat.
func WithPriority(priority int) GenerateOption {
	return func(p *generateParams) { p.priority = priority }
}

type genSettings struct {
	doSample          bool
	temperature       float64
	topP              float64
	topK              int
	repetitionPenalty float64
	maxNewTokens      int
	eosIDs            []int
}

func (m *CausalLM) resolveGenSettings(p *generateParams) genSettings {
	s := genSettings{
		doSample:          m.gen.doSample,
		temperature:       m.gen.temperature,
		topP:              m.gen.topP,
		topK:              m.gen.topK,
		repetitionPenalty: m.gen.repetitionPenalty,
		maxNewTokens:      m.gen.maxNewTokens,
		eosIDs:            m.gen.eosIDs,
	}
	if p == nil {
		return s
	}
	if p.maxNewTokens != nil {
		s.maxNewTokens = *p.maxNewTokens
	}
	if p.temperature != nil {
		s.temperature = *p.temperature
	}
	if p.topP != nil {
		s.topP = *p.topP
	}
	if p.topK != nil {
		s.topK = *p.topK
	}
	if p.repetitionPenalty != nil {
		s.repetitionPenalty = *p.repetitionPenalty
	}
	if p.doSample != nil {
		s.doSample = *p.doSample
	}
	return s
}

var seedCounter atomic.Int64

// Generate runs autoregressive generation for the given prompt token IDs. It
// returns the prompt tokens followed by the newly generated tokens, including
// any end-of-sequence token, mirroring model.generate(...) in transformers.
func (m *CausalLM) Generate(inputIDs []int, opts ...GenerateOption) ([]int, error) {
	params := &generateParams{}
	for _, o := range opts {
		if o != nil {
			o(params)
		}
	}
	return m.generate(inputIDs, params)
}

// GenerateContext runs Generate with a context. It is equivalent to calling
// Generate with WithContext(ctx) appended to the options.
func (m *CausalLM) GenerateContext(ctx context.Context, inputIDs []int, opts ...GenerateOption) ([]int, error) {
	opts = append(opts[:len(opts):len(opts)], WithContext(ctx))
	return m.Generate(inputIDs, opts...)
}

func (m *CausalLM) generate(inputIDs []int, params *generateParams) ([]int, error) {
	if m == nil || m.model == nil || m.cfg == nil || m.weights == nil {
		return nil, errors.New("goformer: model is not loaded or has been closed")
	}
	ctx := contextOrBackground(params.ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s := m.resolveGenSettings(params)
	maxPos := m.model.maxPosition()
	vocab := m.model.vocabSize()
	if len(inputIDs) == 0 {
		return nil, errors.New("goformer: input must contain at least one token")
	}
	if len(inputIDs) > maxPos {
		return nil, fmt.Errorf("goformer: input has %d tokens but the model supports at most %d positions", len(inputIDs), maxPos)
	}
	for _, id := range inputIDs {
		if id < 0 || id >= vocab {
			return nil, fmt.Errorf("goformer: token id %d is out of range [0, %d)", id, vocab)
		}
	}
	if s.maxNewTokens < 1 {
		return nil, errors.New("goformer: max_new_tokens must be at least 1")
	}
	newTokens := s.maxNewTokens
	if remain := maxPos - len(inputIDs); newTokens > remain {
		newTokens = remain
	}
	if newTokens < 1 {
		return nil, fmt.Errorf("goformer: input already fills the maximum context (%d tokens)", maxPos)
	}
	if s.repetitionPenalty <= 0 {
		s.repetitionPenalty = 1
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	st, err := m.model.newRunState(len(inputIDs) + newTokens)
	if err != nil {
		return nil, err
	}
	defer func() { _ = st.close() }()
	if err := m.model.forwardTokens(inputIDs, 0, st); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	logits := make([]float32, vocab)
	if err := m.model.logits(st, logits); err != nil {
		return nil, err
	}

	// LongRoPE models (Phi-3.5/Phi-4-mini) use short frequencies up to their
	// original context length and long frequencies beyond it. When decoding
	// crosses that boundary the KV cache must be recomputed with long factors.
	ropeSwitchAt := 0
	if sw, ok := m.model.(interface{ ropeSwitchAt() int }); ok {
		ropeSwitchAt = sw.ropeSwitchAt()
	}
	longRopeActive := ropeSwitchAt <= 0 || len(inputIDs) > ropeSwitchAt

	out := make([]int, len(inputIDs), len(inputIDs)+newTokens)
	copy(out, inputIDs)

	sample := s.doSample && s.temperature > 0
	var rng *rand.Rand
	if sample {
		seed := params.seed
		var sd int64
		if seed != nil {
			sd = *seed
		} else {
			sd = time.Now().UnixNano() ^ int64(uint64(seedCounter.Add(1))*0x9e3779b97f4a7c15)
		}
		rng = rand.New(rand.NewPCG(uint64(sd), uint64(sd)^0x9e3779b97f4a7c15))
	}
	eosSet := make(map[int]struct{}, len(s.eosIDs))
	for _, id := range s.eosIDs {
		eosSet[id] = struct{}{}
	}
	seen := make(map[int]struct{}, len(inputIDs)+newTokens)
	for _, id := range inputIDs {
		seen[id] = struct{}{}
	}
	scratch := &sampleScratch{}

	pos := len(inputIDs)
	for i := 0; i < newTokens; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if s.repetitionPenalty != 1.0 {
			applyRepetitionPenalty(logits, seen, float32(s.repetitionPenalty))
		}
		var tok int
		if rng == nil {
			tok = argmaxFloat32(logits)
		} else {
			tok = sampleNextToken(logits, s, rng, scratch)
		}
		out = append(out, tok)
		if params.onToken != nil {
			if !params.onToken(tok) {
				break
			}
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if _, isEos := eosSet[tok]; isEos {
			break
		}
		seen[tok] = struct{}{}
		if i == newTokens-1 {
			break
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if ropeSwitchAt > 0 && !longRopeActive && pos >= ropeSwitchAt {
			// The sequence grows past the original context length: rebuild the
			// KV cache for all tokens so far with the long-context RoPE factors.
			newSt, err := m.model.newRunState(len(inputIDs) + newTokens)
			if err != nil {
				return nil, err
			}
			if err := m.model.forwardTokens(out, 0, newSt); err != nil {
				_ = newSt.close()
				return nil, err
			}
			_ = st.close()
			st = newSt
			longRopeActive = true
			pos++
			if err := m.model.logits(st, logits); err != nil {
				return nil, err
			}
			continue
		}
		if err := m.model.forwardToken(tok, pos, st); err != nil {
			return nil, err
		}
		pos++
		if err := m.model.logits(st, logits); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func applyRepetitionPenalty(logits []float32, seen map[int]struct{}, penalty float32) {
	for id := range seen {
		if id < 0 || id >= len(logits) {
			continue
		}
		if logits[id] < 0 {
			logits[id] *= penalty
		} else {
			logits[id] /= penalty
		}
	}
}

func argmaxFloat32(v []float32) int {
	best := 0
	bestV := v[0]
	for i := 1; i < len(v); i++ {
		if v[i] > bestV {
			bestV = v[i]
			best = i
		}
	}
	return best
}

// sampleScratch holds reusable buffers for sampling.
type sampleScratch struct {
	order  []int
	values []float32
}

func growInts(b []int, n int) []int {
	if cap(b) < n {
		return make([]int, n)
	}
	return b[:n]
}

func growFloats(b []float32, n int) []float32 {
	if cap(b) < n {
		return make([]float32, n)
	}
	return b[:n]
}

// sampleNextToken applies temperature, top-k and top-p filtering to logits
// (in place), converts them to probabilities and draws one token.
func sampleNextToken(logits []float32, s genSettings, rng *rand.Rand, sc *sampleScratch) int {
	n := len(logits)
	temp := float32(s.temperature)
	for i := range logits {
		logits[i] /= temp
	}
	if s.topK > 0 && s.topK < n {
		values := growFloats(sc.values, n)
		copy(values, logits)
		slices.Sort(values)
		threshold := values[n-s.topK]
		for i := range logits {
			if logits[i] < threshold {
				logits[i] = float32(math.Inf(-1))
			}
		}
		sc.values = values
	}
	if s.topP < 1.0 && s.topP > 0 {
		order := growInts(sc.order, n)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool {
			return logits[order[a]] < logits[order[b]]
		})
		sc.order = order
		probs := growFloats(sc.values, n)
		maxV := logits[order[n-1]]
		var sum float64
		for i, id := range order {
			e := math.Exp(float64(logits[id] - maxV))
			probs[i] = float32(e)
			sum += e
		}
		invSum := float32(1 / sum)
		limit := 1 - float32(s.topP)
		var cum float32
		for rank, id := range order {
			cum += probs[rank] * invSum
			// Always keep at least the most likely token.
			if rank < n-1 && cum <= limit {
				logits[id] = float32(math.Inf(-1))
			}
		}
		sc.values = probs
	}
	// Softmax over the remaining logits.
	maxV := float32(math.Inf(-1))
	for _, v := range logits {
		if v > maxV {
			maxV = v
		}
	}
	var sum float64
	for i, v := range logits {
		e := math.Exp(float64(v - maxV))
		logits[i] = float32(e)
		sum += e
	}
	r := rng.Float64() * sum
	var acc float64
	lastValid := 0
	for i, e := range logits {
		if e > 0 {
			lastValid = i
		}
		acc += float64(e)
		if r < acc {
			return i
		}
	}
	return lastValid
}
