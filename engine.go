package goformer

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// EngineOption configures a continuous-batching Engine.
type EngineOption func(*engineConfig)

type engineConfig struct {
	maxBatch       int
	pageSize       int
	maxKVBlocks    int
	maxQueue       int
	requestTimeout time.Duration
}

const (
	defaultEngineMaxBatch    = 4
	defaultEnginePageSize    = 16
	defaultEngineMaxKVBlocks = 128
)

// WithMaxBatchSize sets the maximum number of concurrent sequences the Engine
// schedules in one batch.
func WithMaxBatchSize(n int) EngineOption {
	return func(c *engineConfig) { c.maxBatch = n }
}

// WithKVPageSize sets the number of token positions stored in one physical KV
// cache page.
func WithKVPageSize(n int) EngineOption {
	return func(c *engineConfig) { c.pageSize = n }
}

// WithMaxKVBlocks sets the total number of physical KV pages allocated for the
// Engine. All active and waiting sequences share this pool; pages are returned
// when a sequence finishes.
func WithMaxKVBlocks(n int) EngineOption {
	return func(c *engineConfig) { c.maxKVBlocks = n }
}

// WithMaxQueueSize limits how many requests may wait in the Engine's pending
// queue. Active sequences do not count. When the queue is full, new requests
// fail immediately with ErrEngineQueueFull. A value of 0 (the default) means
// the pending queue is unbounded.
func WithMaxQueueSize(n int) EngineOption {
	return func(c *engineConfig) { c.maxQueue = n }
}

// WithRequestTimeout sets a default timeout applied to every Engine request.
// A shorter deadline on the caller's context still takes precedence. A value
// of 0 (the default) disables the default timeout.
func WithRequestTimeout(d time.Duration) EngineOption {
	return func(c *engineConfig) { c.requestTimeout = d }
}

var (
	// ErrEngineClosed is returned when a request is submitted to a closed
	// Engine or fails because the Engine was closed while the request was
	// outstanding.
	ErrEngineClosed = errors.New("goformer: engine is closed")
	// ErrEngineQueueFull is returned when the Engine's pending request queue
	// is at capacity (see WithMaxQueueSize).
	ErrEngineQueueFull = errors.New("goformer: engine request queue is full")
)

// Engine runs continuous batching over a paged KV cache. Multiple goroutines
// may call Generate, Chat and GenerateBatch concurrently; a single scheduler
// goroutine admits queued requests, prefills them in chunks and decodes active
// sequences together in one batch.
//
// Callbacks registered with WithOnToken and WithStream run on the Engine's
// scheduler goroutine. They must not call back into the Engine (for example
// Generate, Chat or Close) because that would deadlock.
type Engine struct {
	m            *CausalLM
	pm           pagedModel
	cfg          engineConfig
	prefillChunk int
	tokenCap     int
	cache        pagedKVCache
	vocab        int
	maxPos       int
	ropeSwitchAt int

	mu       sync.Mutex
	incoming []*engineRequest
	closed   bool
	wake     chan struct{}
	done     chan struct{}

	closeErr    error
	pending     atomic.Int64
	activeCount atomic.Int64
	freeBlocks  atomic.Int64
}

// NewEngine creates a continuous-batching Engine for a loaded model. It is
// equivalent to model.NewEngine(opts...).
func NewEngine(model *CausalLM, opts ...EngineOption) (*Engine, error) {
	if model == nil || model.model == nil || model.cfg == nil || model.weights == nil {
		return nil, errors.New("goformer: model is not loaded or has been closed")
	}
	pm, ok := model.model.(pagedModel)
	if !ok {
		return nil, fmt.Errorf("goformer: model type %q does not support continuous batching", model.cfg.ModelType)
	}
	cfg := engineConfig{
		maxBatch:    defaultEngineMaxBatch,
		pageSize:    defaultEnginePageSize,
		maxKVBlocks: defaultEngineMaxKVBlocks,
	}
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	if cfg.maxBatch < 1 {
		return nil, fmt.Errorf("goformer: max batch size must be at least 1, got %d", cfg.maxBatch)
	}
	if cfg.pageSize < 1 {
		return nil, fmt.Errorf("goformer: KV page size must be at least 1, got %d", cfg.pageSize)
	}
	if cfg.maxKVBlocks < 1 {
		return nil, fmt.Errorf("goformer: max KV blocks must be at least 1, got %d", cfg.maxKVBlocks)
	}
	if cfg.maxQueue < 0 {
		return nil, fmt.Errorf("goformer: max queue size must be at least 0, got %d", cfg.maxQueue)
	}
	if cfg.requestTimeout < 0 {
		return nil, fmt.Errorf("goformer: request timeout must be at least 0, got %v", cfg.requestTimeout)
	}
	prefillChunk := pm.pagedPrefillChunk()
	if prefillChunk < 1 {
		prefillChunk = 1
	}
	tokenCap := cfg.maxBatch
	if prefillChunk > tokenCap {
		tokenCap = prefillChunk
	}
	cache, err := pm.newPagedCache(cfg.pageSize, cfg.maxKVBlocks, tokenCap)
	if err != nil {
		return nil, err
	}
	e := &Engine{
		m:            model,
		pm:           pm,
		cfg:          cfg,
		prefillChunk: prefillChunk,
		tokenCap:     tokenCap,
		cache:        cache,
		vocab:        model.model.vocabSize(),
		maxPos:       model.model.maxPosition(),
		wake:         make(chan struct{}, 1),
		done:         make(chan struct{}),
	}
	if sw, ok := model.model.(interface{ ropeSwitchAt() int }); ok {
		e.ropeSwitchAt = sw.ropeSwitchAt()
	}
	e.freeBlocks.Store(int64(cfg.maxKVBlocks))
	go e.run()
	return e, nil
}

// NewEngine creates a continuous-batching Engine for the model.
func (m *CausalLM) NewEngine(opts ...EngineOption) (*Engine, error) {
	return NewEngine(m, opts...)
}

// EngineStats is a snapshot of the scheduler and KV page pool state.
type EngineStats struct {
	MaxBatch        int
	PageSize        int
	MaxKVBlocks     int
	MaxQueueSize    int
	FreeKVBlocks    int
	ActiveRequests  int
	PendingRequests int
}

// Stats returns a snapshot of the Engine's scheduler and KV cache state.
func (e *Engine) Stats() EngineStats {
	if e == nil {
		return EngineStats{}
	}
	return EngineStats{
		MaxBatch:        e.cfg.maxBatch,
		PageSize:        e.cfg.pageSize,
		MaxKVBlocks:     e.cfg.maxKVBlocks,
		MaxQueueSize:    e.cfg.maxQueue,
		FreeKVBlocks:    int(e.freeBlocks.Load()),
		ActiveRequests:  int(e.activeCount.Load()),
		PendingRequests: int(e.pending.Load()),
	}
}

// Close stops the scheduler, fails outstanding requests and releases the paged
// KV cache. Close must be called before closing the underlying CausalLM.
func (e *Engine) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	if !e.closed {
		e.closed = true
		e.mu.Unlock()
		e.wakeScheduler()
	} else {
		e.mu.Unlock()
	}
	<-e.done
	return e.closeErr
}

func (e *Engine) isClosed() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.closed
}

func (e *Engine) wakeScheduler() {
	select {
	case e.wake <- struct{}{}:
	default:
	}
}

// generateRequest is the per-sequence state owned by the scheduler goroutine.
type engineRequest struct {
	ids          []int
	processed    int
	generated    int
	maxNewTokens int
	settings     genSettings
	params       *generateParams
	priority     int
	ctx          context.Context    // caller context plus any engine request timeout
	callerCtx    context.Context    // context supplied by the caller (used for prompt cancellation)
	cancel       context.CancelFunc // cancels ctx when an engine timeout was applied
	stopWake     func() bool        // unregisters the context AfterFunc wake hook
	rng          *rand.Rand
	scratch      sampleScratch
	longRope     bool
	pageTable    []int32
	seen         map[int]struct{}
	eosSet       map[int]struct{}
	logits       []float32
	result       chan engineResult
}

// release stops the request's context wake hook and releases any timeout timer.
// It is called exactly once when the request reaches a terminal state.
func (r *engineRequest) release() {
	if r.stopWake != nil {
		r.stopWake()
		r.stopWake = nil
	}
	if r.cancel != nil {
		r.cancel()
		r.cancel = nil
	}
}

type engineResult struct {
	tokens []int
	err    error
}

type engineKVPool struct {
	e    *Engine
	free []int
}

func newEngineKVPool(e *Engine) *engineKVPool {
	n := e.cfg.maxKVBlocks
	free := make([]int, n)
	for i := range free {
		free[i] = n - 1 - i // pop() yields physical page 0 first
	}
	return &engineKVPool{e: e, free: free}
}

func (p *engineKVPool) alloc() (int, bool) {
	if len(p.free) == 0 {
		return 0, false
	}
	last := len(p.free) - 1
	page := p.free[last]
	p.free = p.free[:last]
	p.e.freeBlocks.Add(-1)
	return page, true
}

func (p *engineKVPool) freePage(page int) {
	p.free = append(p.free, page)
	p.e.freeBlocks.Add(1)
}

// buildRequest validates a generation request and creates its scheduler state.
func (e *Engine) buildRequest(inputIDs []int, params *generateParams) (*engineRequest, error) {
	if e == nil || e.m == nil || e.m.model == nil || e.m.cfg == nil || e.m.weights == nil {
		return nil, errors.New("goformer: engine is not initialized or has been closed")
	}
	if e.isClosed() {
		return nil, ErrEngineClosed
	}
	if params == nil {
		params = &generateParams{}
	}
	callerCtx := contextOrBackground(params.ctx)
	if err := callerCtx.Err(); err != nil {
		return nil, err
	}
	s := e.m.resolveGenSettings(params)
	maxPos := e.maxPos
	vocab := e.vocab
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

	var rng *rand.Rand
	if s.doSample && s.temperature > 0 {
		var sd int64
		if params.seed != nil {
			sd = *params.seed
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
	ids := append([]int(nil), inputIDs...)
	reqCtx := callerCtx
	var cancel context.CancelFunc
	if e.cfg.requestTimeout > 0 {
		reqCtx, cancel = context.WithTimeout(callerCtx, e.cfg.requestTimeout)
	}
	return &engineRequest{
		ids:          ids,
		maxNewTokens: newTokens,
		settings:     s,
		params:       params,
		priority:     params.priority,
		ctx:          reqCtx,
		callerCtx:    callerCtx,
		cancel:       cancel,
		rng:          rng,
		longRope:     e.ropeSwitchAt > 0 && len(inputIDs) > e.ropeSwitchAt,
		seen:         seen,
		eosSet:       eosSet,
		result:       make(chan engineResult, 1),
	}, nil
}

func (e *Engine) enqueue(req *engineRequest) error {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return ErrEngineClosed
	}
	if e.cfg.maxQueue > 0 && e.pending.Load() >= int64(e.cfg.maxQueue) {
		e.mu.Unlock()
		return ErrEngineQueueFull
	}
	req.stopWake = context.AfterFunc(req.ctx, e.wakeScheduler)
	e.incoming = append(e.incoming, req)
	e.pending.Add(1)
	e.mu.Unlock()
	e.wakeScheduler()
	return nil
}

func (e *Engine) generateParams(inputIDs []int, params *generateParams) ([]int, error) {
	req, err := e.buildRequest(inputIDs, params)
	if err != nil {
		return nil, err
	}
	if err := e.enqueue(req); err != nil {
		req.release()
		return nil, err
	}
	// Prefer an already-completed result over cancellation when both are ready.
	select {
	case res := <-req.result:
		if res.err != nil {
			return nil, res.err
		}
		return res.tokens, nil
	default:
	}
	select {
	case res := <-req.result:
		if res.err != nil {
			return nil, res.err
		}
		return res.tokens, nil
	case <-req.callerCtx.Done():
		// Return immediately; the scheduler removes the request and releases its
		// KV pages at the next scheduling boundary.
		e.wakeScheduler()
		return nil, req.callerCtx.Err()
	}
}

// Generate runs generation for inputIDs through the continuous-batching
// scheduler. It returns the prompt tokens followed by the generated tokens,
// including any end-of-sequence token, with the same option semantics as
// CausalLM.Generate.
func (e *Engine) Generate(inputIDs []int, opts ...GenerateOption) ([]int, error) {
	params := &generateParams{}
	for _, o := range opts {
		if o != nil {
			o(params)
		}
	}
	return e.generateParams(inputIDs, params)
}

// GenerateContext runs Generate with a context. It is equivalent to calling
// Generate with WithContext(ctx) appended to the options.
func (e *Engine) GenerateContext(ctx context.Context, inputIDs []int, opts ...GenerateOption) ([]int, error) {
	opts = append(opts[:len(opts):len(opts)], WithContext(ctx))
	return e.Generate(inputIDs, opts...)
}

// GenerateBatch runs multiple independent prompts through the Engine together
// and returns their results in input order. All prompts share the same
// generation options. If any request fails (for example because the KV cache
// is exhausted), GenerateBatch waits for the other requests to finish and
// returns that error. If the context is canceled, GenerateBatch returns the
// context error promptly; remaining requests are canceled and cleaned up by
// the scheduler.
func (e *Engine) GenerateBatch(inputs [][]int, opts ...GenerateOption) ([][]int, error) {
	if e == nil {
		return nil, errors.New("goformer: engine is not initialized or has been closed")
	}
	if len(inputs) == 0 {
		return nil, errors.New("goformer: GenerateBatch requires at least one input")
	}
	params := &generateParams{}
	for _, o := range opts {
		if o != nil {
			o(params)
		}
	}
	ctx := contextOrBackground(params.ctx)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	reqs := make([]*engineRequest, len(inputs))
	for i, input := range inputs {
		req, err := e.buildRequest(input, params)
		if err != nil {
			for _, r := range reqs[:i] {
				r.release()
			}
			return nil, fmt.Errorf("goformer: batch input %d: %w", i, err)
		}
		reqs[i] = req
	}
	var firstErr error
	accepted := 0
	for _, req := range reqs {
		if err := e.enqueue(req); err != nil {
			firstErr = err
			break
		}
		accepted++
	}
	for i := accepted; i < len(reqs); i++ {
		reqs[i].release()
	}
	out := make([][]int, len(inputs))
	canceled := false
	for i := 0; i < accepted && !canceled; i++ {
		select {
		case res := <-reqs[i].result:
			if res.err != nil {
				if firstErr == nil {
					firstErr = res.err
				}
				continue
			}
			out[i] = res.tokens
		case <-ctx.Done():
			if firstErr == nil {
				firstErr = ctx.Err()
			}
			canceled = true
		}
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}

// GenerateBatchContext runs GenerateBatch with a context. It is equivalent to
// calling GenerateBatch with WithContext(ctx) appended to the options.
func (e *Engine) GenerateBatchContext(ctx context.Context, inputs [][]int, opts ...GenerateOption) ([][]int, error) {
	opts = append(opts[:len(opts):len(opts)], WithContext(ctx))
	return e.GenerateBatch(inputs, opts...)
}

// Chat mirrors CausalLM.Chat using the Engine's continuous-batching scheduler.
func (e *Engine) Chat(tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error) {
	return chatWithGenerate(tokenizer, messages, opts, e.generateParams)
}

// ChatContext is Chat with a context. It is equivalent to calling Chat with
// WithContext(ctx) appended to the options.
func (e *Engine) ChatContext(ctx context.Context, tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error) {
	opts = append(opts[:len(opts):len(opts)], WithContext(ctx))
	return e.Chat(tokenizer, messages, opts...)
}

// admit reserves enough KV pages for a request's prompt and returns it ready
// for prefill. It returns (false, nil) when there are not enough free pages
// right now.
func (e *Engine) admit(req *engineRequest, pool *engineKVPool) (bool, error) {
	need := (len(req.ids) + e.cfg.pageSize - 1) / e.cfg.pageSize
	if need > len(pool.free) {
		return false, nil
	}
	if cap(req.pageTable) < need {
		req.pageTable = make([]int32, 0, need)
	} else {
		req.pageTable = req.pageTable[:0]
	}
	for i := 0; i < need; i++ {
		page, ok := pool.alloc()
		if !ok {
			for _, prev := range req.pageTable {
				pool.freePage(int(prev))
			}
			req.pageTable = req.pageTable[:0]
			return false, nil
		}
		req.pageTable = append(req.pageTable, int32(page))
	}
	return true, nil
}

func (e *Engine) ensureSeqPage(req *engineRequest, pool *engineKVPool, pos int) error {
	need := pos/e.cfg.pageSize + 1
	for len(req.pageTable) < need {
		page, ok := pool.alloc()
		if !ok {
			return fmt.Errorf("goformer: KV cache exhausted: sequence needs another KV page at position %d (page size %d) and has used %d of %d blocks; increase WithMaxKVBlocks", pos, e.cfg.pageSize, len(req.pageTable), e.cfg.maxKVBlocks)
		}
		req.pageTable = append(req.pageTable, int32(page))
	}
	return nil
}

func (e *Engine) finishReq(req *engineRequest, pool *engineKVPool) {
	for _, page := range req.pageTable {
		pool.freePage(int(page))
	}
	req.pageTable = nil
	e.activeCount.Add(-1)
	req.release()
	req.result <- engineResult{tokens: req.ids}
}

func (e *Engine) failReq(req *engineRequest, pool *engineKVPool, err error) {
	for _, page := range req.pageTable {
		pool.freePage(int(page))
	}
	req.pageTable = nil
	e.activeCount.Add(-1)
	req.release()
	req.result <- engineResult{err: err}
}

// finishWaiting completes a request that was never admitted to the active
// batch, releasing its queue slot and waking its caller.
func (e *Engine) finishWaiting(req *engineRequest, err error) {
	e.pending.Add(-1)
	req.release()
	req.result <- engineResult{err: err}
}

func (e *Engine) sampleForReq(req *engineRequest) int {
	if req.settings.repetitionPenalty != 1.0 {
		applyRepetitionPenalty(req.logits, req.seen, float32(req.settings.repetitionPenalty))
	}
	if req.rng == nil {
		return argmaxFloat32(req.logits)
	}
	return sampleNextToken(req.logits, req.settings, req.rng, &req.scratch)
}

// run is the single scheduler goroutine. It owns the paged KV cache and all
// per-sequence KV state except for the atomic stats counters.
func (e *Engine) run() {
	pool := newEngineKVPool(e)
	var waiting []*engineRequest
	var active []*engineRequest
	defer func() {
		if err := e.cache.close(); err != nil && e.closeErr == nil {
			e.closeErr = err
		}
		close(e.done)
	}()
	for {
		e.mu.Lock()
		closing := e.closed
		incoming := e.incoming
		e.incoming = nil
		e.mu.Unlock()
		if closing {
			for _, req := range waiting {
				e.finishWaiting(req, ErrEngineClosed)
			}
			for _, req := range active {
				for _, page := range req.pageTable {
					pool.freePage(int(page))
				}
				req.pageTable = nil
				e.activeCount.Add(-1)
				req.release()
				req.result <- engineResult{err: ErrEngineClosed}
			}
			for _, req := range incoming {
				e.finishWaiting(req, ErrEngineClosed)
			}
			return
		}
		if len(incoming) > 0 {
			waiting = append(waiting, incoming...)
			// Higher priority first; equal priorities stay in FIFO order.
			slices.SortStableFunc(waiting, func(a, b *engineRequest) int {
				switch {
				case a.priority > b.priority:
					return -1
				case a.priority < b.priority:
					return 1
				default:
					return 0
				}
			})
		}
		// Drop queued requests whose context is already done.
		if len(waiting) > 0 {
			kept := waiting[:0]
			for _, req := range waiting {
				if err := req.ctx.Err(); err != nil {
					e.finishWaiting(req, err)
					continue
				}
				kept = append(kept, req)
			}
			waiting = kept
		}
		// Cancel active sequences whose context is done before admitting more.
		if len(active) > 0 {
			kept := active[:0]
			for _, req := range active {
				if err := req.ctx.Err(); err != nil {
					e.failReq(req, pool, err)
					continue
				}
				kept = append(kept, req)
			}
			active = kept
		}
		// Admit waiting requests in priority order. A request that does not fit
		// in the remaining KV pages is left queued so smaller later requests
		// can still use free slots; when no sequence is active, an oversized
		// prompt fails immediately instead of waiting forever.
		if len(waiting) > 0 && len(active) < e.cfg.maxBatch {
			kept := waiting[:0]
			for _, req := range waiting {
				if len(active) >= e.cfg.maxBatch {
					kept = append(kept, req)
					continue
				}
				ok, err := e.admit(req, pool)
				if err != nil {
					e.finishWaiting(req, err)
					continue
				}
				if !ok {
					if len(active) == 0 {
						need := (len(req.ids) + e.cfg.pageSize - 1) / e.cfg.pageSize
						e.finishWaiting(req, fmt.Errorf("goformer: KV cache exhausted: prompt of %d tokens needs %d KV pages (page size %d) but only %d are free; increase WithMaxKVBlocks", len(req.ids), need, e.cfg.pageSize, len(pool.free)))
						continue
					}
					kept = append(kept, req)
					continue
				}
				e.pending.Add(-1)
				e.activeCount.Add(1)
				active = append(active, req)
			}
			waiting = kept
		}
		if len(active) == 0 {
			<-e.wake
			continue
		}
		active = e.runStep(active, pool)
	}
}

// runStep builds one continuous-batching forward step across the active
// sequences, samples the next token for sequences whose chunk completed, and
// returns the sequences that are still active.
func (e *Engine) runStep(active []*engineRequest, pool *engineKVPool) []*engineRequest {
	// Drop sequences whose context was canceled since the last scheduler pass.
	kept := active[:0]
	for _, req := range active {
		if err := req.ctx.Err(); err != nil {
			e.failReq(req, pool, err)
			continue
		}
		kept = append(kept, req)
	}
	active = kept
	if len(active) == 0 {
		return active
	}
	// LongRoPE models must rebuild the KV cache of a sequence when it crosses
	// the original context boundary, switching all K/V entries to the long
	// frequency factors.
	if e.ropeSwitchAt > 0 {
		kept := active[:0]
		for _, req := range active {
			if !req.longRope && req.processed < len(req.ids) && req.processed >= e.ropeSwitchAt {
				if err := e.ensureSeqPage(req, pool, len(req.ids)-1); err != nil {
					e.failReq(req, pool, err)
					continue
				}
				req.longRope = true
				req.processed = 0
			}
			kept = append(kept, req)
		}
		active = kept
		if len(active) == 0 {
			return active
		}
	}

	n := len(active)
	chunk := make([]int, n)
	used := 0
	for i, req := range active {
		unprocessed := len(req.ids) - req.processed
		if unprocessed < 1 {
			unprocessed = 1
		}
		chunk[i] = 1
		used++
	}
	budget := e.tokenCap - used
	for i, req := range active {
		if budget <= 0 {
			break
		}
		unprocessed := len(req.ids) - req.processed
		extra := unprocessed - 1
		if maxExtra := e.prefillChunk - 1; extra > maxExtra {
			extra = maxExtra
		}
		if extra < 0 {
			extra = 0
		}
		if extra > budget {
			extra = budget
		}
		chunk[i] += extra
		budget -= extra
	}

	tokens := make([]int, 0, e.tokenCap)
	positions := make([]int, 0, e.tokenCap)
	pageTables := make([][]int32, 0, e.tokenCap)
	longRopeFlags := make([]bool, 0, e.tokenCap)
	var logitItems []int
	var logitDsts [][]float32
	batchReqs := make([]*engineRequest, 0, n)
	batchChunks := make([]int, 0, n)
	batchNeedsLogit := make([]bool, 0, n)
	surviving := make([]*engineRequest, 0, n)

	for i, req := range active {
		lastPos := req.processed + chunk[i] - 1
		if err := e.ensureSeqPage(req, pool, lastPos); err != nil {
			e.failReq(req, pool, err)
			continue
		}
		surviving = append(surviving, req)
		for k := 0; k < chunk[i]; k++ {
			pos := req.processed + k
			tokens = append(tokens, req.ids[pos])
			positions = append(positions, pos)
			pageTables = append(pageTables, req.pageTable)
			longRopeFlags = append(longRopeFlags, req.longRope)
		}
		needsLogit := req.processed+chunk[i] == len(req.ids)
		if needsLogit {
			if req.logits == nil {
				req.logits = make([]float32, e.vocab)
			}
			logitItems = append(logitItems, len(tokens)-1)
			logitDsts = append(logitDsts, req.logits)
		}
		batchReqs = append(batchReqs, req)
		batchChunks = append(batchChunks, chunk[i])
		batchNeedsLogit = append(batchNeedsLogit, needsLogit)
	}
	if len(tokens) == 0 {
		return surviving[:0]
	}
	if err := e.pm.forwardPaged(e.cache, tokens, positions, pageTables, logitItems, logitDsts, longRopeFlags); err != nil {
		for _, req := range batchReqs {
			e.failReq(req, pool, err)
		}
		return surviving[:0]
	}
	for i, req := range batchReqs {
		req.processed += batchChunks[i]
	}
	nextActive := surviving[:0]
	for i, req := range batchReqs {
		if !batchNeedsLogit[i] {
			nextActive = append(nextActive, req)
			continue
		}
		if err := req.ctx.Err(); err != nil {
			e.failReq(req, pool, err)
			continue
		}
		tok := e.sampleForReq(req)
		req.ids = append(req.ids, tok)
		req.generated++
		stop := false
		if req.params != nil && req.params.onToken != nil {
			if !req.params.onToken(tok) {
				stop = true
			}
		}
		if err := req.ctx.Err(); err != nil {
			e.failReq(req, pool, err)
			continue
		}
		if !stop {
			if _, isEOS := req.eosSet[tok]; isEOS {
				stop = true
			}
		}
		if !stop {
			req.seen[tok] = struct{}{}
			if req.generated >= req.maxNewTokens {
				stop = true
			}
		}
		if stop {
			e.finishReq(req, pool)
			continue
		}
		nextActive = append(nextActive, req)
	}
	return nextActive
}
