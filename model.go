package goformer

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// AutoTokenizer mirrors transformers.AutoTokenizer. Use it as:
//
//	tokenizer, err := goformer.AutoTokenizer.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")
var AutoTokenizer autoTokenizer

type autoTokenizer struct{}

// FromPretrained loads a tokenizer from a Hugging Face model ID or a local
// directory. It is an alias for LoadTokenizer.
func (autoTokenizer) FromPretrained(modelID string, opts ...LoadOption) (*Tokenizer, error) {
	return LoadTokenizer(modelID, opts...)
}

// AutoModelForCausalLM mirrors transformers.AutoModelForCausalLM. Use it as:
//
//	model, err := goformer.AutoModelForCausalLM.FromPretrained("Qwen/Qwen2.5-0.5B-Instruct")
var AutoModelForCausalLM autoModelForCausalLM

type autoModelForCausalLM struct{}

// FromPretrained loads a causal language model from a Hugging Face model ID or
// a local directory. It is an alias for LoadModel.
func (autoModelForCausalLM) FromPretrained(modelID string, opts ...LoadOption) (*CausalLM, error) {
	return LoadModel(modelID, opts...)
}

// weightIndex is the JSON structure of model.safetensors.index.json.
type weightIndex struct {
	WeightMap map[string]string `json:"weight_map"`
}

func safeRelativeName(name string) (string, error) {
	if name == "" || filepath.IsAbs(name) || strings.ContainsRune(name, 0) {
		return "", fmt.Errorf("invalid file name %q", name)
	}
	clean := filepath.ToSlash(filepath.Clean(filepath.FromSlash(name)))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, "../") || strings.HasPrefix(clean, "/") {
		return "", fmt.Errorf("invalid file name %q", name)
	}
	return filepath.FromSlash(clean), nil
}

func readIndexShards(dir string) ([]string, error) {
	var idx weightIndex
	if err := readJSONFile(filepath.Join(dir, "model.safetensors.index.json"), &idx); err != nil {
		return nil, err
	}
	if len(idx.WeightMap) == 0 {
		return nil, fmt.Errorf("%s: weight_map is empty", filepath.Join(dir, "model.safetensors.index.json"))
	}
	seen := make(map[string]bool)
	var shards []string
	for _, shard := range idx.WeightMap {
		safe, err := safeRelativeName(shard)
		if err != nil {
			return nil, fmt.Errorf("model.safetensors.index.json: %w", err)
		}
		if !seen[safe] {
			seen[safe] = true
			shards = append(shards, safe)
		}
	}
	sort.Strings(shards)
	return shards, nil
}

type weightStore struct {
	files   []*safetensorsFile
	tensors map[string]*tensor
	closeFn func() error // optional additional backing file close (e.g. GGUF mmap)
}

func openWeightStore(dir string) (*weightStore, error) {
	var shardNames []string
	switch {
	case localFileExists(dir, "model.safetensors.index.json"):
		shards, err := readIndexShards(dir)
		if err != nil {
			return nil, err
		}
		shardNames = shards
	case localFileExists(dir, "model.safetensors"):
		shardNames = []string{"model.safetensors"}
	default:
		return nil, fmt.Errorf("no safetensors weights found in %s (expected model.safetensors or model.safetensors.index.json)", dir)
	}
	ws := &weightStore{tensors: make(map[string]*tensor)}
	for _, name := range shardNames {
		sf, err := openSafetensors(filepath.Join(dir, name))
		if err != nil {
			ws.close()
			return nil, err
		}
		ws.files = append(ws.files, sf)
		for tn, t := range sf.tensors {
			if _, dup := ws.tensors[tn]; dup {
				ws.close()
				return nil, fmt.Errorf("duplicate tensor %q (shard %s)", tn, name)
			}
			ws.tensors[tn] = t
		}
	}
	return ws, nil
}

func (ws *weightStore) close() error {
	var firstErr error
	for _, f := range ws.files {
		if err := f.close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if ws.closeFn != nil {
		if err := ws.closeFn(); err != nil && firstErr == nil {
			firstErr = err
		}
		ws.closeFn = nil
	}
	ws.files = nil
	ws.tensors = nil
	return firstErr
}

func pickTensor(ws *weightStore, prefixes []string, suffixes ...string) (*tensor, string, bool) {
	for _, p := range prefixes {
		for _, s := range suffixes {
			name := p + s
			if t, ok := ws.tensors[name]; ok {
				return t, name, true
			}
		}
	}
	return nil, "", false
}

func describeWeightCandidates(prefixes []string, suffixes ...string) string {
	var names []string
	for _, p := range prefixes {
		for _, s := range suffixes {
			names = append(names, p+s)
		}
	}
	return strings.Join(names, " or ")
}

func mustWeight(ws *weightStore, prefixes []string, suffixes ...string) (*tensor, string, error) {
	t, name, ok := pickTensor(ws, prefixes, suffixes...)
	if !ok {
		return nil, "", fmt.Errorf("missing model weight: expected %s", describeWeightCandidates(prefixes, suffixes...))
	}
	return t, name, nil
}

func checkMatrix(t *tensor, name string, rows, cols int) error {
	r, c, err := t.mat2D(name)
	if err != nil {
		return err
	}
	if r != rows || c != cols {
		return fmt.Errorf("tensor %s: expected shape [%d %d], got [%d %d]", name, rows, cols, r, c)
	}
	if t.dtype.quantized() {
		bs := t.dtype.quantBlockSize()
		if cols%bs != 0 {
			return fmt.Errorf("tensor %s: quantized dtype %s requires columns divisible by %d, got %d", name, t.dtype, bs, cols)
		}
	}
	return nil
}

func checkVector(t *tensor, name string, n int) error {
	m, err := t.vec1D(name)
	if err != nil {
		return err
	}
	if m != n {
		return fmt.Errorf("tensor %s: expected shape [%d], got [%d]", name, n, m)
	}
	return nil
}

// toFloat32Vec converts a 1D tensor (norm weight, bias) into a float32 slice.
func toFloat32Vec(t *tensor, name string) ([]float32, error) {
	if len(t.shape) != 1 {
		return nil, fmt.Errorf("tensor %s: expected 1D shape, got %v", name, t.shape)
	}
	if t.dtype.quantized() {
		return nil, fmt.Errorf("tensor %s: quantized dtype %s is not supported for 1D vectors (norms/biases must be F32/F16/BF16)", name, t.dtype)
	}
	n := t.shape[0]
	out := make([]float32, n)
	switch t.dtype {
	case dtypeF32:
		copy(out, t.f32[:n])
	case dtypeBF16:
		for i := 0; i < n; i++ {
			out[i] = bf16ToFloat32(t.u16[i])
		}
	case dtypeF16:
		for i := 0; i < n; i++ {
			out[i] = float16Table[t.u16[i]]
		}
	default:
		return nil, fmt.Errorf("tensor %s: unsupported dtype", name)
	}
	return out, nil
}

// generationConfigJSON mirrors the parts of generation_config.json that are
// relevant for causal generation.
type generationConfigJSON struct {
	DoSample          *bool      `json:"do_sample"`
	Temperature       *float64   `json:"temperature"`
	TopP              *float64   `json:"top_p"`
	TopK              *int       `json:"top_k"`
	RepetitionPenalty *float64   `json:"repetition_penalty"`
	MaxNewTokens      *int       `json:"max_new_tokens"`
	EosTokenID        intOrSlice `json:"eos_token_id"`
}

type genDefaults struct {
	doSample          bool
	temperature       float64
	topP              float64
	topK              int
	repetitionPenalty float64
	maxNewTokens      int
	eosIDs            []int
}

func defaultGenDefaults() genDefaults {
	return genDefaults{
		doSample:          false,
		temperature:       1.0,
		topP:              1.0,
		topK:              0,
		repetitionPenalty: 1.0,
		maxNewTokens:      128,
	}
}

func loadGenDefaults(dir string, cfg *modelConfig) genDefaults {
	d := defaultGenDefaults()
	if localFileExists(dir, "generation_config.json") {
		var g generationConfigJSON
		if err := readJSONFile(filepath.Join(dir, "generation_config.json"), &g); err == nil {
			if g.DoSample != nil {
				d.doSample = *g.DoSample
			}
			if g.Temperature != nil && *g.Temperature > 0 {
				d.temperature = *g.Temperature
			}
			if g.TopP != nil && *g.TopP > 0 {
				d.topP = *g.TopP
			}
			if g.TopK != nil && *g.TopK >= 0 {
				d.topK = *g.TopK
			}
			if g.RepetitionPenalty != nil && *g.RepetitionPenalty > 0 {
				d.repetitionPenalty = *g.RepetitionPenalty
			}
			if g.MaxNewTokens != nil && *g.MaxNewTokens > 0 {
				d.maxNewTokens = *g.MaxNewTokens
			}
			if len(g.EosTokenID) > 0 {
				d.eosIDs = append([]int(nil), g.EosTokenID...)
			}
		}
	}
	if len(d.eosIDs) == 0 {
		d.eosIDs = append([]int(nil), cfg.EosTokenIDs...)
	}
	return d
}

// CausalLM is a loaded causal language model that can generate text. It is
// safe for concurrent use: each Generate/Chat call allocates its own KV cache
// and scratch buffers.
type CausalLM struct {
	model   causalModel
	cfg     *modelConfig
	gen     genDefaults
	weights *weightStore
	device  string
}

// LoadModel loads a causal language model by Hugging Face model ID, or from a
// local directory containing config.json and safetensors weights (or from a
// GGUF file with WithGGUFFile / a direct local .gguf path). Supported
// architectures: Qwen2/Qwen2.5, Llama 3, Qwen3, Qwen3-MoE, Nanbeige,
// MiniMax-M2, Muse Glimmer, Gemma 2, Gemma 3, Mistral/Ministral,
// Phi-3/Phi-3.5/Phi-4-mini/Phi-4, OLMo 2, Granite 3.x and SmolLM3.
func LoadModel(modelID string, opts ...LoadOption) (*CausalLM, error) {
	lc := defaultLoadConfig()
	for _, o := range opts {
		if o != nil {
			o(lc)
		}
	}
	devSpec, err := parseDeviceSpec(lc.device)
	if err != nil {
		return nil, err
	}

	var dir string
	var local bool
	var ggufPath string
	if filePath, isFile, err := localGGUFFileInput(modelID); err != nil {
		return nil, err
	} else if isFile {
		dir = filepath.Dir(filePath)
		local = true
		ggufPath = filePath
	} else {
		dir, local, err = resolveModelDir(modelID, lc)
		if err != nil {
			return nil, err
		}
		ggufName := lc.ggufFile
		if ggufName == "" && local &&
			!localFileExists(dir, "model.safetensors") &&
			!localFileExists(dir, "model.safetensors.index.json") {
			name, err := singleLocalGGUF(dir)
			if err != nil {
				return nil, err
			}
			ggufName = name
		}
		if ggufName != "" {
			p, safe, err := resolveGGUFFilePath(dir, ggufName)
			if err != nil {
				return nil, err
			}
			if !local {
				files := []remoteFile{
					{name: safe},
					{name: "generation_config.json", optional: true},
				}
				if err := lc.ensureFiles(dir, modelID, files); err != nil {
					return nil, err
				}
			}
			if !localFileExists(dir, safe) {
				return nil, fmt.Errorf("GGUF file not found: %s", p)
			}
			ggufPath = p
		} else if !local {
			files := []remoteFile{
				{name: "config.json"},
				{name: "generation_config.json", optional: true},
				{name: "model.safetensors.index.json", optional: true},
			}
			if err := lc.ensureFiles(dir, modelID, files); err != nil {
				return nil, err
			}
			if localFileExists(dir, "model.safetensors.index.json") {
				shards, err := readIndexShards(dir)
				if err != nil {
					return nil, err
				}
				rf := make([]remoteFile, len(shards))
				for i, s := range shards {
					rf[i] = remoteFile{name: s}
				}
				if err := lc.ensureFiles(dir, modelID, rf); err != nil {
					return nil, err
				}
			} else {
				if err := lc.ensureFiles(dir, modelID, []remoteFile{{name: "model.safetensors"}}); err != nil {
					return nil, err
				}
			}
		}
	}

	var cfg *modelConfig
	var gen genDefaults
	var ws *weightStore
	if ggufPath != "" {
		g, err := openGGUF(ggufPath)
		if err != nil {
			return nil, err
		}
		cfg, err = modelConfigFromGGUF(g)
		if err != nil {
			_ = g.close()
			return nil, err
		}
		gen = loadGenDefaults(dir, cfg)
		ws, err = weightStoreFromGGUF(g, cfg)
		if err != nil {
			_ = g.close()
			return nil, err
		}
	} else {
		if !localFileExists(dir, "config.json") {
			return nil, fmt.Errorf("config.json not found in %s", dir)
		}
		configBytes, err := os.ReadFile(filepath.Join(dir, "config.json"))
		if err != nil {
			return nil, err
		}
		cfg, err = parseModelConfig(configBytes)
		if err != nil {
			return nil, err
		}
		gen = loadGenDefaults(dir, cfg)
		ws, err = openWeightStore(dir)
		if err != nil {
			return nil, err
		}
	}

	builder, ok := architectureBuilderFor(cfg.ModelType)
	if !ok {
		ws.close()
		return nil, fmt.Errorf("unsupported model type %q (supported: %s)", cfg.ModelType, supportedModelTypesString())
	}
	mdl, err := builder(cfg, ws)
	if err != nil {
		ws.close()
		return nil, err
	}
	deviceName := "cpu"
	if devSpec.kind != deviceCPU {
		if cudaMdl, cerr := uploadModelToCUDA(mdl, cfg, devSpec.cudaID); cerr != nil {
			if devSpec.kind == deviceCUDA {
				ws.close()
				return nil, fmt.Errorf("load model on cuda:%d: %w", devSpec.cudaID, cerr)
			}
			// WithDevice("auto"): keep the CPU model when CUDA is unavailable
			// or the model does not fit in the device memory.
		} else {
			mdl = cudaMdl
			deviceName = fmt.Sprintf("cuda:%d", devSpec.cudaID)
		}
	}
	return &CausalLM{model: mdl, cfg: cfg, gen: gen, weights: ws, device: deviceName}, nil
}

// Close releases the memory-mapped weight files and any device resources. The
// model must not be used after Close.
func (m *CausalLM) Close() error {
	if m == nil || m.weights == nil {
		return nil
	}
	var firstErr error
	if m.model != nil {
		if err := m.model.close(); err != nil {
			firstErr = err
		}
	}
	if err := m.weights.close(); err != nil && firstErr == nil {
		firstErr = err
	}
	m.weights = nil
	return firstErr
}

// Device returns the device the model runs on: "cpu" or "cuda:<id>".
func (m *CausalLM) Device() string {
	if m == nil {
		return ""
	}
	return m.device
}

// ModelType returns the model family, e.g. "qwen2", "llama", "qwen3",
// "qwen3_moe", "nanbeige", "minimax_m2", "muse_glimmer", "gemma2", "gemma3",
// "mistral", "phi3", "olmo2", "granite" or "smollm3".
func (m *CausalLM) ModelType() string {
	if m == nil || m.cfg == nil {
		return ""
	}
	return m.cfg.ModelType
}

// VocabSize returns the number of logits produced by the model.
func (m *CausalLM) VocabSize() int {
	if m == nil || m.model == nil {
		return 0
	}
	return m.model.vocabSize()
}

// MaxPosition returns the maximum sequence length supported by the model.
func (m *CausalLM) MaxPosition() int {
	if m == nil || m.model == nil {
		return 0
	}
	return m.model.maxPosition()
}
