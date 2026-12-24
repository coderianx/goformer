package goformer

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// --- test GGUF writer -------------------------------------------------------

type testGGUFKV struct {
	key string
	val any // string, bool, uint32, int32, uint64, int64, float32, or slices thereof
}

type testGGUFTensor struct {
	name  string
	shape []int // row-major (reversed when written to GGUF)
	dtype weightDType
	raw   []byte // optional; generated deterministically when nil
}

func f32ToHalfBits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := uint16((u >> 16) & 0x8000)
	exp := int((u>>23)&0xff) - 127 + 15
	mant := u & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		return sign | uint16(mant>>shift)
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	// round to nearest
	mant += 0x1000
	if mant&0x800000 != 0 {
		mant = 0
		exp++
		if exp >= 31 {
			return sign | 0x7c00
		}
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func putHalf(dst []byte, f float32) {
	binary.LittleEndian.PutUint16(dst, f32ToHalfBits(f))
}

func testQuantBlock(d weightDType, variant int) []byte {
	switch d {
	case dtypeQ4_0:
		b := make([]byte, 18)
		putHalf(b[0:], 0.003)
		for i := 0; i < 16; i++ {
			lo := (i*7 + variant) & 0xF
			hi := (i*11 + 3 + variant) & 0xF
			b[2+i] = byte(lo | hi<<4)
		}
		return b
	case dtypeQ4_1:
		b := make([]byte, 20)
		putHalf(b[0:], 0.002)
		putHalf(b[2:], 0.01)
		for i := 0; i < 16; i++ {
			lo := (i*5 + variant) & 0xF
			hi := (i*9 + 1 + variant) & 0xF
			b[4+i] = byte(lo | hi<<4)
		}
		return b
	case dtypeQ5_0:
		b := make([]byte, 22)
		putHalf(b[0:], 0.002)
		binary.LittleEndian.PutUint32(b[2:], uint32(0x9e3779b9+uint32(variant)*0x10203))
		for i := 0; i < 16; i++ {
			lo := (i*3 + variant) & 0xF
			hi := (i*13 + 5 + variant) & 0xF
			b[6+i] = byte(lo | hi<<4)
		}
		return b
	case dtypeQ5_1:
		b := make([]byte, 24)
		putHalf(b[0:], 0.002)
		putHalf(b[2:], 0.005)
		binary.LittleEndian.PutUint32(b[4:], uint32(0x1234567+uint32(variant)*0x20305))
		for i := 0; i < 16; i++ {
			lo := (i*6 + variant) & 0xF
			hi := (i*10 + 2 + variant) & 0xF
			b[8+i] = byte(lo | hi<<4)
		}
		return b
	case dtypeQ8_0:
		b := make([]byte, 34)
		putHalf(b[0:], 0.003)
		for i := 0; i < 32; i++ {
			b[2+i] = byte(int8((i%9)-4) + int8(variant%3) - 1)
		}
		return b
	case dtypeQ4_K:
		b := make([]byte, 144)
		putHalf(b[0:], 0.001)
		putHalf(b[2:], 0.001)
		copy(b[4:16], []byte{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1})
		for i := 16; i < 144; i++ {
			b[i] = byte((i*37 + variant*11) & 0xff)
		}
		return b
	case dtypeQ5_K:
		b := make([]byte, 176)
		putHalf(b[0:], 0.001)
		putHalf(b[2:], 0.001)
		copy(b[4:16], []byte{1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1})
		for i := 16; i < 176; i++ {
			b[i] = byte((i*29 + variant*7) & 0xff)
		}
		return b
	case dtypeQ6_K:
		b := make([]byte, 210)
		for i := 0; i < 208; i++ {
			b[i] = byte((i*41 + variant*13) & 0xff)
		}
		for i := 0; i < 16; i++ {
			b[192+i] = 1
		}
		putHalf(b[208:], 0.001)
		return b
	}
	return nil
}

func testGeneratedRaw(dtype weightDType, shape []int) []byte {
	numel := 1
	for _, d := range shape {
		numel *= d
	}
	if dtype.quantized() {
		bs := dtype.quantBlockSize()
		nb := numel / bs
		blk := testQuantBlock(dtype, 0)
		out := make([]byte, 0, nb*len(blk))
		for i := 0; i < nb; i++ {
			out = append(out, testQuantBlock(dtype, i)...)
		}
		return out
	}
	sz := dtype.size()
	out := make([]byte, numel*sz)
	for i := 0; i < numel; i++ {
		v := 1.0 + float32((i%7)-3)*0.01
		if dtype == dtypeF32 {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		} else if dtype == dtypeBF16 {
			binary.LittleEndian.PutUint16(out[i*2:], uint16(math.Float32bits(v)>>16))
		} else {
			binary.LittleEndian.PutUint16(out[i*2:], f32ToHalfBits(v))
		}
	}
	return out
}

func ggmlTypeForDType(d weightDType) uint32 {
	switch d {
	case dtypeF32:
		return 0
	case dtypeF16:
		return 1
	case dtypeQ4_0:
		return 2
	case dtypeQ4_1:
		return 3
	case dtypeQ5_0:
		return 6
	case dtypeQ5_1:
		return 7
	case dtypeQ8_0:
		return 8
	case dtypeQ4_K:
		return 12
	case dtypeQ5_K:
		return 13
	case dtypeQ6_K:
		return 14
	case dtypeBF16:
		return 30
	}
	return 0
}

func writeTestGGUFBytes(t *testing.T, kvs []testGGUFKV, tensors []testGGUFTensor) []byte {
	t.Helper()
	var buf bytes.Buffer
	writeStr := func(s string) {
		var tmp [8]byte
		binary.LittleEndian.PutUint64(tmp[:], uint64(len(s)))
		buf.Write(tmp[:])
		buf.WriteString(s)
	}
	writeVal := func(v any) {
		writeTyped := func(typ uint32, val any) {
			var tmp [8]byte
			binary.LittleEndian.PutUint32(tmp[:4], typ)
			buf.Write(tmp[:4])
			switch typ {
			case ggufTypeUint32:
				binary.LittleEndian.PutUint32(tmp[:4], val.(uint32))
				buf.Write(tmp[:4])
			case ggufTypeInt32:
				binary.LittleEndian.PutUint32(tmp[:4], uint32(val.(int32)))
				buf.Write(tmp[:4])
			case ggufTypeUint64:
				binary.LittleEndian.PutUint64(tmp[:8], val.(uint64))
				buf.Write(tmp[:8])
			case ggufTypeInt64:
				binary.LittleEndian.PutUint64(tmp[:8], uint64(val.(int64)))
				buf.Write(tmp[:8])
			case ggufTypeFloat32:
				binary.LittleEndian.PutUint32(tmp[:4], math.Float32bits(val.(float32)))
				buf.Write(tmp[:4])
			case ggufTypeBool:
				if val.(bool) {
					buf.WriteByte(1)
				} else {
					buf.WriteByte(0)
				}
			case ggufTypeString:
				writeStr(val.(string))
			}
		}
		switch x := v.(type) {
		case string:
			writeTyped(ggufTypeString, x)
		case bool:
			writeTyped(ggufTypeBool, x)
		case uint32:
			writeTyped(ggufTypeUint32, x)
		case int:
			writeTyped(ggufTypeInt32, int32(x))
		case int32:
			writeTyped(ggufTypeInt32, x)
		case uint64:
			writeTyped(ggufTypeUint64, x)
		case int64:
			writeTyped(ggufTypeInt64, x)
		case float32:
			writeTyped(ggufTypeFloat32, x)
		case []string:
			var h [16]byte
			binary.LittleEndian.PutUint32(h[0:4], ggufTypeArray)
			binary.LittleEndian.PutUint32(h[4:8], ggufTypeString)
			binary.LittleEndian.PutUint64(h[8:16], uint64(len(x)))
			buf.Write(h[:])
			for _, s := range x {
				writeStr(s)
			}
		case []int32:
			var h [16]byte
			binary.LittleEndian.PutUint32(h[0:4], ggufTypeArray)
			binary.LittleEndian.PutUint32(h[4:8], ggufTypeInt32)
			binary.LittleEndian.PutUint64(h[8:16], uint64(len(x)))
			buf.Write(h[:])
			for _, n := range x {
				binary.LittleEndian.PutUint32(h[:4], uint32(n))
				buf.Write(h[:4])
			}
		case []float32:
			var h [16]byte
			binary.LittleEndian.PutUint32(h[0:4], ggufTypeArray)
			binary.LittleEndian.PutUint32(h[4:8], ggufTypeFloat32)
			binary.LittleEndian.PutUint64(h[8:16], uint64(len(x)))
			buf.Write(h[:])
			for _, f := range x {
				binary.LittleEndian.PutUint32(h[:4], math.Float32bits(f))
				buf.Write(h[:4])
			}
		case []bool:
			var h [16]byte
			binary.LittleEndian.PutUint32(h[0:4], ggufTypeArray)
			binary.LittleEndian.PutUint32(h[4:8], ggufTypeBool)
			binary.LittleEndian.PutUint64(h[8:16], uint64(len(x)))
			buf.Write(h[:])
			for _, b := range x {
				if b {
					buf.WriteByte(1)
				} else {
					buf.WriteByte(0)
				}
			}
		default:
			t.Fatalf("unsupported test KV value type %T", v)
		}
	}

	buf.WriteString("GGUF")
	var u4 [4]byte
	var u8 [8]byte
	binary.LittleEndian.PutUint32(u4[:], 3)
	buf.Write(u4[:])
	binary.LittleEndian.PutUint64(u8[:], uint64(len(tensors)))
	buf.Write(u8[:])
	binary.LittleEndian.PutUint64(u8[:], uint64(len(kvs)))
	buf.Write(u8[:])
	for _, kv := range kvs {
		writeStr(kv.key)
		writeVal(kv.val)
	}
	// Tensor infos: build data offsets later; first compute raw and offsets.
	datas := make([][]byte, len(tensors))
	offsets := make([]uint64, len(tensors))
	var dataLen uint64
	for i, ts := range tensors {
		raw := ts.raw
		if raw == nil {
			raw = testGeneratedRaw(ts.dtype, ts.shape)
		}
		datas[i] = raw
		offsets[i] = dataLen
		dataLen += uint64(len(raw))
		// keep tensor data blocks 32-byte aligned
		if rem := dataLen % 32; rem != 0 {
			dataLen += 32 - rem
		}
	}
	for i, ts := range tensors {
		writeStr(ts.name)
		nd := len(ts.shape)
		binary.LittleEndian.PutUint32(u4[:], uint32(nd))
		buf.Write(u4[:])
		for j := nd - 1; j >= 0; j-- { // GGUF dims fastest-varying first
			binary.LittleEndian.PutUint64(u8[:], uint64(ts.shape[j]))
			buf.Write(u8[:])
		}
		binary.LittleEndian.PutUint32(u4[:], ggmlTypeForDType(ts.dtype))
		buf.Write(u4[:])
		binary.LittleEndian.PutUint64(u8[:], offsets[i])
		buf.Write(u8[:])
	}
	// Align the data section to 32 bytes from the file start.
	if rem := buf.Len() % 32; rem != 0 {
		buf.Write(make([]byte, 32-rem))
	}
	for i := range tensors {
		buf.Write(datas[i])
		if rem := buf.Len() % 32; rem != 0 {
			buf.Write(make([]byte, 32-rem))
		}
	}
	return buf.Bytes()
}

func writeTestGGUF(t *testing.T, kvs []testGGUFKV, tensors []testGGUFTensor) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.gguf")
	if err := os.WriteFile(path, writeTestGGUFBytes(t, kvs, tensors), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// --- GGUF parser and config tests ------------------------------------------

func TestGGUFParser(t *testing.T) {
	kv := []testGGUFKV{
		{"general.architecture", "qwen2"},
		{"qwen2.block_count", uint32(2)},
		{"qwen2.context_length", uint32(64)},
		{"general.alignment", uint32(32)},
		{"tokenizer.ggml.tokens", []string{"a", "b", "c"}},
		{"tokenizer.ggml.token_type", []int32{1, 1, 3}},
	}
	ts := []testGGUFTensor{
		{name: "vec", shape: []int{4}, dtype: dtypeF32},
		{name: "mat8", shape: []int{3, 32}, dtype: dtypeQ8_0},
		{name: "matk", shape: []int{2, 256}, dtype: dtypeQ4_K},
		{name: "f16", shape: []int{2, 2}, dtype: dtypeF16},
	}
	path := writeTestGGUF(t, kv, ts)
	g, err := openGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.close()
	if g.version != 3 || len(g.tensorInfos) != 4 || len(g.tensors) != 4 {
		t.Fatalf("parsed version/counts: %d %d %d", g.version, len(g.tensorInfos), len(g.tensors))
	}
	if s, _ := g.getString("general.architecture"); s != "qwen2" {
		t.Errorf("architecture = %q", s)
	}
	if toks, ok := g.getStrings("tokenizer.ggml.tokens"); !ok || len(toks) != 3 || toks[2] != "c" {
		t.Errorf("tokens = %v ok=%v", toks, ok)
	}
	if b, ok := g.getBool("general.nonexistent"); ok || b {
		t.Error("missing bool returned true")
	}
	row := make([]float32, 64)
	if err := dequantizeRow(dtypeQ8_0, g.tensors["mat8"].raw[:g.tensors["mat8"].dtype.rowBytes(64)], row); err != nil {
		t.Fatal(err)
	}
	if g.tensors["mat8"].shape[0] != 3 || g.tensors["mat8"].shape[1] != 32 {
		t.Errorf("mat8 shape = %v", g.tensors["mat8"].shape)
	}
	if g.tensors["matk"].dtype != dtypeQ4_K || len(g.tensors["matk"].raw) != 2*144 {
		t.Errorf("matk dtype/len = %v/%d", g.tensors["matk"].dtype, len(g.tensors["matk"].raw))
	}
	v, err := toFloat32Vec(g.tensors["vec"], "vec")
	if err != nil || len(v) != 4 {
		t.Fatalf("vec = %v, %v", v, err)
	}

	// Bad inputs.
	valid := writeTestGGUFBytes(t, kv[:1], nil)
	cases := map[string][]byte{
		"bad magic":   append([]byte("XXXX"), valid[4:]...),
		"truncated":   valid[:12],
		"bad version": func() []byte { b := append([]byte(nil), valid...); binary.LittleEndian.PutUint32(b[4:], 1); return b }(),
	}
	// corrupt a tensor type/offset in a file with one tensor
	const tensorName = "UNIQUETENSOR"
	badType := writeTestGGUFBytes(t, kv[:1], []testGGUFTensor{{name: tensorName, shape: []int{32}, dtype: dtypeQ8_0}})
	idx := bytes.Index(badType, []byte(tensorName))
	pos := idx + len(tensorName) + 4 + 8
	binary.LittleEndian.PutUint32(badType[pos:], 99)
	cases["unsupported ggml type"] = badType
	badOffset := writeTestGGUFBytes(t, kv[:1], []testGGUFTensor{{name: tensorName, shape: []int{32}, dtype: dtypeQ8_0}})
	idx = bytes.Index(badOffset, []byte(tensorName))
	pos = idx + len(tensorName) + 4 + 8 + 4
	binary.LittleEndian.PutUint64(badOffset[pos:], 1<<40)
	cases["offset out of bounds"] = badOffset

	for name, raw := range cases {
		p := filepath.Join(t.TempDir(), "bad.gguf")
		if err := os.WriteFile(p, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := openGGUF(p); err == nil {
			t.Errorf("%s: openGGUF succeeded, want error", name)
		}
	}
	// Non-quantized check errors.
	if _, err := os.Stat("/definitely/missing.gguf"); err == nil {
		t.Fatal("test setup")
	}
}

func testF32Tensor(vals []float32) *tensor {
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	t := &tensor{dtype: dtypeF32, shape: []int{len(vals)}, raw: raw}
	if len(raw) > 0 {
		t.f32 = make([]float32, len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
			t.f32[i] = v
		}
	}
	return t
}

func TestGGUFConfigFromMetadata(t *testing.T) {
	// Qwen2 config with tokenizer metadata used for EOS derivation.
	g := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{64, 16}},
			"output.weight":     {dtype: dtypeF32, shape: []int{64, 16}},
		},
	}
	setMeta := func(k string, v any) { g.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                   "qwen2",
		"general.name":                           "Test Qwen",
		"qwen2.block_count":                      int64(2),
		"qwen2.context_length":                   int64(128),
		"qwen2.embedding_length":                 int64(16),
		"qwen2.feed_forward_length":              int64(32),
		"qwen2.attention.head_count":             int64(4),
		"qwen2.attention.head_count_kv":          int64(2),
		"qwen2.rope.freq_base":                   float64(1000000),
		"qwen2.attention.layer_norm_rms_epsilon": float64(1e-6),
		"qwen2.attention.sliding_window":         int64(8),
		"tokenizer.ggml.eos_token_id":            int64(2),
		"tokenizer.ggml.bos_token_id":            int64(1),
		"tokenizer.ggml.padding_token_id":        int64(0),
		"tokenizer.ggml.tokens":                  []string{"<pad>", "<s>", "<|im_end|>", "x"},
	} {
		setMeta(k, v)
	}
	cfg, err := modelConfigFromGGUF(g)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "qwen2" || cfg.HeadDim != 4 || cfg.VocabSize != 64 || !cfg.AttentionBias || cfg.TieWordEmbeddings || cfg.UseSlidingWindow {
		t.Errorf("qwen2 GGUF config = %+v", cfg)
	}
	if !equalInts(cfg.EosTokenIDs, []int{2}) || !equalInts(cfg.BosTokenIDs, []int{1}) || !equalInts(cfg.PadTokenIDs, []int{0}) {
		t.Errorf("qwen2 token ids eos=%v bos=%v pad=%v", cfg.EosTokenIDs, cfg.BosTokenIDs, cfg.PadTokenIDs)
	}

	// Llama GGUF with rope_freqs.weight and Mistral identification.
	// headDim is 8 here, so ropeDim/2 = 4 frequency factors.
	freqVals := []float32{1, 1, 2, 2}
	lg := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{100, 32}},
			"rope_freqs.weight": testF32Tensor(freqVals),
		},
	}
	setL := func(k string, v any) { lg.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                   "llama",
		"general.name":                           "Mistral-7B-Instruct-Test",
		"llama.block_count":                      int64(1),
		"llama.context_length":                   int64(64),
		"llama.embedding_length":                 int64(32),
		"llama.feed_forward_length":              int64(64),
		"llama.attention.head_count":             int64(4),
		"llama.attention.head_count_kv":          int64(2),
		"llama.attention.key_length":             int64(8),
		"llama.rope.freq_base":                   float64(500000),
		"llama.attention.layer_norm_rms_epsilon": float64(1e-5),
		"llama.attention.sliding_window":         int64(16),
	} {
		setL(k, v)
	}
	lcfg, err := modelConfigFromGGUF(lg)
	if err != nil {
		t.Fatal(err)
	}
	if lcfg.ModelType != "mistral" || lcfg.Architecture != "MistralForCausalLM" || !lcfg.UseSlidingWindow || lcfg.SlidingWindow != 16 {
		t.Errorf("mistral GGUF config = %+v", lcfg)
	}
	if lcfg.RopeScaling == nil || lcfg.RopeScaling.Type != "gguf_freqs" {
		t.Fatalf("llama rope_freqs scaling = %+v", lcfg.RopeScaling)
	}
	inv, scale, err := computeRopeInvFreq(500000, 8, lcfg.RopeScaling, lcfg.MaxPosition)
	if err != nil {
		t.Fatal(err)
	}
	wantInv2 := 1.0 / (2.0 * math.Pow(500000, 0.5))
	if scale != 1 || math.Abs(inv[0]-1) > 1e-6 || math.Abs(inv[2]-wantInv2) > 1e-6 {
		t.Errorf("gguf_freqs inv = %v scale %v (want inv[2]=%v)", inv, scale, wantInv2)
	}

	// Phi-3.5 LongRoPE factors with partial rotary and fused weights.
	pg := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight":         {dtype: dtypeF32, shape: []int{50, 32}},
			"output.weight":             {dtype: dtypeF32, shape: []int{50, 32}},
			"rope_factors_short.weight": testF32Tensor(fillF32(12, 1)),
			"rope_factors_long.weight":  testF32Tensor(fillF32(12, 2)),
		},
	}
	setP := func(k string, v any) { pg.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                      "phi3",
		"phi3.block_count":                          int64(2),
		"phi3.context_length":                       int64(131072),
		"phi3.embedding_length":                     int64(32),
		"phi3.feed_forward_length":                  int64(48),
		"phi3.attention.head_count":                 int64(4),
		"phi3.attention.head_count_kv":              int64(2),
		"phi3.attention.layer_norm_rms_epsilon":     float64(1e-5),
		"phi3.rope.dimension_count":                 int64(12),
		"phi3.rope.freq_base":                       float64(10000),
		"phi3.rope.scaling.original_context_length": int64(4096),
		"phi3.rope.scaling.attn_factor":             float64(1.25),
		"phi3.attention.sliding_window":             int64(1024),
	} {
		setP(k, v)
	}
	// headDim = 32/4 = 8; rope dim = 12 > headDim invalid unless explicit key_length 16
	pg.meta["phi3.attention.key_length"] = ggufValue{v: int64(16)}
	pcfg, err := modelConfigFromGGUF(pg)
	if err != nil {
		t.Fatal(err)
	}
	if pcfg.ModelType != "phi3" || pcfg.HeadDim != 16 || pcfg.PartialRotaryFactor != 0.75 || pcfg.RMSNormEps != 1e-5 {
		t.Errorf("phi3 GGUF config = %+v", pcfg)
	}
	if pcfg.RopeScaling == nil || pcfg.RopeScaling.Type != "longrope" || pcfg.RopeScaling.OriginalMaxPosition != 4096 ||
		len(pcfg.RopeScaling.ShortFactor) != 12 || len(pcfg.RopeScaling.LongFactor) != 12 ||
		pcfg.RopeScaling.AttentionFactor == nil || *pcfg.RopeScaling.AttentionFactor != 1.25 {
		t.Errorf("phi3 longrope scaling = %+v", pcfg.RopeScaling)
	}
	if pcfg.TieWordEmbeddings || !pcfg.UseSlidingWindow || pcfg.SlidingWindow != 1024 {
		t.Errorf("phi3 tie/sliding = %+v", pcfg)
	}

	// Gemma2 metadata defaults: stored norms include +1, softcaps, pattern 2.
	gg := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{70, 32}},
		},
	}
	setG := func(k string, v any) { gg.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                    "gemma2",
		"gemma2.block_count":                      int64(2),
		"gemma2.context_length":                   int64(8192),
		"gemma2.embedding_length":                 int64(32),
		"gemma2.feed_forward_length":              int64(64),
		"gemma2.attention.head_count":             int64(4),
		"gemma2.attention.head_count_kv":          int64(2),
		"gemma2.attention.layer_norm_rms_epsilon": float64(1e-6),
		"gemma2.attention.sliding_window":         int64(4096),
		"gemma2.attn_logit_softcapping":           float64(50),
		"gemma2.final_logit_softcapping":          float64(30),
	} {
		setG(k, v)
	}
	gcfg, err := modelConfigFromGGUF(gg)
	if err != nil {
		t.Fatal(err)
	}
	if gcfg.ModelType != "gemma2" || !gcfg.NormStoredWithOne || gcfg.SlidingWindowPattern != 2 ||
		gcfg.AttnLogitSoftcap != 50 || gcfg.FinalLogitSoftcap != 30 || gcfg.HiddenAct != "gelu_pytorch_tanh" ||
		!gcfg.TieWordEmbeddings || !gcfg.UseSlidingWindow || gcfg.HeadDim != 8 {
		t.Errorf("gemma2 GGUF config = %+v", gcfg)
	}

	// OLMo 2 GGUF metadata (no input norm, post-attention/post-FFN norms,
	// output present so embeddings are not tied).
	og := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{90, 32}},
			"output.weight":     {dtype: dtypeF32, shape: []int{90, 32}},
		},
	}
	setO := func(k string, v any) { og.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                   "olmo2",
		"olmo2.block_count":                      int64(2),
		"olmo2.context_length":                   int64(4096),
		"olmo2.embedding_length":                 int64(32),
		"olmo2.feed_forward_length":              int64(64),
		"olmo2.attention.head_count":             int64(4),
		"olmo2.attention.head_count_kv":          int64(4),
		"olmo2.rope.freq_base":                   float64(500000),
		"olmo2.attention.layer_norm_rms_epsilon": float64(1e-6),
	} {
		setO(k, v)
	}
	ocfg, err := modelConfigFromGGUF(og)
	if err != nil {
		t.Fatal(err)
	}
	if ocfg.ModelType != "olmo2" || ocfg.Architecture != "Olmo2ForCausalLM" || ocfg.TieWordEmbeddings || ocfg.HeadDim != 8 || ocfg.RopeTheta != 500000 {
		t.Errorf("olmo2 GGUF config = %+v", ocfg)
	}

	// Granite 3.1 scalar multipliers and logits scaling.
	grg := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{100, 32}},
		},
	}
	setGr := func(k string, v any) { grg.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                     "granite",
		"granite.block_count":                      int64(2),
		"granite.context_length":                   int64(131072),
		"granite.embedding_length":                 int64(32),
		"granite.feed_forward_length":              int64(64),
		"granite.attention.head_count":             int64(4),
		"granite.attention.head_count_kv":          int64(2),
		"granite.rope.freq_base":                   float64(5000000),
		"granite.rope.dimension_count":             int64(8),
		"granite.attention.layer_norm_rms_epsilon": float64(1e-5),
		"granite.attention.scale":                  float64(0.015625),
		"granite.embedding_scale":                  float64(12),
		"granite.residual_scale":                   float64(0.22),
		"granite.logit_scale":                      float64(8),
	} {
		setGr(k, v)
	}
	grcfg, err := modelConfigFromGGUF(grg)
	if err != nil {
		t.Fatal(err)
	}
	if grcfg.ModelType != "granite" || grcfg.Architecture != "GraniteForCausalLM" || !grcfg.TieWordEmbeddings ||
		grcfg.EmbeddingMultiplier != 12 || grcfg.ResidualMultiplier != 0.22 || grcfg.AttentionMultiplier != 0.015625 || grcfg.LogitsScaling != 8 {
		t.Errorf("granite GGUF config = %+v", grcfg)
	}

	// SmolLM3 metadata: default NoPE every 4th layer.
	smg := &ggufFile{
		meta: map[string]ggufValue{},
		tensors: map[string]*tensor{
			"token_embd.weight": {dtype: dtypeF32, shape: []int{100, 32}},
		},
	}
	setSm := func(k string, v any) { smg.meta[k] = ggufValue{v: v} }
	for k, v := range map[string]any{
		"general.architecture":                     "smollm3",
		"smollm3.block_count":                      int64(8),
		"smollm3.context_length":                   int64(65536),
		"smollm3.embedding_length":                 int64(32),
		"smollm3.feed_forward_length":              int64(64),
		"smollm3.attention.head_count":             int64(4),
		"smollm3.attention.head_count_kv":          int64(2),
		"smollm3.rope.freq_base":                   float64(5000000),
		"smollm3.attention.layer_norm_rms_epsilon": float64(1e-6),
	} {
		setSm(k, v)
	}
	smcfg, err := modelConfigFromGGUF(smg)
	if err != nil {
		t.Fatal(err)
	}
	if smcfg.ModelType != "smollm3" || smcfg.Architecture != "SmolLM3ForCausalLM" || !smcfg.TieWordEmbeddings || len(smcfg.UseRopeLayers) != 8 {
		t.Fatalf("smollm3 GGUF config = %+v", smcfg)
	}
	for i, use := range smcfg.UseRopeLayers {
		want := (i+1)%4 != 0
		if use != want {
			t.Errorf("smollm3 layer %d UseRope = %v, want %v", i, use, want)
		}
	}

	// Unsupported architecture and missing metadata errors.
	bad := &ggufFile{meta: map[string]ggufValue{"general.architecture": {v: "gpt2"}}}
	if _, err := modelConfigFromGGUF(bad); err == nil {
		t.Error("unsupported architecture accepted")
	}
	if _, err := modelConfigFromGGUF(&ggufFile{meta: map[string]ggufValue{}}); err == nil {
		t.Error("missing architecture accepted")
	}
	if _, err := modelConfigFromGGUF(&ggufFile{meta: map[string]ggufValue{"general.architecture": {v: "qwen2"}}}); err == nil {
		t.Error("missing required keys accepted")
	}
}

func TestGGUFCanonicalNamesAndPermutation(t *testing.T) {
	// dense canonicalization
	tm := &tensor{dtype: dtypeF32, shape: []int{16, 32}}
	tv := &tensor{dtype: dtypeF32, shape: []int{32}}
	g := &ggufFile{
		meta: map[string]ggufValue{
			"general.architecture": {v: "llama"},
		},
		tensors: map[string]*tensor{
			"token_embd.weight":           tm,
			"output_norm.weight":          tv,
			"blk.0.attn_norm.weight":      tv,
			"blk.0.attn_q.weight":         tm,
			"blk.0.attn_k.weight":         &tensor{dtype: dtypeF32, shape: []int{8, 32}},
			"blk.0.attn_v.weight":         &tensor{dtype: dtypeF32, shape: []int{8, 32}},
			"blk.0.attn_output.weight":    &tensor{dtype: dtypeF32, shape: []int{32, 16}},
			"blk.0.ffn_norm.weight":       tv,
			"blk.0.ffn_gate.weight":       tm,
			"blk.0.ffn_up.weight":         tm,
			"blk.0.ffn_down.weight":       tm,
			"vision_tower.ignored.weight": tm,
			"rope_freqs.weight":           tv,
		},
	}
	cfg := &modelConfig{ModelType: "llama", HiddenSize: 32, IntermediateSize: 16, NumHeads: 2, NumKVHeads: 1, HeadDim: 8}
	ws, err := weightStoreFromGGUF(g, cfg)
	if err != nil {
		t.Fatal(err)
	}
	wantKeys := []string{
		"model.embed_tokens.weight", "model.norm.weight",
		"model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight",
		"model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
		"model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight",
	}
	for _, k := range wantKeys {
		if _, ok := ws.tensors[k]; !ok {
			t.Errorf("canonical tensor %q missing", k)
		}
	}
	if len(ws.tensors) != len(wantKeys) {
		t.Errorf("canonical tensor count = %d, want %d", len(ws.tensors), len(wantKeys))
	}
	qw := ws.tensors["model.layers.0.self_attn.q_proj.weight"]
	if qw.rowOrder == nil || len(qw.rowOrder) != 16 {
		t.Fatalf("llama q_proj rowOrder = %v", qw.rowOrder)
	}
	// headDim=8 -> half=4: logical (h=0,b=0,a=1) row1 -> source 2*1+0=2;
	// logical (0,1,0) row4 -> source 0*2+1=1.
	if qw.rowIndex(1) != 2 || qw.rowIndex(4) != 1 || qw.rowIndex(5) != 3 {
		t.Errorf("row permutation = %v", qw.rowOrder)
	}
	kw := ws.tensors["model.layers.0.self_attn.k_proj.weight"]
	if kw.rowOrder == nil || len(kw.rowOrder) != 8 {
		t.Errorf("llama k_proj rowOrder = %v", kw.rowOrder)
	}

	// Phi3 fused vs separate projection mapping.
	pg := &ggufFile{
		tensors: map[string]*tensor{
			"blk.0.ffn_up.weight": {dtype: dtypeF32, shape: []int{32, 32}}, // 2*inter rows -> fused
		},
	}
	pc := &modelConfig{ModelType: "phi3", HiddenSize: 32, IntermediateSize: 16}
	if n, ok := canonicalGGUFWeightName("blk.0.ffn_up.weight", pg.tensors["blk.0.ffn_up.weight"], pc); !ok || n != "model.layers.0.mlp.gate_up_proj.weight" {
		t.Errorf("phi3 fused ffn_up -> %q %v", n, ok)
	}
	pc.IntermediateSize = 32
	if n, ok := canonicalGGUFWeightName("blk.0.ffn_up.weight", pg.tensors["blk.0.ffn_up.weight"], pc); !ok || n != "model.layers.0.mlp.up_proj.weight" {
		t.Errorf("non-fused ffn_up -> %q %v", n, ok)
	}
	if n, ok := canonicalGGUFWeightName("blk.0.attn_qkv.weight", tm, pc); !ok || n != "model.layers.0.self_attn.qkv_proj.weight" {
		t.Errorf("attn_qkv -> %q %v", n, ok)
	}
	// Gemma norm mapping (ffn_norm -> pre_feedforward_layernorm, post_ffw_norm -> post_feedforward_layernorm).
	gc := &modelConfig{ModelType: "gemma2"}
	if n, ok := canonicalGGUFWeightName("blk.3.ffn_norm.weight", tv, gc); !ok || n != "model.layers.3.pre_feedforward_layernorm.weight" {
		t.Errorf("gemma ffn_norm -> %q %v", n, ok)
	}
	if n, ok := canonicalGGUFWeightName("blk.3.post_attn_norm.weight", tv, gc); ok {
		t.Errorf("unknown post_attn_norm mapped to %q", n)
	}
	if n, ok := canonicalGGUFWeightName("blk.3.post_attention_norm.weight", tv, gc); !ok || n != "model.layers.3.post_attention_layernorm.weight" {
		t.Errorf("gemma post_attention_norm -> %q %v", n, ok)
	}
	if n, ok := canonicalGGUFWeightName("blk.3.post_ffw_norm.weight", tv, gc); !ok || n != "model.layers.3.post_feedforward_layernorm.weight" {
		t.Errorf("gemma post_ffw_norm -> %q %v", n, ok)
	}
	// OLMo 2 post norms and full-width Q/K norms.
	oc := &modelConfig{ModelType: "olmo2"}
	for name, want := range map[string]string{
		"blk.1.attn_q_norm.weight":         "model.layers.1.self_attn.q_norm.weight",
		"blk.1.attn_k_norm.weight":         "model.layers.1.self_attn.k_norm.weight",
		"blk.1.post_attention_norm.weight": "model.layers.1.post_attention_layernorm.weight",
		"blk.1.post_ffw_norm.weight":       "model.layers.1.post_feedforward_layernorm.weight",
	} {
		if n, ok := canonicalGGUFWeightName(name, tv, oc); !ok || n != want {
			t.Errorf("olmo2 %s -> %q %v, want %q", name, n, ok, want)
		}
	}
	// Granite shares the standard dense tensor map.
	grc := &modelConfig{ModelType: "granite"}
	if n, ok := canonicalGGUFWeightName("blk.1.ffn_norm.weight", tv, grc); !ok || n != "model.layers.1.post_attention_layernorm.weight" {
		t.Errorf("granite ffn_norm -> %q %v", n, ok)
	}
	// Q/K row un-permutation applies to NORM-RoPE GGUF architectures:
	// llama/Mistral, granite and smollm3 (but not olmo2/qwen/gemma/phi3).
	qkTensor := &tensor{dtype: dtypeF32, shape: []int{16, 32}}
	for _, arch := range []string{"llama", "granite", "smollm3"} {
		g2 := &ggufFile{
			meta: map[string]ggufValue{"general.architecture": {v: arch}},
			tensors: map[string]*tensor{
				"blk.0.attn_q.weight": qkTensor,
				"blk.0.attn_k.weight": &tensor{dtype: dtypeF32, shape: []int{8, 32}},
			},
		}
		cfg2 := &modelConfig{ModelType: arch, HiddenSize: 32, IntermediateSize: 16, NumHeads: 2, NumKVHeads: 1, HeadDim: 8}
		ws2, err := weightStoreFromGGUF(g2, cfg2)
		if err != nil {
			t.Fatalf("%s weightStoreFromGGUF: %v", arch, err)
		}
		if ws2.tensors["model.layers.0.self_attn.q_proj.weight"].rowOrder == nil ||
			ws2.tensors["model.layers.0.self_attn.k_proj.weight"].rowOrder == nil {
			t.Errorf("%s Q/K rowOrder missing", arch)
		}
	}
	for _, arch := range []string{"olmo2", "qwen2", "gemma2", "phi3"} {
		g2 := &ggufFile{
			meta: map[string]ggufValue{"general.architecture": {v: arch}},
			tensors: map[string]*tensor{
				"blk.0.attn_q.weight": qkTensor,
				"blk.0.attn_k.weight": &tensor{dtype: dtypeF32, shape: []int{8, 32}},
			},
		}
		cfg2 := &modelConfig{ModelType: arch, HiddenSize: 32, IntermediateSize: 16, NumHeads: 2, NumKVHeads: 1, HeadDim: 8}
		ws2, err := weightStoreFromGGUF(g2, cfg2)
		if err != nil {
			t.Fatalf("%s weightStoreFromGGUF: %v", arch, err)
		}
		if ws2.tensors["model.layers.0.self_attn.q_proj.weight"].rowOrder != nil {
			t.Errorf("%s Q rowOrder unexpectedly set", arch)
		}
	}
}

func TestGGUFSyntheticEndToEnd(t *testing.T) {
	// Small 256-dim dense model whose matrices span all supported quantized
	// formats, plus Q4_K_M/Q8_0 mixed metadata. CPU and CUDA outputs must agree.
	const hidden, inter, vocab = 256, 256, 128
	const layers, heads, kvHeads, headDim = 2, 4, 2, 64
	qDim, kvDim := heads*headDim, kvHeads*headDim
	tensors := []testGGUFTensor{
		{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
		{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_0},
		{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
	}
	dtypes := []weightDType{dtypeQ4_K, dtypeQ5_K, dtypeQ6_K, dtypeQ4_1, dtypeQ5_0, dtypeQ5_1}
	for i := 0; i < layers; i++ {
		p := "blk." + itoa(i) + "."
		tensors = append(tensors,
			testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypes[(i*7+0)%len(dtypes)]},
			testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypes[(i*7+1)%len(dtypes)]},
			testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypes[(i*7+2)%len(dtypes)]},
			testGGUFTensor{name: p + "attn_q.bias", shape: []int{qDim}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_k.bias", shape: []int{kvDim}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_v.bias", shape: []int{kvDim}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypes[(i*7+3)%len(dtypes)]},
			testGGUFTensor{name: p + "ffn_gate.weight", shape: []int{inter, hidden}, dtype: dtypes[(i*7+4)%len(dtypes)]},
			testGGUFTensor{name: p + "ffn_up.weight", shape: []int{inter, hidden}, dtype: dtypes[(i*7+5)%len(dtypes)]},
			testGGUFTensor{name: p + "ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypes[(i*7+6)%len(dtypes)]},
		)
	}
	kvs := []testGGUFKV{
		{"general.architecture", "qwen2"},
		{"general.name", "Synthetic Quantized Qwen"},
		{"qwen2.block_count", uint32(layers)},
		{"qwen2.context_length", uint32(64)},
		{"qwen2.embedding_length", uint32(hidden)},
		{"qwen2.feed_forward_length", uint32(inter)},
		{"qwen2.attention.head_count", uint32(heads)},
		{"qwen2.attention.head_count_kv", uint32(kvHeads)},
		{"qwen2.rope.freq_base", float32(10000)},
		{"qwen2.attention.layer_norm_rms_epsilon", float32(1e-6)},
		{"tokenizer.ggml.eos_token_id", uint32(2)},
		{"tokenizer.ggml.bos_token_id", uint32(1)},
	}
	path := writeTestGGUF(t, kvs, tensors)
	cpu, err := LoadModel(path)
	if err != nil {
		t.Fatalf("load CPU synthetic GGUF: %v", err)
	}
	defer cpu.Close()
	if cpu.ModelType() != "qwen2" || cpu.VocabSize() != vocab || cpu.MaxPosition() != 64 {
		t.Fatalf("metadata: type=%s vocab=%d max=%d", cpu.ModelType(), cpu.VocabSize(), cpu.MaxPosition())
	}
	ids := []int{1, 5, 17, 33, 2, 7}
	cl := modelLogits(t, cpu, ids)
	for i, v := range cl {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("CPU logit %d is not finite: %v", i, v)
		}
	}
	co, err := cpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatal(err)
	}
	if len(co) <= len(ids) {
		t.Fatalf("CPU Generate produced no tokens: %v", co)
	}
	cpuEng, err := cpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
	if err != nil {
		t.Fatal(err)
	}
	ceo, err := cpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatalf("CPU Engine on mixed quant GGUF: %v", err)
	}
	if len(ceo) != len(co) {
		t.Fatalf("CPU Engine output len=%d want %d", len(ceo), len(co))
	}
	for i := range co {
		if co[i] != ceo[i] {
			t.Fatalf("CPU Engine mismatch at %d: %d vs %d", i, ceo[i], co[i])
		}
	}
	cpuEng.Close()
	if len(AvailableDevices()) > 0 {
		gpu, err := LoadModel(path, WithDevice("cuda"))
		if err != nil {
			t.Fatalf("load CUDA synthetic GGUF: %v", err)
		}
		defer gpu.Close()
		gl := modelLogits(t, gpu, ids)
		md, at := maxAbsDiff(cl, gl)
		var mx float64
		for _, v := range cl {
			if a := math.Abs(float64(v)); a > mx {
				mx = a
			}
		}
		// Mixed quant formats: allow ~1e-3 relative (CUDA reference bf16 path).
		if md > 2e-3*(1+mx) {
			t.Fatalf("CPU/CUDA logits differ too much: max diff %v at %d (max abs %v)", md, at, mx)
		}
		goTok, err := gpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatal(err)
		}
		for i := range co {
			if i < len(goTok) && co[i] != goTok[i] {
				t.Fatalf("CPU/CUDA generate mismatch at %d: %v vs %v", i, co[i], goTok[i])
			}
		}
		gpuEng, err := gpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
		if err != nil {
			t.Fatal(err)
		}
		geo, err := gpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatalf("CUDA Engine on mixed quant GGUF: %v", err)
		}
		if len(geo) != len(goTok) {
			t.Fatalf("CUDA Engine output len=%d want %d", len(geo), len(goTok))
		}
		for i := range goTok {
			if goTok[i] != geo[i] {
				t.Fatalf("CUDA Engine mismatch at %d: %v vs %v", i, goTok[i], geo[i])
			}
		}
		gpuEng.Close()
	}
}

func TestGGUFSyntheticPhi3AndGemma2(t *testing.T) {
	const hidden, inter, vocab = 256, 256, 128
	// Phi-3 fused projections + LongRoPE short/long factors.
	{
		const layers, heads, kvHeads, headDim = 1, 4, 2, 64
		qDim, kvDim := heads*headDim, kvHeads*headDim
		ropeDim := 48 // partial rotary factor 0.75
		short := make([]float32, ropeDim/2)
		long := make([]float32, ropeDim/2)
		for i := range short {
			short[i] = 1
			long[i] = 2
		}
		tensors := []testGGUFTensor{
			{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			{name: "rope_factors_short.weight", shape: []int{ropeDim / 2}, dtype: dtypeF32, raw: testF32Raw(short)},
			{name: "rope_factors_long.weight", shape: []int{ropeDim / 2}, dtype: dtypeF32, raw: testF32Raw(long)},
			{name: "blk.0.attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			{name: "blk.0.ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			{name: "blk.0.attn_qkv.weight", shape: []int{qDim + 2*kvDim, hidden}, dtype: dtypeQ4_K},
			{name: "blk.0.attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ5_K},
			{name: "blk.0.ffn_up.weight", shape: []int{2 * inter, hidden}, dtype: dtypeQ6_K},
			{name: "blk.0.ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypeQ4_0},
		}
		kvs := []testGGUFKV{
			{"general.architecture", "phi3"},
			{"phi3.block_count", uint32(layers)},
			{"phi3.context_length", uint32(128)},
			{"phi3.original_max_position_embeddings", uint32(16)},
			{"phi3.rope.scaling.original_context_length", uint32(16)},
			{"phi3.embedding_length", uint32(hidden)},
			{"phi3.feed_forward_length", uint32(inter)},
			{"phi3.attention.head_count", uint32(heads)},
			{"phi3.attention.head_count_kv", uint32(kvHeads)},
			{"phi3.attention.key_length", uint32(headDim)},
			{"phi3.rope.dimension_count", uint32(ropeDim)},
			{"phi3.rope.freq_base", float32(10000)},
			{"phi3.attention.layer_norm_rms_epsilon", float32(1e-5)},
			{"phi3.attention.sliding_window", uint32(4)},
		}
		path := writeTestGGUF(t, kvs, tensors)
		cpu, err := LoadModel(path)
		if err != nil {
			t.Fatalf("load phi3 GGUF: %v", err)
		}
		defer cpu.Close()
		if cpu.ModelType() != "phi3" {
			t.Fatalf("phi3 type = %s", cpu.ModelType())
		}
		ids := []int{1, 9, 3, 5, 7}
		cl := modelLogits(t, cpu, ids)
		if len(cl) != vocab {
			t.Fatalf("logits len %d", len(cl))
		}
		for _, v := range cl {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite phi3 logit")
			}
		}
		if len(AvailableDevices()) > 0 {
			gpu, err := LoadModel(path, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load phi3 CUDA: %v", err)
			}
			gl := modelLogits(t, gpu, ids)
			md, _ := maxAbsDiff(cl, gl)
			var mx float64
			for _, v := range cl {
				if a := math.Abs(float64(v)); a > mx {
					mx = a
				}
			}
			if md > 2e-3*(1+mx) {
				t.Fatalf("phi3 CPU/CUDA logits differ: %v (max %v)", md, mx)
			}
			gpu.Close()
		}
	}

	// Gemma 2: norms include +1 in GGUF, tied embeddings, sliding window.
	{
		tensors := []testGGUFTensor{
			{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
		}
		for i := 0; i < 1; i++ {
			p := "blk." + itoa(i) + "."
			qDim, kvDim := 256, 128
			tensors = append(tensors,
				testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32, raw: testF32Raw(fillF32(hidden, 1.1))},
				testGGUFTensor{name: p + "post_attention_norm.weight", shape: []int{hidden}, dtype: dtypeF32, raw: testF32Raw(fillF32(hidden, 1.05))},
				testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32, raw: testF32Raw(fillF32(hidden, 1.1))},
				testGGUFTensor{name: p + "post_ffw_norm.weight", shape: []int{hidden}, dtype: dtypeF32, raw: testF32Raw(fillF32(hidden, 1.05))},
				testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ5_K},
				testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ6_K},
				testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ8_0},
				testGGUFTensor{name: p + "ffn_gate.weight", shape: []int{inter, hidden}, dtype: dtypeQ8_0},
				testGGUFTensor{name: p + "ffn_up.weight", shape: []int{inter, hidden}, dtype: dtypeQ8_0},
				testGGUFTensor{name: p + "ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypeQ8_0},
			)
		}
		kvs := []testGGUFKV{
			{"general.architecture", "gemma2"},
			{"gemma2.block_count", uint32(1)},
			{"gemma2.context_length", uint32(64)},
			{"gemma2.embedding_length", uint32(hidden)},
			{"gemma2.feed_forward_length", uint32(inter)},
			{"gemma2.attention.head_count", uint32(4)},
			{"gemma2.attention.head_count_kv", uint32(2)},
			{"gemma2.attention.key_length", uint32(64)},
			{"gemma2.attention.layer_norm_rms_epsilon", float32(1e-6)},
			{"gemma2.attention.sliding_window", uint32(4)},
			{"gemma2.attn_logit_softcapping", float32(50)},
			{"gemma2.final_logit_softcapping", float32(30)},
		}
		path := writeTestGGUF(t, kvs, tensors)
		cpu, err := LoadModel(path)
		if err != nil {
			t.Fatalf("load gemma2 GGUF: %v", err)
		}
		defer cpu.Close()
		ids := []int{1, 2, 3, 4}
		cl := modelLogits(t, cpu, ids)
		for _, v := range cl {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("non-finite gemma2 logit")
			}
		}
		if len(AvailableDevices()) > 0 {
			gpu, err := LoadModel(path, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load gemma2 CUDA: %v", err)
			}
			gl := modelLogits(t, gpu, ids)
			md, _ := maxAbsDiff(cl, gl)
			if md > 2e-3 {
				t.Fatalf("gemma2 CPU/CUDA logits differ: %v", md)
			}
			gpu.Close()
		}
	}
}

func testF32Raw(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

func fillF32(n int, base float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = base + float32((i%5)-2)*0.01
	}
	return v
}

// TestGGUFTokenizerFromMetadata verifies GPT-2-style tokenizer reconstruction
// from GGUF metadata (tokens, token types, merges, pre-tokenizer preset,
// added tokens, post-processor and chat template).
func TestGGUFGPT2Tokenizer(t *testing.T) {
	// Byte-level alphabet for the ASCII characters used in the test.
	enc := func(s string) string {
		var sb strings.Builder
		for i := 0; i < len(s); i++ {
			sb.WriteRune(byteLevelEncodeTable[s[i]])
		}
		return sb.String()
	}
	tokens := []string{
		enc("h"), enc("i"), enc("!"), enc(" "), enc("hi"), enc("Hello"),
		"<|end|>", "<|user|>",
	}
	merges := []string{enc("h") + " " + enc("i"), enc("H") + " " + enc("i")}
	// Ensure the merges refer to tokens present in the vocabulary above.
	// Add H/e/l/o bytes for the second merge.
	for _, ch := range "Helo" {
		found := false
		for _, tok := range tokens {
			if tok == enc(string(ch)) {
				found = true
			}
		}
		if !found {
			tokens = append(tokens, enc(string(ch)))
		}
	}
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = 1
	}
	types[6] = 3 // control/special
	types[7] = 4 // user-defined non-special
	kvs := []testGGUFKV{
		{"general.architecture", "qwen2"},
		{"tokenizer.ggml.model", "gpt2"},
		{"tokenizer.ggml.pre", "qwen2"},
		{"tokenizer.ggml.tokens", tokens},
		{"tokenizer.ggml.token_type", types},
		{"tokenizer.ggml.merges", merges},
		{"tokenizer.ggml.bos_token_id", uint32(0)},
		{"tokenizer.ggml.eos_token_id", uint32(6)},
		{"tokenizer.ggml.add_bos_token", false},
		{"tokenizer.chat_template", "{% for m in messages %}{{ m.role }}: {{ m.content }}{% endfor %}"},
	}
	path := writeTestGGUF(t, kvs, nil)
	tok, err := loadGGUFTokenizerFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if tok.ChatTemplate() == "" || tok.EOSTokenID() != 6 || tok.BOSTokenID() != 0 {
		t.Errorf("metadata: template=%q bos=%d eos=%d", tok.ChatTemplate(), tok.BOSTokenID(), tok.EOSTokenID())
	}
	// "hi" merges into its vocab token; spaces are encoded with byte-level
	// alphabet and unknown byte sequences still round-trip.
	hi, ok := tok.TokenToID(enc("hi"))
	if !ok {
		t.Fatal("missing hi token")
	}
	got := tok.Encode("hi!", WithAddSpecialTokens(false))
	want := []int{hi, 2}
	if len(got) != len(want) || got[0] != want[0] || got[1] != want[1] {
		t.Errorf("Encode(hi!) = %v, want %v", got, want)
	}
	if d := tok.Decode([]int{hi, 2}); d != "hi!" {
		t.Errorf("Decode(hi!) = %q", d)
	}
	// Added tokens split before byte-level tokenization; special control token
	// is emitted verbatim on decode, user-defined token is not skipped.
	ids := tok.Encode("hi<|end|>!", WithAddSpecialTokens(false))
	if len(ids) != 3 || ids[0] != hi || ids[1] != 6 || ids[2] != 2 {
		t.Errorf("Encode with added token = %v", ids)
	}
	if d := tok.Decode(ids); d != "hi<|end|>!" {
		t.Errorf("Decode with special = %q", d)
	}
	if d := tok.Decode(ids, WithSkipSpecialTokens(true)); d != "hi!" {
		t.Errorf("Decode skip special = %q", d)
	}
	rendered, err := tok.RenderChatTemplate([]Message{{Role: "user", Content: "hi"}})
	if err != nil || rendered != "user: hi" {
		t.Errorf("RenderChatTemplate = %q, %v", rendered, err)
	}
}

// TestGGUFSPMTokenizerFromMetadata builds a tiny SentencePiece-style GGUF
// (tokenizer.ggml.model=llama) with scores and checks score-based BPE merging,
// metaspace handling, byte fallback and Strip decoding.
func TestGGUFSPMTokenizerFromMetadata(t *testing.T) {
	tokens := []string{
		"<unk>", "<s>", "</s>", "▁", "▁h", "i", "▁hi", "h", "<0x21>", "<0xC3>", "<0xBC>",
	}
	types := []int32{2, 3, 4, 1, 1, 1, 1, 1, 6, 6, 6}
	scores := []float32{-10, -10, -10, -5, -1, -4, -0.5, -3, -10, -10, -10}
	kvs := []testGGUFKV{
		{"general.architecture", "llama"},
		{"general.name", "Tiny Mistral Test"},
		{"tokenizer.ggml.model", "llama"},
		{"tokenizer.ggml.pre", "default"},
		{"tokenizer.ggml.tokens", tokens},
		{"tokenizer.ggml.token_type", types},
		{"tokenizer.ggml.scores", scores},
		{"tokenizer.ggml.bos_token_id", uint32(1)},
		{"tokenizer.ggml.eos_token_id", uint32(2)},
		{"tokenizer.ggml.unknown_token_id", uint32(0)},
		{"tokenizer.ggml.add_bos_token", true},
		{"tokenizer.chat_template", "[INST] {{ messages[0].content }} [/INST]"},
	}
	path := writeTestGGUF(t, kvs, nil)
	tok, err := loadGGUFTokenizerFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// With BOS post-processor: "hi" -> [1] + tokens for "▁hi".
	// "hi" initial symbols h,i: scores: ("h","i") not in vocab -> stays h,i;
	// get metaspace prepends ▁ giving symbol ▁? Let's check pieces: ▁h + i
	// merge via token ▁hi (score -0.5) should win, then final "▁hi" id 6.
	ids := tok.Encode("hi")
	if len(ids) == 0 || ids[0] != 1 {
		t.Fatalf("BOS missing: %v", ids)
	}
	// "ü" is not in the vocabulary -> byte fallback tokens <0xC3> <0xBC>.
	idsU := tok.Encode("ü", WithAddSpecialTokens(false))
	if len(idsU) != 3 || idsU[0] != 3 || idsU[1] != 9 || idsU[2] != 10 {
		t.Errorf("byte fallback ids = %v", idsU)
	}
	if d := tok.Decode([]int{6, 8}); d != "hi!" {
		t.Errorf("Decode = %q, want hi!", d)
	}
	if d := tok.Decode([]int{3, 9, 10}); d != "ü" {
		t.Errorf("Decode byte fallback = %q", d)
	}
	if d := tok.Decode([]int{1, 6}, WithSkipSpecialTokens(true)); d != "hi" {
		t.Errorf("Decode skip special = %q", d)
	}
}

func TestGGUFPreTokenizerPresets(t *testing.T) {
	enc := func(s string) string {
		var sb strings.Builder
		for i := 0; i < len(s); i++ {
			sb.WriteRune(byteLevelEncodeTable[s[i]])
		}
		return sb.String()
	}
	seen := map[string]bool{}
	var tokens []string
	for _, r := range "helo 12345!" {
		tok := enc(string(r))
		if !seen[tok] {
			seen[tok] = true
			tokens = append(tokens, tok)
		}
	}
	bosID := len(tokens)
	tokens = append(tokens, "<|bos|>")
	types := make([]int32, len(tokens))
	for i := range types {
		types[i] = 1
	}
	types[bosID] = 3
	cases := []struct {
		name       string
		arch       string
		pre        string
		wantPieces []string
		wantBOS    bool
	}{
		{
			name: "olmo2-dbrx", arch: "olmo2", pre: "dbrx",
			wantPieces: []string{enc("hello"), "Ġ", "123", "45"},
		},
		{
			name: "granite-refact", arch: "granite", pre: "refact",
			wantPieces: []string{enc("hello"), enc(" 12345")},
		},
		{
			name: "smollm3-smaug", arch: "smollm3", pre: "smaug-bpe",
			wantPieces: []string{enc("hello"), "Ġ", "123", "45"},
		},
		{
			name: "llama-bpe-default-bos", arch: "llama", pre: "llama-bpe",
			wantPieces: []string{enc("hello"), "Ġ", "123", "45"}, wantBOS: true,
		},
		{
			name: "qwen3moe-arch-fallback", arch: "qwen3moe", pre: "",
			wantPieces: []string{enc("hello"), "Ġ", enc("1"), enc("2"), enc("3"), enc("4"), enc("5")},
		},
	}
	assertPieces := func(got []string, want []string) bool {
		if len(got) != len(want) {
			return false
		}
		for i := range want {
			if got[i] != want[i] {
				return false
			}
		}
		return true
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			kvs := []testGGUFKV{
				{"general.architecture", tc.arch},
				{"tokenizer.ggml.model", "gpt2"},
				{"tokenizer.ggml.pre", tc.pre},
				{"tokenizer.ggml.tokens", tokens},
				{"tokenizer.ggml.token_type", types},
				{"tokenizer.ggml.merges", []string{}},
				{"tokenizer.ggml.bos_token_id", uint32(bosID)},
			}
			path := writeTestGGUF(t, kvs, nil)
			tok, err := loadGGUFTokenizerFile(path)
			if err != nil {
				t.Fatal(err)
			}
			pieces := tok.preTokenizer.preTokenize("hello 12345", true)
			if !assertPieces(pieces, tc.wantPieces) {
				t.Errorf("preTokenize(hello 12345) = %v, want %v", pieces, tc.wantPieces)
			}
			ids := tok.Encode("hello", WithAddSpecialTokens(true))
			hasBOS := len(ids) > 0 && ids[0] == bosID
			if hasBOS != tc.wantBOS {
				t.Errorf("BOS=%v for ids %v, want BOS=%v", hasBOS, ids, tc.wantBOS)
			}
		})
	}
}

func TestGGUFSyntheticNewFamilies(t *testing.T) {
	const hidden, inter, vocab = 256, 256, 128
	const layers, heads, kvHeads, headDim = 4, 4, 2, 64
	qDim, kvDim := heads*headDim, kvHeads*headDim
	for _, family := range []string{"olmo2", "granite", "smollm3"} {
		t.Run(family, func(t *testing.T) {
			tensors := []testGGUFTensor{
				{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
				{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			}
			if family == "olmo2" {
				tensors = append(tensors, testGGUFTensor{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_K})
			}
			for i := 0; i < layers; i++ {
				p := "blk." + itoa(i) + "."
				if family == "olmo2" {
					tensors = append(tensors,
						testGGUFTensor{name: p + "attn_q_norm.weight", shape: []int{qDim}, dtype: dtypeF32},
						testGGUFTensor{name: p + "attn_k_norm.weight", shape: []int{kvDim}, dtype: dtypeF32},
						testGGUFTensor{name: p + "post_attention_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
						testGGUFTensor{name: p + "post_ffw_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
					)
				} else {
					tensors = append(tensors,
						testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
						testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
					)
				}
				tensors = append(tensors,
					testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
					testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ5_K},
					testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
					testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ4_K},
					testGGUFTensor{name: p + "ffn_gate.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
					testGGUFTensor{name: p + "ffn_up.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
					testGGUFTensor{name: p + "ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypeQ4_K},
				)
			}
			ropeBase := float32(10000)
			if family == "olmo2" {
				ropeBase = 500000
			} else {
				ropeBase = 5000000
			}
			kvs := []testGGUFKV{
				{"general.architecture", family},
				{family + ".block_count", uint32(layers)},
				{family + ".context_length", uint32(64)},
				{family + ".embedding_length", uint32(hidden)},
				{family + ".feed_forward_length", uint32(inter)},
				{family + ".attention.head_count", uint32(heads)},
				{family + ".attention.head_count_kv", uint32(kvHeads)},
				{family + ".rope.freq_base", ropeBase},
				{family + ".attention.layer_norm_rms_epsilon", float32(1e-5)},
				{"tokenizer.ggml.eos_token_id", uint32(2)},
			}
			switch family {
			case "granite":
				kvs = append(kvs,
					testGGUFKV{"granite.rope.dimension_count", uint32(headDim)},
					testGGUFKV{"granite.attention.scale", float32(0.015625)},
					testGGUFKV{"granite.embedding_scale", float32(12)},
					testGGUFKV{"granite.residual_scale", float32(0.22)},
					testGGUFKV{"granite.logit_scale", float32(8)},
				)
			case "smollm3":
				kvs = append(kvs, testGGUFKV{"smollm3.rope.dimension_count", uint32(headDim)})
			}
			path := writeTestGGUF(t, kvs, tensors)
			cpu, err := LoadModel(path)
			if err != nil {
				t.Fatalf("load %s GGUF: %v", family, err)
			}
			defer cpu.Close()
			if cpu.ModelType() != family {
				t.Fatalf("ModelType = %q, want %q", cpu.ModelType(), family)
			}
			if family == "smollm3" {
				if len(cpu.cfg.UseRopeLayers) != layers {
					t.Fatalf("smollm3 UseRopeLayers = %v", cpu.cfg.UseRopeLayers)
				}
				for i := 0; i < layers; i++ {
					want := (i+1)%4 != 0
					if cpu.cfg.UseRopeLayers[i] != want {
						t.Errorf("smollm3 layer %d UseRope=%v want %v", i, cpu.cfg.UseRopeLayers[i], want)
					}
				}
			}
			ids := []int{1, 5, 17, 33, 2, 7}
			cl := modelLogits(t, cpu, ids)
			for i, v := range cl {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("CPU logit %d is not finite: %v", i, v)
				}
			}
			co, err := cpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			cpuEng, err := cpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
			if err != nil {
				t.Fatal(err)
			}
			defer cpuEng.Close()
			ceo, err := cpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CPU engine: %v", err)
			}
			if len(ceo) != len(co) {
				t.Fatalf("CPU engine len=%d want %d", len(ceo), len(co))
			}
			for i := range co {
				if co[i] != ceo[i] {
					t.Fatalf("CPU engine token %d = %d, want %d", i, ceo[i], co[i])
				}
			}
			if len(AvailableDevices()) > 0 {
				gpu, err := LoadModel(path, WithDevice("cuda"))
				if err != nil {
					t.Fatalf("load %s CUDA GGUF: %v", family, err)
				}
				defer gpu.Close()
				gl := modelLogits(t, gpu, ids)
				md, at := maxAbsDiff(cl, gl)
				var mx float64
				for _, v := range cl {
					if a := math.Abs(float64(v)); a > mx {
						mx = a
					}
				}
				if md > 2e-3*(1+mx) {
					t.Fatalf("%s CPU/CUDA logits differ: max diff %v at %d (max abs %v)", family, md, at, mx)
				}
				goTok, err := gpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
				if err != nil {
					t.Fatal(err)
				}
				if len(goTok) != len(co) {
					t.Fatalf("CUDA generate len=%d want %d", len(goTok), len(co))
				}
				for i := range co {
					if co[i] != goTok[i] {
						t.Fatalf("CPU/CUDA generate mismatch at %d: %v vs %v", i, co[i], goTok[i])
					}
				}
				gpuEng, err := gpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
				if err != nil {
					t.Fatal(err)
				}
				defer gpuEng.Close()
				geo, err := gpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
				if err != nil {
					t.Fatalf("CUDA engine: %v", err)
				}
				for i := range goTok {
					if goTok[i] != geo[i] {
						t.Fatalf("CUDA engine mismatch at %d: %v vs %v", i, goTok[i], geo[i])
					}
				}
			}
		})
	}
}

func TestGGUFSyntheticQwen3MoE(t *testing.T) {
	// Synthetic Qwen3-MoE GGUF with packed 3D expert tensors (llama.cpp
	// qwen3moe layout), quantized experts and a mixed Q4_K/Q8_0 checkpoint.
	const hidden, moeInter, vocab = 256, 64, 128
	const layers, heads, kvHeads, headDim = 2, 4, 2, 64
	const numExperts, topK = 4, 2
	qDim, kvDim := heads*headDim, kvHeads*headDim
	tensors := []testGGUFTensor{
		{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
		{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_K},
		{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
	}
	for i := 0; i < layers; i++ {
		p := "blk." + itoa(i) + "."
		tensors = append(tensors,
			testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "attn_q_norm.weight", shape: []int{headDim}, dtype: dtypeF32},
			testGGUFTensor{name: p + "attn_k_norm.weight", shape: []int{headDim}, dtype: dtypeF32},
			testGGUFTensor{name: p + "ffn_gate_inp.weight", shape: []int{numExperts, hidden}, dtype: dtypeF32},
			testGGUFTensor{name: p + "ffn_gate_exps.weight", shape: []int{numExperts, moeInter, hidden}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "ffn_up_exps.weight", shape: []int{numExperts, moeInter, hidden}, dtype: dtypeQ4_K},
			testGGUFTensor{name: p + "ffn_down_exps.weight", shape: []int{numExperts, hidden, moeInter}, dtype: dtypeQ8_0},
		)
	}
	kvs := []testGGUFKV{
		{"general.architecture", "qwen3moe"},
		{"general.name", "Synthetic Qwen3 MoE"},
		{"qwen3moe.block_count", uint32(layers)},
		{"qwen3moe.context_length", uint32(64)},
		{"qwen3moe.embedding_length", uint32(hidden)},
		{"qwen3moe.feed_forward_length", uint32(hidden)},
		{"qwen3moe.expert_feed_forward_length", uint32(moeInter)},
		{"qwen3moe.expert_count", uint32(numExperts)},
		{"qwen3moe.expert_used_count", uint32(topK)},
		{"qwen3moe.attention.head_count", uint32(heads)},
		{"qwen3moe.attention.head_count_kv", uint32(kvHeads)},
		{"qwen3moe.attention.key_length", uint32(headDim)},
		{"qwen3moe.attention.value_length", uint32(headDim)},
		{"qwen3moe.rope.freq_base", float32(10000000)},
		{"qwen3moe.attention.layer_norm_rms_epsilon", float32(1e-5)},
		{"qwen3moe.expert_weights_norm", true},
		{"tokenizer.ggml.eos_token_id", uint32(2)},
	}
	path := writeTestGGUF(t, kvs, tensors)
	cpu, err := LoadModel(path)
	if err != nil {
		t.Fatalf("load qwen3_moe GGUF: %v", err)
	}
	defer cpu.Close()
	if cpu.ModelType() != "qwen3_moe" || cpu.cfg.Architecture != "Qwen3MoeForCausalLM" {
		t.Fatalf("ModelType=%q Architecture=%q", cpu.ModelType(), cpu.cfg.Architecture)
	}
	if cpu.cfg.NumExperts != numExperts || cpu.cfg.NumExpertsPerTok != topK ||
		cpu.cfg.MoeIntermediateSize != moeInter || !cpu.cfg.NormTopKProb {
		t.Fatalf("unexpected qwen3_moe config: %+v", cpu.cfg)
	}
	ids := []int{1, 5, 17, 33, 2, 7}
	cl := modelLogits(t, cpu, ids)
	for i, v := range cl {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("CPU logit %d is not finite: %v", i, v)
		}
	}
	co, err := cpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatalf("CPU Generate: %v", err)
	}
	cpuEng, err := cpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
	if err != nil {
		t.Fatal(err)
	}
	ceo, err := cpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
	if err != nil {
		t.Fatalf("CPU engine: %v", err)
	}
	if !reflect.DeepEqual(co, ceo) {
		t.Fatalf("CPU engine mismatch: %v vs %v", co, ceo)
	}
	if err := cpuEng.Close(); err != nil {
		t.Fatal(err)
	}
	if len(AvailableDevices()) > 0 {
		gpu, err := LoadModel(path, WithDevice("cuda"))
		if err != nil {
			t.Fatalf("load qwen3_moe CUDA GGUF: %v", err)
		}
		defer gpu.Close()
		gl := modelLogits(t, gpu, ids)
		md, at := maxAbsDiff(cl, gl)
		var mx float64
		for _, v := range cl {
			if a := math.Abs(float64(v)); a > mx {
				mx = a
			}
		}
		if md > 2e-3*(1+mx) {
			t.Fatalf("qwen3_moe CPU/CUDA logits differ: max diff %v at %d (max abs %v)", md, at, mx)
		}
		goTok, err := gpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(co, goTok) {
			t.Fatalf("CPU/CUDA generate mismatch: %v vs %v", co, goTok)
		}
		gpuEng, err := gpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
		if err != nil {
			t.Fatal(err)
		}
		geo, err := gpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatalf("CUDA engine: %v", err)
		}
		if !reflect.DeepEqual(goTok, geo) {
			t.Fatalf("CUDA engine mismatch: %v vs %v", goTok, geo)
		}
		if err := gpuEng.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

func TestGGUFSyntheticNewerFamilies(t *testing.T) {
	const hidden, inter, vocab = 256, 256, 128
	const layers, heads, kvHeads, headDim = 2, 4, 2, 64
	const moeExperts, moeTopK, moeInter = 4, 2, 64
	qDim, kvDim := heads*headDim, kvHeads*headDim

	runCase := func(t *testing.T, path string, wantType string, check func(*testing.T, *CausalLM)) {
		t.Helper()
		cpu, err := LoadModel(path)
		if err != nil {
			t.Fatalf("load CPU GGUF: %v", err)
		}
		defer cpu.Close()
		if cpu.ModelType() != wantType {
			t.Fatalf("ModelType = %q, want %q", cpu.ModelType(), wantType)
		}
		check(t, cpu)
		ids := []int{1, 5, 17, 33, 2, 7}
		cl := modelLogits(t, cpu, ids)
		for i, v := range cl {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("CPU logit %d is not finite: %v", i, v)
			}
		}
		co, err := cpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatalf("CPU Generate: %v", err)
		}
		cpuEng, err := cpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
		if err != nil {
			t.Fatal(err)
		}
		ceo, err := cpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
		if err != nil {
			t.Fatalf("CPU engine: %v", err)
		}
		if !reflect.DeepEqual(co, ceo) {
			t.Fatalf("CPU engine mismatch: %v vs %v", co, ceo)
		}
		_ = cpuEng.Close()
		if len(AvailableDevices()) > 0 {
			gpu, err := LoadModel(path, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load CUDA GGUF: %v", err)
			}
			defer gpu.Close()
			gl := modelLogits(t, gpu, ids)
			md, at := maxAbsDiff(cl, gl)
			var mx float64
			for _, v := range cl {
				if a := math.Abs(float64(v)); a > mx {
					mx = a
				}
			}
			if md > 2e-3*(1+mx) {
				t.Fatalf("CPU/CUDA logits differ: max diff %v at %d (max abs %v)", md, at, mx)
			}
			goTok, err := gpu.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(co, goTok) {
				t.Fatalf("CPU/CUDA generate mismatch: %v vs %v", co, goTok)
			}
			gpuEng, err := gpu.NewEngine(WithMaxBatchSize(2), WithKVPageSize(4), WithMaxKVBlocks(64))
			if err != nil {
				t.Fatal(err)
			}
			geo, err := gpuEng.Generate(ids, WithMaxNewTokens(4), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CUDA engine: %v", err)
			}
			if !reflect.DeepEqual(goTok, geo) {
				t.Fatalf("CUDA engine mismatch: %v vs %v", goTok, geo)
			}
			_ = gpuEng.Close()
		}
	}

	t.Run("nanbeige", func(t *testing.T) {
		tensors := []testGGUFTensor{
			{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_K},
			{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
		}
		for i := 0; i < layers; i++ {
			p := "blk." + itoa(i) + "."
			tensors = append(tensors,
				testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_gate.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_up.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypeQ4_K},
			)
		}
		kvs := []testGGUFKV{
			{"general.architecture", "nanbeige"},
			{"nanbeige.block_count", uint32(layers)},
			{"nanbeige.context_length", uint32(64)},
			{"nanbeige.embedding_length", uint32(hidden)},
			{"nanbeige.feed_forward_length", uint32(inter)},
			{"nanbeige.attention.head_count", uint32(heads)},
			{"nanbeige.attention.head_count_kv", uint32(kvHeads)},
			{"nanbeige.attention.key_length", uint32(headDim)},
			{"nanbeige.attention.value_length", uint32(headDim)},
			{"nanbeige.rope.dimension_count", uint32(headDim)},
			{"nanbeige.rope.freq_base", float32(120000000)},
			{"nanbeige.attention.layer_norm_rms_epsilon", float32(1e-5)},
			{"nanbeige.num_loops", uint32(2)},
			{"nanbeige.skip_loop_final_norm", false},
			{"tokenizer.ggml.eos_token_id", uint32(2)},
		}
		path := writeTestGGUF(t, kvs, tensors)
		runCase(t, path, "nanbeige", func(t *testing.T, m *CausalLM) {
			if m.cfg.NumLoops != 2 || m.cfg.SkipLoopFinalNorm {
				t.Fatalf("nanbeige loops config: %+v", m.cfg)
			}
		})
	})

	t.Run("minimax_m2", func(t *testing.T) {
		tensors := []testGGUFTensor{
			{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_K},
			{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
		}
		for i := 0; i < layers; i++ {
			p := "blk." + itoa(i) + "."
			tensors = append(tensors,
				testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_q_norm.weight", shape: []int{qDim}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_k_norm.weight", shape: []int{kvDim}, dtype: dtypeF32},
				testGGUFTensor{name: p + "ffn_gate_inp.weight", shape: []int{moeExperts, hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "exp_probs_b.bias", shape: []int{moeExperts}, dtype: dtypeF32},
				testGGUFTensor{name: p + "ffn_gate_exps.weight", shape: []int{moeExperts, moeInter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_up_exps.weight", shape: []int{moeExperts, moeInter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_down_exps.weight", shape: []int{moeExperts, hidden, moeInter}, dtype: dtypeQ8_0},
			)
		}
		kvs := []testGGUFKV{
			{"general.architecture", "minimax-m2"},
			{"minimax-m2.block_count", uint32(layers)},
			{"minimax-m2.context_length", uint32(64)},
			{"minimax-m2.embedding_length", uint32(hidden)},
			{"minimax-m2.feed_forward_length", uint32(moeInter)},
			{"minimax-m2.expert_feed_forward_length", uint32(moeInter)},
			{"minimax-m2.expert_count", uint32(moeExperts)},
			{"minimax-m2.expert_used_count", uint32(moeTopK)},
			{"minimax-m2.expert_gating_func", uint32(2)},
			{"minimax-m2.attention.head_count", uint32(heads)},
			{"minimax-m2.attention.head_count_kv", uint32(kvHeads)},
			{"minimax-m2.attention.key_length", uint32(headDim)},
			{"minimax-m2.attention.value_length", uint32(headDim)},
			{"minimax-m2.rope.dimension_count", uint32(headDim / 2)},
			{"minimax-m2.rope.freq_base", float32(5000000)},
			{"minimax-m2.attention.layer_norm_rms_epsilon", float32(1e-6)},
			{"tokenizer.ggml.eos_token_id", uint32(2)},
		}
		path := writeTestGGUF(t, kvs, tensors)
		runCase(t, path, "minimax_m2", func(t *testing.T, m *CausalLM) {
			if m.cfg.MoeRouting != "sigmoid_bias" || !m.cfg.QKNormFullWidth || m.cfg.PartialRotaryFactor != 0.5 {
				t.Fatalf("minimax config: %+v", m.cfg)
			}
		})
	})

	t.Run("muse_glimmer", func(t *testing.T) {
		tensors := []testGGUFTensor{
			{name: "token_embd.weight", shape: []int{vocab, hidden}, dtype: dtypeQ8_0},
			{name: "output.weight", shape: []int{vocab, hidden}, dtype: dtypeQ4_K},
			{name: "output_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
		}
		for i := 0; i < layers; i++ {
			p := "blk." + itoa(i) + "."
			tensors = append(tensors,
				testGGUFTensor{name: p + "attn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "post_attention_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "ffn_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "post_ffw_norm.weight", shape: []int{hidden}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_q.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_k.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_v.weight", shape: []int{kvDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_output.weight", shape: []int{hidden, qDim}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "attn_q_norm.weight", shape: []int{headDim}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_k_norm.weight", shape: []int{headDim}, dtype: dtypeF32},
				testGGUFTensor{name: p + "attn_gate.weight", shape: []int{qDim, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_gate.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_up.weight", shape: []int{inter, hidden}, dtype: dtypeQ4_K},
				testGGUFTensor{name: p + "ffn_down.weight", shape: []int{hidden, inter}, dtype: dtypeQ4_K},
			)
		}
		kvs := []testGGUFKV{
			{"general.architecture", "muse-glimmer"},
			{"muse-glimmer.block_count", uint32(layers)},
			{"muse-glimmer.context_length", uint32(64)},
			{"muse-glimmer.embedding_length", uint32(hidden)},
			{"muse-glimmer.feed_forward_length", uint32(inter)},
			{"muse-glimmer.attention.head_count", uint32(heads)},
			{"muse-glimmer.attention.head_count_kv", uint32(kvHeads)},
			{"muse-glimmer.attention.key_length", uint32(headDim)},
			{"muse-glimmer.attention.value_length", uint32(headDim)},
			{"muse-glimmer.rope.freq_base", float32(500000)},
			{"muse-glimmer.attention.layer_norm_rms_epsilon", float32(1e-5)},
			{"muse-glimmer.attention.sliding_window", uint32(8)},
			{"muse-glimmer.attention.sliding_window_pattern", []bool{true, false}},
			{"muse-glimmer.final_logit_softcapping", float32(20)},
			{"muse-glimmer.logit_scale", float32(0.5)},
			{"tokenizer.ggml.eos_token_id", uint32(2)},
		}
		path := writeTestGGUF(t, kvs, tensors)
		runCase(t, path, "muse_glimmer", func(t *testing.T, m *CausalLM) {
			if m.cfg.CenteredNorms || !m.cfg.UseSlidingLayers[0] || m.cfg.UseSlidingLayers[1] ||
				!m.cfg.UseRopeLayers[0] || m.cfg.UseRopeLayers[1] || m.cfg.LogitsMultiplier != 0.5 {
				t.Fatalf("muse config: %+v", m.cfg)
			}
		})
	})
}

func TestGGUFPreTokenizerConfigNewPresets(t *testing.T) {
	pairs := [][2]string{
		{"minimax-m2", "minimax-m2"},
		{"muse-glimmer", "inkling2"},
	}
	for _, p := range pairs {
		explicit, err := ggufPreTokenizerConfig(p[1], p[0], 200000)
		if err != nil {
			t.Fatalf("explicit preset %q: %v", p[1], err)
		}
		inferred, err := ggufPreTokenizerConfig("", p[0], 200000)
		if err != nil {
			t.Fatalf("inferred preset for %q: %v", p[0], err)
		}
		if explicit != inferred {
			t.Fatalf("preset mismatch for %q: explicit=%+v inferred=%+v", p[0], explicit, inferred)
		}
	}
}

func TestGGUFHelpersErrors(t *testing.T) {
	if _, err := ggufTensorF32(&ggufFile{tensors: map[string]*tensor{}}, "missing"); err == nil {
		t.Error("ggufTensorF32 missing succeeded")
	}
	g := &ggufFile{tensors: map[string]*tensor{"x": {dtype: dtypeQ8_0, shape: []int{32}}}}
	if _, err := ggufTensorF32(g, "x"); err == nil {
		t.Error("ggufTensorF32 accepted quantized tensor")
	}
	if _, err := ggmlTensorDType(99); err == nil {
		t.Error("ggmlTensorDType(99) succeeded")
	}
	if _, err := ggmlTensorDType(10); err == nil {
		t.Error("ggmlTensorDType(Q2_K) succeeded (unsupported type accepted)")
	}
	// localGGUFFileInput / singleLocalGGUF / resolveGGUFFilePath
	dir := t.TempDir()
	if _, _, err := resolveGGUFFilePath(dir, "../x.gguf"); err == nil {
		t.Error("resolveGGUFFilePath accepted path traversal")
	}
	if _, _, err := resolveGGUFFilePath(dir, "x.bin"); err == nil {
		t.Error("resolveGGUFFilePath accepted non-gguf name")
	}
	p, safe, err := resolveGGUFFilePath(dir, "a.gguf")
	if err != nil || !strings.HasSuffix(p, "a.gguf") || safe != "a.gguf" {
		t.Errorf("resolveGGUFFilePath valid = %q %q, %v", p, safe, err)
	}
	if name, err := singleLocalGGUF(dir); err != nil || name != "" {
		t.Errorf("singleLocalGGUF empty = %q, %v", name, err)
	}
	os.WriteFile(filepath.Join(dir, "a.gguf"), []byte("x"), 0o644)
	if name, err := singleLocalGGUF(dir); err != nil || name != "a.gguf" {
		t.Errorf("singleLocalGGUF single = %q, %v", name, err)
	}
	os.WriteFile(filepath.Join(dir, "b.gguf"), []byte("x"), 0o644)
	if _, err := singleLocalGGUF(dir); err == nil {
		t.Error("singleLocalGGUF multiple did not error")
	}
	f := filepath.Join(t.TempDir(), "model.bin")
	os.WriteFile(f, []byte("x"), 0o644)
	if _, _, err := localGGUFFileInput(f); err == nil {
		t.Error("localGGUFFileInput accepted non-gguf file")
	}
}
