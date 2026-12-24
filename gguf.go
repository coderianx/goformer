package goformer

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"unsafe"
)

// GGUF file format constants. See https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
const (
	ggufMagic = "GGUF"

	ggufTypeUint8   = 0
	ggufTypeInt8    = 1
	ggufTypeUint16  = 2
	ggufTypeInt16   = 3
	ggufTypeUint32  = 4
	ggufTypeInt32   = 5
	ggufTypeFloat32 = 6
	ggufTypeBool    = 7
	ggufTypeString  = 8
	ggufTypeArray   = 9
	ggufTypeUint64  = 10
	ggufTypeInt64   = 11
	ggufTypeFloat64 = 12
)

// GGML tensor type identifiers used in GGUF tensor infos.
const (
	ggmlTypeF32  = 0
	ggmlTypeF16  = 1
	ggmlTypeQ4_0 = 2
	ggmlTypeQ4_1 = 3
	ggmlTypeQ5_0 = 6
	ggmlTypeQ5_1 = 7
	ggmlTypeQ8_0 = 8
	ggmlTypeQ4_K = 12
	ggmlTypeQ5_K = 13
	ggmlTypeQ6_K = 14
	ggmlTypeBF16 = 30
)

func ggmlTensorDType(typ uint32) (weightDType, error) {
	switch typ {
	case ggmlTypeF32:
		return dtypeF32, nil
	case ggmlTypeF16:
		return dtypeF16, nil
	case ggmlTypeBF16:
		return dtypeBF16, nil
	case ggmlTypeQ4_0:
		return dtypeQ4_0, nil
	case ggmlTypeQ4_1:
		return dtypeQ4_1, nil
	case ggmlTypeQ5_0:
		return dtypeQ5_0, nil
	case ggmlTypeQ5_1:
		return dtypeQ5_1, nil
	case ggmlTypeQ8_0:
		return dtypeQ8_0, nil
	case ggmlTypeQ4_K:
		return dtypeQ4_K, nil
	case ggmlTypeQ5_K:
		return dtypeQ5_K, nil
	case ggmlTypeQ6_K:
		return dtypeQ6_K, nil
	default:
		return dtypeUnknown, fmt.Errorf("unsupported GGUF tensor type %d (supported: %s)", typ, supportedQuantDtypesDescription)
	}
}

type ggufValue struct {
	typ uint32
	v   any // string, uint64, int64, float64, bool, or typed slices
}

type ggufTensorInfo struct {
	name   string
	dims   []uint64 // GGUF order: ne0, ne1, ...
	typ    uint32
	offset uint64
}

// ggufFile is a parsed GGUF file with tensor data mapped into memory.
type ggufFile struct {
	path        string
	data        []byte
	unmap       func() error
	version     uint32
	meta        map[string]ggufValue
	tensorInfos []ggufTensorInfo
	tensors     map[string]*tensor
}

type ggufReader struct {
	data []byte
	off  int
}

func (r *ggufReader) remaining() int { return len(r.data) - r.off }

func (r *ggufReader) need(n int) error {
	if n < 0 || n > r.remaining() {
		return fmt.Errorf("unexpected end of GGUF data at byte %d (need %d, have %d)", r.off, n, r.remaining())
	}
	return nil
}

func (r *ggufReader) bytes(n int) ([]byte, error) {
	if err := r.need(n); err != nil {
		return nil, err
	}
	b := r.data[r.off : r.off+n]
	r.off += n
	return b, nil
}

func (r *ggufReader) string() (string, error) {
	b, err := r.bytes(8)
	if err != nil {
		return "", err
	}
	n := binary.LittleEndian.Uint64(b)
	if n > uint64(r.remaining()) || n > 1<<30 {
		return "", fmt.Errorf("invalid GGUF string length %d at byte %d", n, r.off)
	}
	sb, err := r.bytes(int(n))
	if err != nil {
		return "", err
	}
	return string(sb), nil
}

func (r *ggufReader) u32() (uint32, error) {
	b, err := r.bytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (r *ggufReader) u64() (uint64, error) {
	b, err := r.bytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (r *ggufReader) scalar(typ uint32) (any, error) {
	switch typ {
	case ggufTypeUint8:
		b, err := r.bytes(1)
		if err != nil {
			return nil, err
		}
		return uint64(b[0]), nil
	case ggufTypeInt8:
		b, err := r.bytes(1)
		if err != nil {
			return nil, err
		}
		return int64(int8(b[0])), nil
	case ggufTypeUint16:
		b, err := r.bytes(2)
		if err != nil {
			return nil, err
		}
		return uint64(binary.LittleEndian.Uint16(b)), nil
	case ggufTypeInt16:
		b, err := r.bytes(2)
		if err != nil {
			return nil, err
		}
		return int64(int16(binary.LittleEndian.Uint16(b))), nil
	case ggufTypeUint32:
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		return uint64(v), nil
	case ggufTypeInt32:
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		return int64(int32(v)), nil
	case ggufTypeFloat32:
		v, err := r.u32()
		if err != nil {
			return nil, err
		}
		return float64(math.Float32frombits(v)), nil
	case ggufTypeBool:
		b, err := r.bytes(1)
		if err != nil {
			return nil, err
		}
		return b[0] != 0, nil
	case ggufTypeString:
		return r.string()
	case ggufTypeUint64:
		v, err := r.u64()
		if err != nil {
			return nil, err
		}
		return v, nil
	case ggufTypeInt64:
		v, err := r.u64()
		if err != nil {
			return nil, err
		}
		return int64(v), nil
	case ggufTypeFloat64:
		v, err := r.u64()
		if err != nil {
			return nil, err
		}
		return math.Float64frombits(v), nil
	default:
		return nil, fmt.Errorf("unsupported GGUF metadata value type %d", typ)
	}
}

func (r *ggufReader) value() (ggufValue, error) {
	tb, err := r.bytes(4)
	if err != nil {
		return ggufValue{}, err
	}
	typ := binary.LittleEndian.Uint32(tb)
	if typ != ggufTypeArray {
		v, err := r.scalar(typ)
		if err != nil {
			return ggufValue{}, err
		}
		return ggufValue{typ: typ, v: v}, nil
	}
	etB, err := r.bytes(4)
	if err != nil {
		return ggufValue{}, err
	}
	et := binary.LittleEndian.Uint32(etB)
	nB, err := r.bytes(8)
	if err != nil {
		return ggufValue{}, err
	}
	n64 := binary.LittleEndian.Uint64(nB)
	// Every element occupies at least one byte in the file; reject lengths
	// that cannot fit in the remaining data.
	if n64 > uint64(r.remaining()) || n64 > 1<<28 {
		return ggufValue{}, fmt.Errorf("invalid GGUF array length %d at byte %d", n64, r.off)
	}
	n := int(n64)
	if et == ggufTypeArray {
		return ggufValue{}, fmt.Errorf("nested GGUF arrays are not supported")
	}
	switch et {
	case ggufTypeString:
		out := make([]string, n)
		for i := 0; i < n; i++ {
			s, err := r.string()
			if err != nil {
				return ggufValue{}, err
			}
			out[i] = s
		}
		return ggufValue{typ: typ, v: out}, nil
	case ggufTypeUint8, ggufTypeUint16, ggufTypeUint32, ggufTypeUint64:
		out := make([]uint64, n)
		for i := 0; i < n; i++ {
			v, err := r.scalar(et)
			if err != nil {
				return ggufValue{}, err
			}
			out[i] = v.(uint64)
		}
		return ggufValue{typ: typ, v: out}, nil
	case ggufTypeInt8, ggufTypeInt16, ggufTypeInt32, ggufTypeInt64:
		out := make([]int64, n)
		for i := 0; i < n; i++ {
			v, err := r.scalar(et)
			if err != nil {
				return ggufValue{}, err
			}
			out[i] = v.(int64)
		}
		return ggufValue{typ: typ, v: out}, nil
	case ggufTypeFloat32, ggufTypeFloat64:
		out := make([]float64, n)
		for i := 0; i < n; i++ {
			v, err := r.scalar(et)
			if err != nil {
				return ggufValue{}, err
			}
			out[i] = v.(float64)
		}
		return ggufValue{typ: typ, v: out}, nil
	case ggufTypeBool:
		out := make([]bool, n)
		for i := 0; i < n; i++ {
			v, err := r.scalar(et)
			if err != nil {
				return ggufValue{}, err
			}
			out[i] = v.(bool)
		}
		return ggufValue{typ: typ, v: out}, nil
	default:
		return ggufValue{}, fmt.Errorf("unsupported GGUF array element type %d", et)
	}
}

func ggufNumber(v ggufValue) (float64, bool) {
	switch x := v.v.(type) {
	case uint64:
		return float64(x), true
	case int64:
		return float64(x), true
	case float64:
		return x, true
	}
	return 0, false
}

func ggufInteger(v ggufValue) (int64, bool) {
	switch x := v.v.(type) {
	case uint64:
		if x > math.MaxInt64 {
			return 0, false
		}
		return int64(x), true
	case int64:
		return x, true
	}
	return 0, false
}

func ggufBoolValue(v ggufValue) (bool, bool) {
	switch x := v.v.(type) {
	case bool:
		return x, true
	case uint64:
		return x != 0, true
	case int64:
		return x != 0, true
	}
	return false, false
}

func (g *ggufFile) getString(key string) (string, bool) {
	v, ok := g.meta[key]
	if !ok {
		return "", false
	}
	s, ok := v.v.(string)
	return s, ok
}

func (g *ggufFile) getUint(key string) (uint64, bool) {
	v, ok := g.meta[key]
	if !ok {
		return 0, false
	}
	i, ok := ggufInteger(v)
	if !ok || i < 0 {
		return 0, false
	}
	return uint64(i), true
}

func (g *ggufFile) getInt(key string) (int, bool) {
	v, ok := ggufInteger(g.meta[key])
	if !ok {
		return 0, false
	}
	return int(v), true
}

func (g *ggufFile) getFloat(key string) (float64, bool) {
	v, ok := g.meta[key]
	if !ok {
		return 0, false
	}
	f, ok := ggufNumber(v)
	return f, ok
}

func (g *ggufFile) getBool(key string) (bool, bool) {
	v, ok := g.meta[key]
	if !ok {
		return false, false
	}
	return ggufBoolValue(v)
}

func (g *ggufFile) getStrings(key string) ([]string, bool) {
	v, ok := g.meta[key]
	if !ok {
		return nil, false
	}
	s, ok := v.v.([]string)
	return s, ok
}

func (g *ggufFile) getBools(key string) ([]bool, bool) {
	v, ok := g.meta[key]
	if !ok {
		return nil, false
	}
	b, ok := v.v.([]bool)
	return b, ok
}

func ggufTensorByteSize(dtype weightDType, numel uint64) (uint64, error) {
	if dtype.quantized() {
		bs := uint64(dtype.quantBlockSize())
		if numel%bs != 0 {
			return 0, fmt.Errorf("quantized tensor has %d elements, not a multiple of block size %d (%s)", numel, bs, dtype)
		}
		return (numel / bs) * uint64(dtype.quantBlockBytes()), nil
	}
	sz := uint64(dtype.size())
	if numel > math.MaxUint64/sz {
		return 0, fmt.Errorf("tensor byte size overflows")
	}
	return numel * sz, nil
}

func alignUp(off, align int) (int, error) {
	if align <= 0 || align&(align-1) != 0 || align > 1<<20 {
		return 0, fmt.Errorf("invalid alignment %d", align)
	}
	if off > math.MaxInt-align {
		return 0, fmt.Errorf("alignment overflow")
	}
	return (off + align - 1) &^ (align - 1), nil
}

// openGGUF maps and parses a GGUF file. Tensor data stays memory-mapped;
// call close when done.
func openGGUF(path string) (*ggufFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if !st.Mode().IsRegular() || st.Size() < 24 {
		return nil, fmt.Errorf("%s: not a valid GGUF file (too small)", path)
	}
	data, unmap, err := mmapFile(f, st.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: map file: %w", path, err)
	}
	g := &ggufFile{path: path, data: data, unmap: unmap, meta: make(map[string]ggufValue), tensors: make(map[string]*tensor)}
	fail := func(err error) (*ggufFile, error) {
		_ = g.close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	r := &ggufReader{data: data}
	magic, err := r.bytes(4)
	if err != nil {
		return fail(err)
	}
	if string(magic) != ggufMagic {
		return fail(fmt.Errorf("not a GGUF file (bad magic %q)", string(magic)))
	}
	if g.version, err = r.u32(); err != nil {
		return fail(err)
	}
	if g.version < 2 || g.version > 3 {
		return fail(fmt.Errorf("unsupported GGUF version %d (supported: 2, 3)", g.version))
	}
	tensorCount, err := r.u64()
	if err != nil {
		return fail(err)
	}
	kvCount, err := r.u64()
	if err != nil {
		return fail(err)
	}
	if tensorCount > 1<<22 || kvCount > 1<<22 {
		return fail(fmt.Errorf("unreasonable GGUF counts (tensors=%d, metadata=%d)", tensorCount, kvCount))
	}
	for i := uint64(0); i < kvCount; i++ {
		key, err := r.string()
		if err != nil {
			return fail(fmt.Errorf("metadata key %d: %w", i, err))
		}
		val, err := r.value()
		if err != nil {
			return fail(fmt.Errorf("metadata %q: %w", key, err))
		}
		g.meta[key] = val
	}
	g.tensorInfos = make([]ggufTensorInfo, 0, int(tensorCount))
	for i := uint64(0); i < tensorCount; i++ {
		name, err := r.string()
		if err != nil {
			return fail(fmt.Errorf("tensor %d name: %w", i, err))
		}
		nd, err := r.u32()
		if err != nil {
			return fail(err)
		}
		if nd == 0 || nd > 4 {
			return fail(fmt.Errorf("tensor %q: unsupported dimension count %d", name, nd))
		}
		dims := make([]uint64, nd)
		for j := range dims {
			if dims[j], err = r.u64(); err != nil {
				return fail(err)
			}
			if dims[j] == 0 {
				return fail(fmt.Errorf("tensor %q: zero dimension", name))
			}
		}
		typ, err := r.u32()
		if err != nil {
			return fail(err)
		}
		off, err := r.u64()
		if err != nil {
			return fail(err)
		}
		g.tensorInfos = append(g.tensorInfos, ggufTensorInfo{name: name, dims: dims, typ: typ, offset: off})
	}

	alignment := 32
	if align, ok := g.getUint("general.alignment"); ok {
		if align == 0 || align > 1<<20 || align&(align-1) != 0 {
			return fail(fmt.Errorf("invalid general.alignment %d", align))
		}
		alignment = int(align)
	}
	dataStart, err := alignUp(r.off, alignment)
	if err != nil {
		return fail(err)
	}
	if dataStart > len(data) {
		return fail(fmt.Errorf("GGUF tensor data offset %d exceeds file size %d", dataStart, len(data)))
	}
	dataLen := uint64(len(data) - dataStart)
	for _, ti := range g.tensorInfos {
		dtype, err := ggmlTensorDType(ti.typ)
		if err != nil {
			return fail(fmt.Errorf("tensor %q: %w", ti.name, err))
		}
		numel := uint64(1)
		for _, d := range ti.dims {
			if numel > math.MaxUint64/d {
				return fail(fmt.Errorf("tensor %q: element count overflows", ti.name))
			}
			numel *= d
		}
		byteLen, err := ggufTensorByteSize(dtype, numel)
		if err != nil {
			return fail(fmt.Errorf("tensor %q: %w", ti.name, err))
		}
		if ti.offset > dataLen || byteLen > dataLen-ti.offset {
			return fail(fmt.Errorf("tensor %q: data range [%d,%d) out of bounds (data section %d bytes)", ti.name, ti.offset, ti.offset+byteLen, dataLen))
		}
		if ti.offset > uint64(math.MaxInt) || byteLen > uint64(math.MaxInt) {
			return fail(fmt.Errorf("tensor %q: data range is too large for this platform", ti.name))
		}
		// GGUF stores dimensions fastest-varying first (ne0 is the row
		// length). Our tensors use the usual row-major shape order.
		shape := make([]int, len(ti.dims))
		for j := range ti.dims {
			if ti.dims[j] > uint64(math.MaxInt) {
				return fail(fmt.Errorf("tensor %q: dimension too large", ti.name))
			}
			shape[len(ti.dims)-1-j] = int(ti.dims[j])
		}
		raw := data[dataStart+int(ti.offset) : dataStart+int(ti.offset)+int(byteLen)]
		t := &tensor{dtype: dtype, shape: shape, raw: raw}
		if len(raw) > 0 {
			align := uintptr(dtype.size())
			ptr := uintptr(unsafe.Pointer(&raw[0]))
			if align > 1 && ptr%align != 0 {
				cp := make([]byte, len(raw))
				copy(cp, raw)
				t.raw = cp
				raw = cp
				ptr = uintptr(unsafe.Pointer(&raw[0]))
			}
			switch dtype {
			case dtypeF32:
				t.f32 = unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), numel)
			case dtypeF16, dtypeBF16:
				t.u16 = unsafe.Slice((*uint16)(unsafe.Pointer(&raw[0])), numel)
			}
		}
		if _, dup := g.tensors[ti.name]; dup {
			return fail(fmt.Errorf("duplicate tensor %q", ti.name))
		}
		g.tensors[ti.name] = t
	}
	return g, nil
}

func (g *ggufFile) close() error {
	if g == nil {
		return nil
	}
	var err error
	if g.unmap != nil {
		err = g.unmap()
		g.unmap = nil
	}
	g.data = nil
	g.tensors = nil
	return err
}
