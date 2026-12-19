package goformer

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"unsafe"
)

// weightDType is the storage type of a tensor in a safetensors file.
type weightDType uint8

const (
	dtypeUnknown weightDType = iota
	dtypeF32
	dtypeF16
	dtypeBF16
	dtypeQ4_0
	dtypeQ4_1
	dtypeQ5_0
	dtypeQ5_1
	dtypeQ8_0
	dtypeQ4_K
	dtypeQ5_K
	dtypeQ6_K
)

func (d weightDType) size() int {
	switch d {
	case dtypeF32:
		return 4
	case dtypeF16, dtypeBF16:
		return 2
	}
	return 0
}

func (d weightDType) String() string {
	switch d {
	case dtypeF32:
		return "F32"
	case dtypeF16:
		return "F16"
	case dtypeBF16:
		return "BF16"
	case dtypeQ4_0:
		return "Q4_0"
	case dtypeQ4_1:
		return "Q4_1"
	case dtypeQ5_0:
		return "Q5_0"
	case dtypeQ5_1:
		return "Q5_1"
	case dtypeQ8_0:
		return "Q8_0"
	case dtypeQ4_K:
		return "Q4_K"
	case dtypeQ5_K:
		return "Q5_K"
	case dtypeQ6_K:
		return "Q6_K"
	}
	return "UNKNOWN"
}

func parseWeightDType(s string) (weightDType, error) {
	switch s {
	case "F32":
		return dtypeF32, nil
	case "F16":
		return dtypeF16, nil
	case "BF16":
		return dtypeBF16, nil
	default:
		return dtypeUnknown, fmt.Errorf("unsupported tensor dtype %q (supported: F32, F16, BF16)", s)
	}
}

// tensor is a typed view over weight data. Depending on the dtype it is backed
// either by f32 or u16 (raw f16/bf16 bits). The backing memory is either the
// memory-mapped model file or a small aligned copy for unaligned tensors.
type tensor struct {
	dtype weightDType
	shape []int
	raw   []byte

	f32 []float32 // set for dtypeF32
	u16 []uint16  // set for dtypeF16 and dtypeBF16

	// rowOrder optionally maps each logical row to a source row in raw/f32/u16.
	// It is used for GGUF Llama checkpoints whose Q/K projection rows are
	// stored in llama.cpp's permuted RoPE layout. nil means identity.
	rowOrder []int32
}

func (t *tensor) rowIndex(r int) int {
	if t.rowOrder == nil {
		return r
	}
	return int(t.rowOrder[r])
}

func (t *tensor) numel() int {
	n := 1
	for _, d := range t.shape {
		n *= d
	}
	return n
}

// mat2D returns rows and cols for a 2D tensor.
func (t *tensor) mat2D(name string) (rows, cols int, err error) {
	if len(t.shape) != 2 {
		return 0, 0, fmt.Errorf("tensor %s: expected 2D shape, got %v", name, t.shape)
	}
	return t.shape[0], t.shape[1], nil
}

// vec1D returns n for a 1D tensor.
func (t *tensor) vec1D(name string) (int, error) {
	if len(t.shape) != 1 {
		return 0, fmt.Errorf("tensor %s: expected 1D shape, got %v", name, t.shape)
	}
	return t.shape[0], nil
}

// safetensorsFile is a parsed safetensors file with its weights mapped into memory.
type safetensorsFile struct {
	path    string
	data    []byte
	unmap   func() error
	tensors map[string]*tensor
}

type safetensorsHeaderEntry struct {
	DType       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"`
}

func openSafetensors(path string) (*safetensorsFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	size := st.Size()
	if size < 8 {
		return nil, fmt.Errorf("%s: not a valid safetensors file (too small)", path)
	}
	data, unmap, err := mmapFile(f, size)
	if err != nil {
		return nil, fmt.Errorf("%s: map file: %w", path, err)
	}
	sf := &safetensorsFile{path: path, data: data, unmap: unmap}

	headerLen := binary.LittleEndian.Uint64(data[:8])
	if headerLen == 0 || headerLen > uint64(size-8) || headerLen > 256<<20 {
		sf.close()
		return nil, fmt.Errorf("%s: invalid safetensors header length %d", path, headerLen)
	}
	headerBytes := data[8 : 8+headerLen]
	payloadBase := uintptr(unsafe.Pointer(&data[0])) + uintptr(8+headerLen)

	var header map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &header); err != nil {
		sf.close()
		return nil, fmt.Errorf("%s: parse safetensors header: %w", path, err)
	}

	payloadSize := size - 8 - int64(headerLen)
	sf.tensors = make(map[string]*tensor, len(header))
	for name, rawEntry := range header {
		if name == "__metadata__" {
			continue
		}
		var entry safetensorsHeaderEntry
		if err := json.Unmarshal(rawEntry, &entry); err != nil {
			sf.close()
			return nil, fmt.Errorf("%s: tensor %s: invalid header entry: %w", path, name, err)
		}
		dtype, err := parseWeightDType(entry.DType)
		if err != nil {
			sf.close()
			return nil, fmt.Errorf("%s: tensor %s: %w", path, name, err)
		}
		start, end := int64(entry.DataOffsets[0]), int64(entry.DataOffsets[1])
		if start < 0 || end < start || end > payloadSize {
			sf.close()
			return nil, fmt.Errorf("%s: tensor %s: data offsets [%d,%d] out of range (payload %d)", path, name, start, end, payloadSize)
		}
		numel := 1
		for _, d := range entry.Shape {
			if d < 0 {
				sf.close()
				return nil, fmt.Errorf("%s: tensor %s: negative dimension in shape %v", path, name, entry.Shape)
			}
			numel *= d
		}
		byteLen := int64(numel) * int64(dtype.size())
		if byteLen != end-start {
			sf.close()
			return nil, fmt.Errorf("%s: tensor %s: shape %v dtype %s needs %d bytes, header has %d", path, name, entry.Shape, entry.DType, byteLen, end-start)
		}

		absPtr := payloadBase + uintptr(start)
		alignment := uintptr(dtype.size())
		rawTensor := data[8+int64(headerLen)+start : 8+int64(headerLen)+end]

		// Tensors must be correctly aligned before we can reinterpret their
		// bytes as float32/uint16 slices. Well-formed safetensors files are
		// aligned already; unaligned tensors get a small aligned copy.
		if absPtr%alignment != 0 {
			aligned := make([]byte, len(rawTensor))
			copy(aligned, rawTensor)
			rawTensor = aligned
		}

		t := &tensor{dtype: dtype, shape: entry.Shape, raw: rawTensor}
		switch dtype {
		case dtypeF32:
			if len(rawTensor) > 0 {
				t.f32 = unsafe.Slice((*float32)(unsafe.Pointer(&rawTensor[0])), numel)
			}
		case dtypeF16, dtypeBF16:
			if len(rawTensor) > 0 {
				t.u16 = unsafe.Slice((*uint16)(unsafe.Pointer(&rawTensor[0])), numel)
			}
		}
		sf.tensors[name] = t
	}
	return sf, nil
}

func (f *safetensorsFile) close() error {
	if f == nil {
		return nil
	}
	var err error
	if f.unmap != nil {
		err = f.unmap()
		f.unmap = nil
	}
	f.data = nil
	f.tensors = nil
	return err
}

// float16Table maps every f16 bit pattern to its float32 value.
var float16Table [65536]float32

func init() {
	for i := 0; i < 65536; i++ {
		float16Table[i] = float16ToFloat32(uint16(i))
	}
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal
		f := float32(mant) / float32(1<<10)
		f *= float32(math.Ldexp(1, -14))
		if sign != 0 {
			f = -f
		}
		return f
	case 0x1f:
		if mant == 0 {
			return math.Float32frombits(sign | 0x7f800000)
		}
		return math.Float32frombits(sign | 0x7fc00000)
	default:
		return math.Float32frombits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
	}
}

func bf16ToFloat32(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}
