package goformer

import (
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestSafetensorsRead(t *testing.T) {
	dir := t.TempDir()
	f32Path := filepath.Join(dir, "f32.safetensors")
	writeSafetensors(t, f32Path, []stEntry{
		{name: "vec", shape: []int{3}, vals: []float32{1, -2, 3.5}},
		{name: "mat", shape: []int{2, 2}, vals: []float32{1, 2, 3, 4}},
	}, "F32")
	sf, err := openSafetensors(f32Path)
	if err != nil {
		t.Fatal(err)
	}
	defer sf.close()
	if len(sf.tensors) != 2 {
		t.Fatalf("got %d tensors, want 2", len(sf.tensors))
	}
	mat := sf.tensors["mat"]
	if mat.dtype != dtypeF32 || !reflect.DeepEqual(mat.shape, []int{2, 2}) || mat.numel() != 4 {
		t.Fatalf("unexpected mat metadata: dtype=%v shape=%v", mat.dtype, mat.shape)
	}
	if !reflect.DeepEqual(mat.f32, []float32{1, 2, 3, 4}) {
		t.Fatalf("mat values = %v", mat.f32)
	}
	vec, err := toFloat32Vec(sf.tensors["vec"], "vec")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vec, []float32{1, -2, 3.5}) {
		t.Fatalf("vec = %v", vec)
	}

	// BF16 storage and conversion.
	bfPath := filepath.Join(dir, "bf16.safetensors")
	writeSafetensors(t, bfPath, []stEntry{{name: "w", shape: []int{4}, vals: []float32{1, -2, 0, 0.5}}}, "BF16")
	bf, err := openSafetensors(bfPath)
	if err != nil {
		t.Fatal(err)
	}
	defer bf.close()
	w := bf.tensors["w"]
	if w.dtype != dtypeBF16 || len(w.u16) != 4 || len(w.f32) != 0 {
		t.Fatalf("unexpected BF16 tensor fields: dtype=%v u16=%d f32=%d", w.dtype, len(w.u16), len(w.f32))
	}
	if !reflect.DeepEqual(w.u16, []uint16{0x3F80, 0xC000, 0x0000, 0x3F00}) {
		t.Fatalf("bf16 bits = %#x", w.u16)
	}
	vec, err = toFloat32Vec(w, "w")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(vec, []float32{1, -2, 0, 0.5}) {
		t.Fatalf("bf16 decoded = %v", vec)
	}
	if err := sf.close(); err != nil {
		t.Fatalf("second close: %v", err)
	}
}

func TestSafetensorsErrors(t *testing.T) {
	dir := t.TempDir()
	writeRaw := func(name string, data []byte) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	if _, err := openSafetensors(filepath.Join(dir, "missing.safetensors")); err == nil {
		t.Error("missing file opened without error")
	}
	if _, err := openSafetensors(writeRaw("small.safetensors", []byte{1, 2, 3})); err == nil {
		t.Error("too-small file opened without error")
	}
	// Header length larger than the file.
	if _, err := openSafetensors(writeRaw("badlen.safetensors", []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff})); err == nil {
		t.Error("bad header length accepted")
	}
	// Invalid JSON header: header len 2, header "{}"? valid empty header actually; use "xx".
	bad := append([]byte{2, 0, 0, 0, 0, 0, 0, 0}, []byte("xx")...)
	if _, err := openSafetensors(writeRaw("badjson.safetensors", bad)); err == nil {
		t.Error("invalid JSON header accepted")
	}
	// Unsupported dtype.
	hdr := `{"t":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}`
	unsupported := append([]byte{byte(len(hdr)), 0, 0, 0, 0, 0, 0, 0}, []byte(hdr)...)
	unsupported = append(unsupported, 0)
	if _, err := openSafetensors(writeRaw("i8.safetensors", unsupported)); err == nil {
		t.Error("unsupported dtype accepted")
	}
	// Offsets out of range.
	hdr = `{"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`
	badOff := append([]byte{byte(len(hdr)), 0, 0, 0, 0, 0, 0, 0}, []byte(hdr)...)
	badOff = append(badOff, 0, 0, 0, 0)
	if _, err := openSafetensors(writeRaw("offsets.safetensors", badOff)); err == nil {
		t.Error("out-of-range offsets accepted")
	}
}

func TestFloatConversions(t *testing.T) {
	if got := float16ToFloat32(0x3C00); got != 1 {
		t.Errorf("f16 1.0 = %v", got)
	}
	if got := float16ToFloat32(0xC000); got != -2 {
		t.Errorf("f16 -2.0 = %v", got)
	}
	if got := float16ToFloat32(0x4200); got != 3 {
		t.Errorf("f16 3.0 = %v", got)
	}
	if got := float16ToFloat32(0x0001); math.Abs(float64(got)-math.Ldexp(1, -24)) > 1e-15 {
		t.Errorf("f16 smallest subnormal = %v", got)
	}
	if got := float16ToFloat32(0x7C00); !math.IsInf(float64(got), 1) {
		t.Errorf("f16 +inf = %v", got)
	}
	if got := float16ToFloat32(0xFC00); !math.IsInf(float64(got), -1) {
		t.Errorf("f16 -inf = %v", got)
	}
	if got := float16ToFloat32(0x7E00); !math.IsNaN(float64(got)) {
		t.Errorf("f16 NaN = %v", got)
	}
	if got := float16ToFloat32(0x8000); got != 0 || math.Signbit(float64(got)) == false {
		t.Errorf("f16 -0 = %v (signbit should be set)", got)
	}
	// Table must match the conversion function.
	for _, h := range []uint16{0, 1, 0x3C00, 0x8000, 0x7BFF, 0x7C00, 0x7E00, 0xFFFF} {
		got := float16Table[h]
		want := float16ToFloat32(h)
		if math.Float32bits(got) != math.Float32bits(want) && !(math.IsNaN(float64(got)) && math.IsNaN(float64(want))) {
			t.Errorf("table[%#x]=%v, func=%v", h, got, want)
		}
	}
	if got := bf16ToFloat32(0x3F80); got != 1 {
		t.Errorf("bf16 1.0 = %v", got)
	}
	if got := bf16ToFloat32(0xC020); got != -2.5 {
		t.Errorf("bf16 -2.5 = %v", got)
	}
}
