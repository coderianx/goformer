package goformer

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"
)

func quantF32Bytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

// Golden blocks and values were produced from the llama.cpp ggml-quants.c
// reference dequantization formulas in float32. See quant.go for the block
// layouts.
func TestDequantizeQuantFormats(t *testing.T) {
	cases := []struct {
		dtype weightDType
		hex   string
		sha   string
		idx   []int
		want  []float32
	}{
		{
			dtype: dtypeQ4_0,
			hex:   "003803203d5a7794b1ceeb0825425f7c99b6",
			sha:   "0822e2480cad04d5a120b8a66eec591954fd5b10aa5ba5c3a5733da3818fac9b",
			idx:   []int{0, 1, 2, 14, 15, 16, 17, 30, 31},
			want:  []float32{-2.5, -4, 2.5, 0.5, -1, -4, -3, 0.5, 1.5},
		},
		{
			dtype: dtypeQ4_1,
			hex:   "003800b003203d5a7794b1ceeb0825425f7c99b6",
			sha:   "89ed03d60220fdceb69295ae7cc7bd46083d0ab5729862bbd38770b5ed089151",
			idx:   []int{0, 1, 2, 14, 15, 16, 17, 30, 31},
			want:  []float32{1.375, -0.125, 6.375, 4.375, 2.875, -0.125, 0.875, 4.375, 5.375},
		},
		{
			dtype: dtypeQ5_0,
			hex:   "00341337a55c03203d5a7794b1ceeb0825425f7c99b6",
			sha:   "bd103289edda3897300b979476b5aea33e620c46fc3b8c5d2c1b023f100b02fd",
			idx:   []int{0, 1, 2, 14, 15, 16, 17, 30, 31},
			want:  []float32{0.75, 0, -0.75, -1.75, -2.5, 0, -3.5, 2.25, -1.25},
		},
		{
			dtype: dtypeQ5_1,
			hex:   "003400381337a55c03203d5a7794b1ceeb0825425f7c99b6",
			sha:   "d65553df2fc01ef3b5d1a7a65c8345627739a3572ce8942385a3bef801f63e06",
			idx:   []int{0, 1, 2, 14, 15, 16, 17, 30, 31},
			want:  []float32{5.25, 4.5, 3.75, 2.75, 2, 4.5, 1, 6.75, 3.25},
		},
		{
			dtype: dtypeQ8_0,
			hex:   "0034052e5780a9d2fb244d769fc8f11a436c95bee71039628bb4dd062f5881aad3fc",
			sha:   "34c71c855ad8bb1b58d0d398148e3eb28839f7ab481f26f631c1056fdddbb3e4",
			idx:   []int{0, 1, 2, 14, 15, 16, 17, 30, 31},
			want:  []float32{1.25, 11.5, 21.75, 16.75, 27, -26.75, -16.5, -11.25, -1},
		},
		{
			dtype: dtypeQ4_K,
			hex: "00280024073c71a6db10457aafe4194e0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186" +
				"abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c5176" +
				"9bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c4166",
			sha:  "50335e15c46748ef3837765f1dd8b94da94603fcc4d6d837dbe4516faf2f9e76",
			idx:  []int{0, 1, 2, 31, 32, 33, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 254, 255},
			want: []float32{1.984375, -0.421875, 0.671875, 0.890625, -0.25, 5.375, 14.75, 16.765625, 9.109375, 10.96875, 1.46875, 4.25, 1.90625, 0.28125, 1.28125, 8.328125, 4.421875, 19.8125, 5.4375, 8.3125},
		},
		{
			dtype: dtypeQ5_K,
			hex: "00280024073c71a6db10457aafe4194e091a2b3c4d5e6f8091a2b3c4d5e6f708192a3b4c5d6e7f90a1b2c3d4e5f60718" +
				"0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6" +
				"fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6" +
				"eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c4166",
			sha:  "484543bfa6945c6b82e37577cb582cbfb5895ddc670e363ad6becb14ea9b5729",
			idx:  []int{0, 1, 2, 31, 32, 33, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 254, 255},
			want: []float32{5.484375, -0.421875, 4.171875, 0.890625, -0.25, 35.375, 14.75, 16.765625, 9.109375, 29.96875, 20.46875, 4.25, 9.40625, 0.28125, 1.28125, 8.328125, 4.421875, 19.8125, 5.4375, 8.3125},
		},
		{
			dtype: dtypeQ6_K,
			hex: "0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6" +
				"fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6" +
				"eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c41660d243b52698097aec5dcf30a21384f66" +
				"7d94abc2d9f0071e354c637a91a8bfd6ed041b324960778ea5bcd3ea01182f465d748ba2b9d0e7fe152c435a71889fb6" +
				"135aa1e82f76bd044b92d92067aef53c0024",
			sha:  "0b67ca7bc2c6a21261997fd966dcb007b2076dea126d0de97149a8b13382ae5d",
			idx:  []int{0, 1, 2, 31, 32, 33, 63, 64, 95, 96, 127, 128, 159, 160, 191, 192, 223, 224, 254, 255},
			want: []float32{-1.484375, -9.5, 6.234375, 8.4375, -40.078125, 23.75, 3.75, -23.5, -14.75, 23.03125, 1.125, -5.859375, -10.3125, -16.453125, -5, 6.4375, -35.875, -5.15625, 3.75, 5.625},
		},
	}
	for _, tc := range cases {
		t.Run(tc.dtype.String(), func(t *testing.T) {
			src, err := hex.DecodeString(tc.hex)
			if err != nil {
				t.Fatal(err)
			}
			if wantLen := tc.dtype.quantBlockBytes(); len(src) != wantLen {
				t.Fatalf("fixture for %s has %d bytes, want %d", tc.dtype, len(src), wantLen)
			}
			dst := make([]float32, tc.dtype.quantBlockSize())
			if err := dequantizeRow(tc.dtype, src, dst); err != nil {
				t.Fatal(err)
			}
			for i, idx := range tc.idx {
				if dst[idx] != tc.want[i] {
					t.Errorf("value[%d] = %v, want %v", idx, dst[idx], tc.want[i])
				}
			}
			sum := sha256.Sum256(quantF32Bytes(dst))
			if got := hex.EncodeToString(sum[:]); got != tc.sha {
				t.Errorf("dequantized row sha256 = %s, want %s", got, tc.sha)
			}
		})
	}
}

func TestQuantizedTensorMatvecAndSlice(t *testing.T) {
	// Two rows of Q8_0 and Q4_K quantized weights built from the golden blocks.
	src8, _ := hex.DecodeString(casesHex(t, "Q8_0"))
	srcK, _ := hex.DecodeString(casesHex(t, "Q4_K"))
	t8 := &tensor{dtype: dtypeQ8_0, shape: []int{3, 32}, raw: append(append(append([]byte{}, src8...), src8...), src8...)}
	tK := &tensor{dtype: dtypeQ4_K, shape: []int{2, 256}, raw: append(append([]byte{}, srcK...), srcK...)}

	x8 := make([]float32, 32)
	xK := make([]float32, 256)
	for i := range x8 {
		x8[i] = float32(i%7-3) * 0.25
	}
	for i := range xK {
		xK[i] = float32(i%11-5) * 0.125
	}
	d8 := make([]float32, 32)
	dK := make([]float32, 256)
	if err := dequantizeRow(dtypeQ8_0, src8, d8); err != nil {
		t.Fatal(err)
	}
	if err := dequantizeRow(dtypeQ4_K, srcK, dK); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		t   *tensor
		x   []float32
		row []float32
	}{
		{t8, x8, d8},
		{tK, xK, dK},
	} {
		y := make([]float32, tc.t.shape[0])
		tc.t.matvec(tc.x, y)
		want := dotF32(tc.row, tc.x)
		for i, v := range y {
			if v != want {
				t.Errorf("%s matvec row %d = %v, want %v", tc.t.dtype, i, v, want)
			}
		}
	}

	// Row slicing of quantized fused projection matrices stays block-aligned.
	sub := sliceTensorRows(tK, 1, 1)
	if len(sub.raw) != len(srcK) || sub.shape[0] != 1 || sub.shape[1] != 256 {
		t.Fatalf("sliceTensorRows = shape %v raw %d", sub.shape, len(sub.raw))
	}
	y := make([]float32, 1)
	sub.matvec(xK, y)
	if want := dotF32(dK, xK); y[0] != want {
		t.Errorf("sliced matvec = %v, want %v", y[0], want)
	}

	// Embedding/lm_head row copy dequantizes with scale.
	dst := make([]float32, 32)
	t8.copyRowTo(1, dst, 2)
	for i := range dst {
		if dst[i] != d8[i]*2 {
			t.Fatalf("copyRowTo[%d] = %v, want %v", i, dst[i], d8[i]*2)
		}
	}

	// Shape validation rejects matrix columns that are not block multiples and
	// quantized 1D vectors.
	bad := &tensor{dtype: dtypeQ8_0, shape: []int{2, 16}, raw: make([]byte, 36)}
	if err := checkMatrix(bad, "bad", 2, 16); err == nil {
		t.Error("checkMatrix accepted 16 columns for Q8_0")
	}
	if _, err := toFloat32Vec(&tensor{dtype: dtypeQ8_0, shape: []int{32}, raw: src8}, "vec"); err == nil {
		t.Error("toFloat32Vec accepted quantized vector")
	}
	if err := dequantizeRow(dtypeQ8_0, src8[:10], dst); err == nil {
		t.Error("dequantizeRow accepted truncated data")
	}
}

func casesHex(t *testing.T, name string) string {
	t.Helper()
	// Small lookup mirroring the fixtures above.
	switch name {
	case "Q8_0":
		return "0034293d5165798da1b5c9dde1f5091d3145596d8195a9bdd1e5f90d2135495d7185"
	case "Q4_K":
		return quantHexQ4K
	}
	t.Fatalf("unknown fixture %s", name)
	return ""
}

const quantHexQ4K = "00280024073c71a6db10457aafe4194e0b30557a9fc4e90e33587da2c7ec11365b80a5caef14395e83a8cdf2173c6186abd0f51a3f6489aed3f81d42678cb1d6fb20456a8fb4d9fe23486d92b7dc01264b7095badf04294e7398bde2072c51769bc0e50a2f54799ec3e80d32577ca1c6eb10355a7fa4c9ee13385d82a7ccf1163b6085aacff4193e6388add2f71c4166"

func TestDotQuantRowMatchesDequantize(t *testing.T) {
	dtypes := []weightDType{dtypeQ4_0, dtypeQ4_1, dtypeQ5_0, dtypeQ5_1, dtypeQ8_0, dtypeQ4_K, dtypeQ5_K, dtypeQ6_K}
	for _, dt := range dtypes {
		t.Run(dt.String(), func(t *testing.T) {
			bs := dt.quantBlockSize()
			// Use two blocks to exercise row offsets within a matrix row.
			cols := bs * 2
			raw := append(append([]byte{}, testQuantBlock(dt, 0)...), testQuantBlock(dt, 1)...)
			x := make([]float32, cols)
			for i := range x {
				x[i] = float32((i%13)-6) * 0.0625
			}
			wantRow := make([]float32, cols)
			if err := dequantizeRow(dt, raw, wantRow); err != nil {
				t.Fatal(err)
			}
			want := dotF32(wantRow, x)
			got := dotQuantRow(dt, raw, x)
			if diff := math.Abs(float64(got - want)); diff > 2e-5*(1+math.Abs(float64(want))) {
				t.Errorf("dotQuantRow = %v, dequantized dot = %v (diff %v)", got, want, diff)
			}
			// A two-row quantized tensor must match a reference matvec.
			matRaw := append(append([]byte{}, raw...), append([]byte{}, raw...)...)
			mat := &tensor{dtype: dt, shape: []int{2, cols}, raw: matRaw}
			y := make([]float32, 2)
			mat.matvec(x, y)
			if y[0] != got || y[1] != got {
				t.Errorf("matvec = %v, want [%v %v]", y, got, got)
			}
			// Prefill path (dequantize once, dot C tokens) must match direct dot.
			y2 := make([]float32, 2)
			matmulCPU(mat, x, nil, y2, 2, cols, 1)
			if math.Abs(float64(y2[0]-got)) > 1e-6*(1+math.Abs(float64(got))) {
				t.Errorf("matmulCPU C=1 = %v, want %v", y2[0], got)
			}
		})
	}
}
