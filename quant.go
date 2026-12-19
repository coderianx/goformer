package goformer

import (
	"encoding/binary"
	"fmt"
	"sync"
)

// Quantized GGML block formats supported for weights loaded from GGUF files:
//
//	Q4_0, Q4_1, Q5_0, Q5_1, Q8_0  - legacy 32-element blocks
//	Q4_K, Q5_K, Q6_K              - 256-element super-blocks (K-quants)
//
// Dequantization follows llama.cpp's ggml-quants reference formulas. Weights
// are stored row-major in blocks of `blockSize` elements, so every quantized
// matrix row must have a number of columns divisible by the block size.

func (d weightDType) quantized() bool {
	switch d {
	case dtypeQ4_0, dtypeQ4_1, dtypeQ5_0, dtypeQ5_1, dtypeQ8_0, dtypeQ4_K, dtypeQ5_K, dtypeQ6_K:
		return true
	}
	return false
}

// quantBlockSize returns the number of weights in one quantization block, or 0
// for non-quantized dtypes.
func (d weightDType) quantBlockSize() int {
	switch d {
	case dtypeQ4_0, dtypeQ4_1, dtypeQ5_0, dtypeQ5_1, dtypeQ8_0:
		return 32
	case dtypeQ4_K, dtypeQ5_K, dtypeQ6_K:
		return 256
	}
	return 0
}

// quantBlockBytes returns the encoded size of one quantization block.
func (d weightDType) quantBlockBytes() int {
	switch d {
	case dtypeQ4_0:
		return 18 // f16 d + 16 bytes nibbles
	case dtypeQ4_1:
		return 20 // f16 d, f16 m + 16 bytes nibbles
	case dtypeQ5_0:
		return 22 // f16 d + u32 qh + 16 bytes nibbles
	case dtypeQ5_1:
		return 24 // f16 d, f16 m + u32 qh + 16 bytes nibbles
	case dtypeQ8_0:
		return 34 // f16 d + 32 int8
	case dtypeQ4_K:
		return 144 // d, dmin, 12 scale bytes, 128 nibble bytes
	case dtypeQ5_K:
		return 176 // d, dmin, 12 scale bytes, 32 qh bytes, 128 nibble bytes
	case dtypeQ6_K:
		return 210 // 128 ql bytes, 64 qh bytes, 16 int8 scales, f16 d
	}
	return 0
}

// rowBytes returns the encoded byte size of one row of the given dtype.
// Non-quantized rows use the per-element storage size.
func (d weightDType) rowBytes(cols int) int {
	if d.quantized() {
		bs := d.quantBlockSize()
		return (cols / bs) * d.quantBlockBytes()
	}
	return cols * d.size()
}

func dequantF16(b []byte) float32 {
	return float16Table[binary.LittleEndian.Uint16(b)]
}

// Dequantizer functions operate on a single row and write exactly len(dst)
// float32 values. src must hold rowBytes(len(dst)) bytes.

func dequantRowQ4_0(src []byte, dst []float32) {
	const bs = 32
	for off, o := 0, 0; o < len(dst); off, o = off+18, o+bs {
		d := dequantF16(src[off:])
		qs := src[off+2 : off+18]
		for j := 0; j < 16; j++ {
			b := qs[j]
			dst[o+j] = float32(int(b&0x0F)-8) * d
			dst[o+j+16] = float32(int(b>>4)-8) * d
		}
	}
}

func dequantRowQ4_1(src []byte, dst []float32) {
	const bs = 32
	for off, o := 0, 0; o < len(dst); off, o = off+20, o+bs {
		d := dequantF16(src[off:])
		m := dequantF16(src[off+2:])
		qs := src[off+4 : off+20]
		for j := 0; j < 16; j++ {
			b := qs[j]
			dst[o+j] = float32(b&0x0F)*d + m
			dst[o+j+16] = float32(b>>4)*d + m
		}
	}
}

func dequantRowQ5_0(src []byte, dst []float32) {
	const bs = 32
	for off, o := 0, 0; o < len(dst); off, o = off+22, o+bs {
		d := dequantF16(src[off:])
		qh := binary.LittleEndian.Uint32(src[off+2:])
		qs := src[off+6 : off+22]
		for j := 0; j < 16; j++ {
			xh0 := uint32(((qh >> uint(j)) << 4) & 0x10)
			xh1 := uint32((qh >> uint(j+12)) & 0x10)
			q0 := int((uint32(qs[j]&0x0F) | xh0)) - 16
			q1 := int((uint32(qs[j]>>4) | xh1)) - 16
			dst[o+j] = float32(q0) * d
			dst[o+j+16] = float32(q1) * d
		}
	}
}

func dequantRowQ5_1(src []byte, dst []float32) {
	const bs = 32
	for off, o := 0, 0; o < len(dst); off, o = off+24, o+bs {
		d := dequantF16(src[off:])
		m := dequantF16(src[off+2:])
		qh := binary.LittleEndian.Uint32(src[off+4:])
		qs := src[off+8 : off+24]
		for j := 0; j < 16; j++ {
			xh0 := uint32(((qh >> uint(j)) << 4) & 0x10)
			xh1 := uint32((qh >> uint(j+12)) & 0x10)
			q0 := int(uint32(qs[j]&0x0F) | xh0)
			q1 := int(uint32(qs[j]>>4) | xh1)
			dst[o+j] = float32(q0)*d + m
			dst[o+j+16] = float32(q1)*d + m
		}
	}
}

func dequantRowQ8_0(src []byte, dst []float32) {
	const bs = 32
	for off, o := 0, 0; o < len(dst); off, o = off+34, o+bs {
		d := dequantF16(src[off:])
		qs := src[off+2 : off+34]
		for j := 0; j < 32; j++ {
			dst[o+j] = float32(int8(qs[j])) * d
		}
	}
}

// getScaleMinK4 decodes the 6-bit scale and min for sub-block j (0..7) from
// the 12 packed bytes of Q4_K/Q5_K blocks.
func getScaleMinK4(j int, q []byte) (sc, m uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4),
		(q[j+4] >> 4) | ((q[j] >> 6) << 4)
}

func dequantRowQ4_K(src []byte, dst []float32) {
	const bs = 256
	for off, o := 0, 0; o < len(dst); off, o = off+144, o+bs {
		d := dequantF16(src[off:])
		dmin := dequantF16(src[off+2:])
		scales := src[off+4 : off+16]
		qs := src[off+16 : off+144]
		dp := dst[o : o+bs]
		for j, is, qoff := 0, 0, 0; j < bs; j, is, qoff = j+64, is+2, qoff+32 {
			sc1, m1 := getScaleMinK4(is, scales)
			sc2, m2 := getScaleMinK4(is+1, scales)
			d1, mn1 := d*float32(sc1), dmin*float32(m1)
			d2, mn2 := d*float32(sc2), dmin*float32(m2)
			for l := 0; l < 32; l++ {
				b := qs[qoff+l]
				dp[j+l] = d1*float32(b&0x0F) - mn1
				dp[j+32+l] = d2*float32(b>>4) - mn2
			}
		}
	}
}

func dequantRowQ5_K(src []byte, dst []float32) {
	const bs = 256
	for off, o := 0, 0; o < len(dst); off, o = off+176, o+bs {
		d := dequantF16(src[off:])
		dmin := dequantF16(src[off+2:])
		scales := src[off+4 : off+16]
		qh := src[off+16 : off+48]
		qs := src[off+48 : off+176]
		dp := dst[o : o+bs]
		for j, is, qoff, pair := 0, 0, 0, 0; j < bs; j, is, qoff, pair = j+64, is+2, qoff+32, pair+1 {
			sc1, m1 := getScaleMinK4(is, scales)
			sc2, m2 := getScaleMinK4(is+1, scales)
			d1, mn1 := d*float32(sc1), dmin*float32(m1)
			d2, mn2 := d*float32(sc2), dmin*float32(m2)
			u1 := byte(1) << uint(2*pair)
			u2 := byte(2) << uint(2*pair)
			for l := 0; l < 32; l++ {
				b := qs[qoff+l]
				q1 := b & 0x0F
				q2 := b >> 4
				if qh[l]&u1 != 0 {
					q1 += 16
				}
				if qh[l]&u2 != 0 {
					q2 += 16
				}
				dp[j+l] = d1*float32(q1) - mn1
				dp[j+32+l] = d2*float32(q2) - mn2
			}
		}
	}
}

func dequantRowQ6_K(src []byte, dst []float32) {
	const bs = 256
	for off, o := 0, 0; o < len(dst); off, o = off+210, o+bs {
		ql := src[off : off+128]
		qh := src[off+128 : off+192]
		scales := src[off+192 : off+208]
		d := dequantF16(src[off+208:])
		dp := dst[o : o+bs]
		for half := 0; half < 2; half++ {
			qlb := ql[64*half:]
			qhb := qh[32*half:]
			scb := scales[8*half:]
			base := 128 * half
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := int((qlb[l]&0x0F)|((qhb[l]>>0)&3)<<4) - 32
				q2 := int((qlb[l+32]&0x0F)|((qhb[l]>>2)&3)<<4) - 32
				q3 := int((qlb[l]>>4)|((qhb[l]>>4)&3)<<4) - 32
				q4 := int((qlb[l+32]>>4)|((qhb[l]>>6)&3)<<4) - 32
				dp[base+l] = d * float32(int8(scb[is+0])) * float32(q1)
				dp[base+l+32] = d * float32(int8(scb[is+2])) * float32(q2)
				dp[base+l+64] = d * float32(int8(scb[is+4])) * float32(q3)
				dp[base+l+96] = d * float32(int8(scb[is+6])) * float32(q4)
			}
		}
	}
}

// dequantizeRow converts one row of quantized weights into float32 values.
func dequantizeRow(d weightDType, src []byte, dst []float32) error {
	if !d.quantized() {
		return fmt.Errorf("dequantizeRow: dtype %s is not quantized", d)
	}
	bs := d.quantBlockSize()
	if len(dst)%bs != 0 {
		return fmt.Errorf("dequantizeRow: row length %d is not a multiple of block size %d (%s)", len(dst), bs, d)
	}
	want := d.rowBytes(len(dst))
	if len(src) < want {
		return fmt.Errorf("dequantizeRow: source has %d bytes, need %d for %d %s weights", len(src), want, len(dst), d)
	}
	switch d {
	case dtypeQ4_0:
		dequantRowQ4_0(src, dst)
	case dtypeQ4_1:
		dequantRowQ4_1(src, dst)
	case dtypeQ5_0:
		dequantRowQ5_0(src, dst)
	case dtypeQ5_1:
		dequantRowQ5_1(src, dst)
	case dtypeQ8_0:
		dequantRowQ8_0(src, dst)
	case dtypeQ4_K:
		dequantRowQ4_K(src, dst)
	case dtypeQ5_K:
		dequantRowQ5_K(src, dst)
	case dtypeQ6_K:
		dequantRowQ6_K(src, dst)
	}
	return nil
}

// quantScratchPool reuses float32 row buffers in the CPU quantized matvec and
// prefill paths so each weight row is dequantized once per parallel worker.
var quantScratchPool = sync.Pool{New: func() any { b := make([]float32, 0); return &b }}

func getQuantScratch(n int) []float32 {
	p := quantScratchPool.Get().(*[]float32)
	b := *p
	if cap(b) < n {
		b = make([]float32, n)
	} else {
		b = b[:n]
	}
	return b
}

func putQuantScratch(b []float32) {
	b = b[:0]
	quantScratchPool.Put(&b)
}

// supportedQuantDtypesDescription is used in error messages.
const supportedQuantDtypesDescription = "F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K"

// dotQuantRow computes the dot product of one quantized weight row with x
// without materializing the dequantized row in memory. Scaling/min factors are
// hoisted out of inner loops and applied once per block/sub-block, which makes
// CPU decode faster than dequantize-to-scratch followed by a separate dot.
func dotQuantRow(d weightDType, src []byte, x []float32) float32 {
	switch d {
	case dtypeQ4_0:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+18, o+32 {
			dd := dequantF16(src[off:])
			qs := src[off+2 : off+18]
			var sum float32
			for j := 0; j < 16; j++ {
				b := qs[j]
				sum += float32(int(b&0x0F)-8)*x[o+j] + float32(int(b>>4)-8)*x[o+j+16]
			}
			total += dd * sum
		}
		return total
	case dtypeQ4_1:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+20, o+32 {
			dd := dequantF16(src[off:])
			m := dequantF16(src[off+2:])
			qs := src[off+4 : off+20]
			var sumQ, sumX float32
			for j := 0; j < 16; j++ {
				b := qs[j]
				x0, x1 := x[o+j], x[o+j+16]
				sumQ += float32(b&0x0F)*x0 + float32(b>>4)*x1
				sumX += x0 + x1
			}
			total += dd*sumQ + m*sumX
		}
		return total
	case dtypeQ5_0:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+22, o+32 {
			dd := dequantF16(src[off:])
			qh := binary.LittleEndian.Uint32(src[off+2:])
			qs := src[off+6 : off+22]
			var sum float32
			for j := 0; j < 16; j++ {
				b := qs[j]
				q0 := int(b&0x0F) | (int((qh>>uint(j))&1) << 4)
				q1 := int(b>>4) | (int((qh>>uint(j+16))&1) << 4)
				sum += float32(q0-16)*x[o+j] + float32(q1-16)*x[o+j+16]
			}
			total += dd * sum
		}
		return total
	case dtypeQ5_1:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+24, o+32 {
			dd := dequantF16(src[off:])
			m := dequantF16(src[off+2:])
			qh := binary.LittleEndian.Uint32(src[off+4:])
			qs := src[off+8 : off+24]
			var sumQ, sumX float32
			for j := 0; j < 16; j++ {
				b := qs[j]
				q0 := int(b&0x0F) | (int((qh>>uint(j))&1) << 4)
				q1 := int(b>>4) | (int((qh>>uint(j+16))&1) << 4)
				x0, x1 := x[o+j], x[o+j+16]
				sumQ += float32(q0)*x0 + float32(q1)*x1
				sumX += x0 + x1
			}
			total += dd*sumQ + m*sumX
		}
		return total
	case dtypeQ8_0:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+34, o+32 {
			dd := dequantF16(src[off:])
			qs := src[off+2 : off+34]
			var sum float32
			for j := 0; j < 32; j++ {
				sum += float32(int8(qs[j])) * x[o+j]
			}
			total += dd * sum
		}
		return total
	case dtypeQ4_K:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+144, o+256 {
			dd := dequantF16(src[off:])
			dmin := dequantF16(src[off+2:])
			scales := src[off+4 : off+16]
			qs := src[off+16 : off+144]
			for j, is, qoff := 0, 0, 0; j < 256; j, is, qoff = j+64, is+2, qoff+32 {
				sc1, m1 := getScaleMinK4(is, scales)
				sc2, m2 := getScaleMinK4(is+1, scales)
				var sumQ1, sumX1, sumQ2, sumX2 float32
				for l := 0; l < 32; l++ {
					b := qs[qoff+l]
					x0, x1 := x[o+j+l], x[o+j+32+l]
					sumQ1 += float32(b&0x0F) * x0
					sumQ2 += float32(b>>4) * x1
					sumX1 += x0
					sumX2 += x1
				}
				total += dd*float32(sc1)*sumQ1 - dmin*float32(m1)*sumX1
				total += dd*float32(sc2)*sumQ2 - dmin*float32(m2)*sumX2
			}
		}
		return total
	case dtypeQ5_K:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+176, o+256 {
			dd := dequantF16(src[off:])
			dmin := dequantF16(src[off+2:])
			scales := src[off+4 : off+16]
			qh := src[off+16 : off+48]
			qs := src[off+48 : off+176]
			for j, is, qoff, pair := 0, 0, 0, 0; j < 256; j, is, qoff, pair = j+64, is+2, qoff+32, pair+1 {
				sc1, m1 := getScaleMinK4(is, scales)
				sc2, m2 := getScaleMinK4(is+1, scales)
				u1 := byte(1) << uint(2*pair)
				u2 := byte(2) << uint(2*pair)
				var sumQ1, sumX1, sumQ2, sumX2 float32
				for l := 0; l < 32; l++ {
					b := qs[qoff+l]
					q1 := b & 0x0F
					q2 := b >> 4
					if qh[l]&u1 != 0 {
						q1 += 16
					}
					if qh[l]&u2 != 0 {
						q2 += 16
					}
					x0, x1 := x[o+j+l], x[o+j+32+l]
					sumQ1 += float32(q1) * x0
					sumQ2 += float32(q2) * x1
					sumX1 += x0
					sumX2 += x1
				}
				total += dd*float32(sc1)*sumQ1 - dmin*float32(m1)*sumX1
				total += dd*float32(sc2)*sumQ2 - dmin*float32(m2)*sumX2
			}
		}
		return total
	case dtypeQ6_K:
		var total float32
		for off, o := 0, 0; o < len(x); off, o = off+210, o+256 {
			ql := src[off : off+128]
			qh := src[off+128 : off+192]
			scales := src[off+192 : off+208]
			dd := dequantF16(src[off+208:])
			for half := 0; half < 2; half++ {
				qlb := ql[64*half:]
				qhb := qh[32*half:]
				scb := scales[8*half:]
				base := o + 128*half
				for is := 0; is < 2; is++ {
					var s1, s2, s3, s4 float32
					for l := is * 16; l < is*16+16; l++ {
						q1 := int((qlb[l]&0x0F)|((qhb[l]>>0)&3)<<4) - 32
						q2 := int((qlb[l+32]&0x0F)|((qhb[l]>>2)&3)<<4) - 32
						q3 := int((qlb[l]>>4)|((qhb[l]>>4)&3)<<4) - 32
						q4 := int((qlb[l+32]>>4)|((qhb[l]>>6)&3)<<4) - 32
						s1 += float32(q1) * x[base+l]
						s2 += float32(q2) * x[base+l+32]
						s3 += float32(q3) * x[base+l+64]
						s4 += float32(q4) * x[base+l+96]
					}
					total += dd * (float32(int8(scb[is+0]))*s1 + float32(int8(scb[is+2]))*s2 +
						float32(int8(scb[is+4]))*s3 + float32(int8(scb[is+6]))*s4)
				}
			}
		}
		return total
	}
	return 0
}
