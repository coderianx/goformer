package goformer

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// CUDA device attribute / result constants from cuda.h.
const (
	cudaAttrComputeMajor = 75
	cudaAttrComputeMinor = 76

	cudaSuccess       = 0
	cudaErrorOutOfMem = 2
)

// cudaKernelNames lists every kernel function embedded in cuda_kernels.ptx.
var cudaKernelNames = []string{
	"k_embed_1d",
	"k_embed_dm",
	"k_embed_quant",
	"k_gemv_bf16",
	"k_gemm_bf16_dm",
	"k_linear_q4_0",
	"k_linear_q4_1",
	"k_linear_q5_0",
	"k_linear_q5_1",
	"k_linear_q8_0",
	"k_linear_q4_k",
	"k_linear_q5_k",
	"k_linear_q6_k",
	"k_rmsnorm_dm",
	"k_rmsnorm_heads_dm",
	"k_rope_dm",
	"k_attention_dm",
	"k_append_kv_paged",
	"k_attention_paged_dm",
	"k_gather_cols",
	"k_silu",
	"k_gelu",
	"k_sigmoid",
	"k_mul",
	"k_add_inplace",
	"k_add_scaled_inplace",
	"k_add",
	"k_copy",
	"k_zero",
	"k_moe_scatter_add",
	"k_append_kv",
	"k_extract_last",
}

// cudaLib holds dynamically loaded CUDA driver API functions.
type cudaLib struct {
	cuInit                    func(flags uint32) int32
	cuDeviceGetCount          func(count *int32) int32
	cuDeviceGet               func(device *int32, ordinal int32) int32
	cuDeviceGetName           func(name unsafe.Pointer, length int32, device int32) int32
	cuDeviceTotalMem          func(bytes *uintptr, device int32) int32
	cuDeviceGetAttribute      func(value *int32, attrib int32, device int32) int32
	cuDevicePrimaryCtxRetain  func(ctx *uintptr, device int32) int32
	cuDevicePrimaryCtxRelease func(device int32) int32
	cuCtxSetCurrent           func(ctx uintptr) int32
	cuModuleLoadData          func(module *uintptr, image unsafe.Pointer) int32
	cuModuleUnload            func(module uintptr) int32
	cuModuleGetFunction       func(fn *uintptr, module uintptr, name string) int32
	cuMemAlloc                func(ptr *uintptr, bytes uintptr) int32
	cuMemFree                 func(ptr uintptr) int32
	cuMemcpyHtoD              func(dst uintptr, src unsafe.Pointer, bytes uintptr) int32
	cuMemcpyHtoDAsync         func(dst uintptr, src unsafe.Pointer, bytes uintptr, stream uintptr) int32
	cuMemcpyDtoH              func(dst unsafe.Pointer, src uintptr, bytes uintptr) int32
	cuMemcpyDtoD              func(dst, src uintptr, bytes uintptr) int32
	cuMemGetInfo              func(free, total *uintptr) int32
	cuStreamCreate            func(stream *uintptr, flags uint32) int32
	cuStreamDestroy           func(stream uintptr) int32
	cuStreamSynchronize       func(stream uintptr) int32
	cuLaunchKernel            func(fn uintptr, gx, gy, gz, bx, by, bz, sharedMem uint32, stream uintptr, params, extra unsafe.Pointer) int32
	cuGetErrorName            func(res int32, name *unsafe.Pointer) int32
}

var (
	cudaLibOnce     sync.Once
	cudaLibInstance *cudaLib
	cudaLibErr      error
)

// getCUDALib lazily opens the CUDA driver library and calls cuInit.
func getCUDALib() (*cudaLib, error) {
	cudaLibOnce.Do(func() {
		lib, err := openCUDALib()
		if err != nil {
			cudaLibErr = err
			return
		}
		if r := lib.cuInit(0); r != 0 {
			cudaLibErr = fmt.Errorf("CUDA driver initialization failed: %s", lib.resultString(r))
			return
		}
		cudaLibInstance = lib
	})
	return cudaLibInstance, cudaLibErr
}

func cString(p unsafe.Pointer) string {
	if p == nil {
		return ""
	}
	var buf []byte
	for i := uintptr(0); i < 256; i++ {
		c := *(*byte)(unsafe.Add(p, i))
		if c == 0 {
			break
		}
		buf = append(buf, c)
	}
	return string(buf)
}

func (l *cudaLib) resultString(res int32) string {
	if res == cudaSuccess {
		return "CUDA_SUCCESS"
	}
	if l.cuGetErrorName != nil {
		var namePtr unsafe.Pointer
		if l.cuGetErrorName(res, &namePtr) == 0 && namePtr != nil {
			if s := cString(namePtr); s != "" {
				return fmt.Sprintf("%s (%d)", s, res)
			}
		}
	}
	return fmt.Sprintf("CUresult %d", res)
}

func (l *cudaLib) err(op string, res int32) error {
	return fmt.Errorf("cuda: %s: %s", op, l.resultString(res))
}

// cudaListDevices enumerates the CUDA devices available on this machine.
func cudaListDevices() ([]DeviceInfo, error) {
	lib, err := getCUDALib()
	if err != nil {
		return nil, err
	}
	var count int32
	if r := lib.cuDeviceGetCount(&count); r != 0 {
		return nil, lib.err("cuDeviceGetCount", r)
	}
	if count <= 0 {
		return []DeviceInfo{}, nil
	}
	devices := make([]DeviceInfo, 0, count)
	for i := int32(0); i < count; i++ {
		info, err := queryCUDADevice(lib, i)
		if err != nil {
			return nil, err
		}
		devices = append(devices, info)
	}
	return devices, nil
}

func queryCUDADevice(lib *cudaLib, ordinal int32) (DeviceInfo, error) {
	var dev int32
	if r := lib.cuDeviceGet(&dev, ordinal); r != 0 {
		return DeviceInfo{}, lib.err("cuDeviceGet", r)
	}
	var nameBuf [256]byte
	if r := lib.cuDeviceGetName(unsafe.Pointer(&nameBuf[0]), int32(len(nameBuf)), dev); r != 0 {
		return DeviceInfo{}, lib.err("cuDeviceGetName", r)
	}
	name := ""
	for _, b := range nameBuf {
		if b == 0 {
			break
		}
		name += string(b)
	}
	var total uintptr
	if r := lib.cuDeviceTotalMem(&total, dev); r != 0 {
		return DeviceInfo{}, lib.err("cuDeviceTotalMem", r)
	}
	var major, minor int32
	if r := lib.cuDeviceGetAttribute(&major, cudaAttrComputeMajor, dev); r != 0 {
		return DeviceInfo{}, lib.err("cuDeviceGetAttribute", r)
	}
	if r := lib.cuDeviceGetAttribute(&minor, cudaAttrComputeMinor, dev); r != 0 {
		return DeviceInfo{}, lib.err("cuDeviceGetAttribute", r)
	}
	return DeviceInfo{
		Type:         "cuda",
		ID:           int(ordinal),
		Name:         name,
		MemoryBytes:  int64(total),
		ComputeMajor: int(major),
		ComputeMinor: int(minor),
	}, nil
}

// cudaContext represents one CUDA device context with the embedded PTX module
// loaded. Operations on a context must be executed through withCtx so that the
// calling OS thread has the context bound.
type cudaContext struct {
	lib     *cudaLib
	info    DeviceInfo
	dev     int32
	ctx     uintptr
	module  uintptr
	kernels map[string]uintptr
}

func newCUDAContext(deviceID int) (*cudaContext, error) {
	lib, err := getCUDALib()
	if err != nil {
		return nil, err
	}
	var count int32
	if r := lib.cuDeviceGetCount(&count); r != 0 {
		return nil, lib.err("cuDeviceGetCount", r)
	}
	if count <= 0 {
		return nil, fmt.Errorf("no CUDA devices found")
	}
	if deviceID < 0 || deviceID >= int(count) {
		return nil, fmt.Errorf("CUDA device %d not found (%d device(s) available)", deviceID, count)
	}
	info, err := queryCUDADevice(lib, int32(deviceID))
	if err != nil {
		return nil, err
	}
	if info.ComputeMajor < 8 {
		return nil, fmt.Errorf("CUDA device %q has compute capability %d.%d; Goformer requires 8.0 or newer (Ampere+)",
			info.Name, info.ComputeMajor, info.ComputeMinor)
	}
	var dev int32
	if r := lib.cuDeviceGet(&dev, int32(deviceID)); r != 0 {
		return nil, lib.err("cuDeviceGet", r)
	}
	c := &cudaContext{lib: lib, info: info, dev: dev, kernels: make(map[string]uintptr, len(cudaKernelNames))}
	if r := lib.cuDevicePrimaryCtxRetain(&c.ctx, dev); r != 0 {
		return nil, lib.err("cuDevicePrimaryCtxRetain", r)
	}
	err = c.withCtx(func() error {
		ptx := make([]byte, len(cudaKernelPTX)+1)
		copy(ptx, cudaKernelPTX)
		if r := lib.cuModuleLoadData(&c.module, unsafe.Pointer(&ptx[0])); r != 0 {
			return lib.err("cuModuleLoadData", r)
		}
		for _, name := range cudaKernelNames {
			var fn uintptr
			if r := lib.cuModuleGetFunction(&fn, c.module, name); r != 0 {
				return fmt.Errorf("CUDA kernel %q not found in embedded PTX: %w", name, lib.err("cuModuleGetFunction", r))
			}
			c.kernels[name] = fn
		}
		runtime.KeepAlive(ptx)
		return nil
	})
	if err != nil {
		c.ctx = 0
		lib.cuDevicePrimaryCtxRelease(dev)
		return nil, err
	}
	return c, nil
}

// withCtx binds the CUDA context to the current OS thread for the duration of
// fn and executes fn. It is safe to call from any goroutine.
func (c *cudaContext) withCtx(fn func() error) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if r := c.lib.cuCtxSetCurrent(c.ctx); r != 0 {
		return c.lib.err("cuCtxSetCurrent", r)
	}
	return fn()
}

func (c *cudaContext) close() error {
	if c == nil {
		return nil
	}
	var firstErr error
	if c.ctx != 0 {
		_ = c.withCtx(func() error {
			if c.module != 0 {
				if r := c.lib.cuModuleUnload(c.module); r != 0 {
					firstErr = c.lib.err("cuModuleUnload", r)
				}
				c.module = 0
			}
			_ = c.lib.cuCtxSetCurrent(0)
			return nil
		})
		runtime.LockOSThread()
		if r := c.lib.cuDevicePrimaryCtxRelease(c.dev); r != 0 && firstErr == nil {
			firstErr = c.lib.err("cuDevicePrimaryCtxRelease", r)
		}
		runtime.UnlockOSThread()
		c.ctx = 0
	}
	return firstErr
}

// launch enqueues a kernel on stream. It must be called from inside withCtx.
func (c *cudaContext) launch(stream uintptr, kernel string, gx, gy, gz, bx, by, bz uint32, args ...any) error {
	fn, ok := c.kernels[kernel]
	if !ok {
		return fmt.Errorf("cuda: kernel %q is not loaded", kernel)
	}
	if len(args) > 24 {
		return fmt.Errorf("cuda: too many kernel arguments (%d)", len(args))
	}
	var vals [24]uint64
	var ptrs [24]unsafe.Pointer
	for i, a := range args {
		switch v := a.(type) {
		case uintptr:
			vals[i] = uint64(v)
		case int:
			vals[i] = uint64(uint32(int32(v)))
		case int32:
			vals[i] = uint64(uint32(v))
		case uint32:
			vals[i] = uint64(v)
		case float32:
			vals[i] = uint64(math.Float32bits(v))
		default:
			return fmt.Errorf("cuda: unsupported kernel argument type %T", a)
		}
		ptrs[i] = unsafe.Pointer(&vals[i])
	}
	var params unsafe.Pointer
	if len(args) > 0 {
		params = unsafe.Pointer(&ptrs[0])
	}
	r := c.lib.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, stream, params, nil)
	runtime.KeepAlive(vals)
	runtime.KeepAlive(ptrs)
	if r != 0 {
		return c.lib.err("cuLaunchKernel("+kernel+")", r)
	}
	return nil
}

func (c *cudaContext) memInfo() (freeBytes, totalBytes int64, err error) {
	var free, total uintptr
	r := c.lib.cuMemGetInfo(&free, &total)
	if r != 0 {
		return 0, 0, c.lib.err("cuMemGetInfo", r)
	}
	return int64(free), int64(total), nil
}

// cudaPool tracks device allocations belonging to a model or a generation
// state so they can all be freed together. Methods must be called from inside
// withCtx.
type cudaPool struct {
	c     *cudaContext
	sizes map[uintptr]int64
	total int64
}

func newCUDAPool(c *cudaContext) *cudaPool {
	return &cudaPool{c: c, sizes: make(map[uintptr]int64)}
}

func (p *cudaPool) alloc(bytes int64) (uintptr, error) {
	if bytes <= 0 {
		bytes = 4
	}
	var ptr uintptr
	if r := p.c.lib.cuMemAlloc(&ptr, uintptr(bytes)); r != 0 {
		if r == cudaErrorOutOfMem {
			return 0, fmt.Errorf("CUDA out of memory while allocating %.1f MiB", float64(bytes)/(1<<20))
		}
		return 0, p.c.lib.err("cuMemAlloc", r)
	}
	p.sizes[ptr] = bytes
	p.total += bytes
	return ptr, nil
}

func (p *cudaPool) free(ptr uintptr) {
	if ptr == 0 {
		return
	}
	if sz, ok := p.sizes[ptr]; ok {
		delete(p.sizes, ptr)
		p.total -= sz
		p.c.lib.cuMemFree(ptr)
	}
}

// close frees all tracked allocations. It must be called from inside withCtx.
func (p *cudaPool) close() error {
	var firstErr error
	for ptr := range p.sizes {
		if r := p.c.lib.cuMemFree(ptr); r != 0 && firstErr == nil {
			firstErr = p.c.lib.err("cuMemFree", r)
		}
	}
	p.sizes = make(map[uintptr]int64)
	p.total = 0
	return firstErr
}

func (c *cudaContext) copyHtoD(dst uintptr, src unsafe.Pointer, bytes int) error {
	if bytes <= 0 {
		return nil
	}
	if r := c.lib.cuMemcpyHtoD(dst, src, uintptr(bytes)); r != 0 {
		return c.lib.err("cuMemcpyHtoD", r)
	}
	return nil
}

func (c *cudaContext) copyHtoDAsync(stream, dst uintptr, src unsafe.Pointer, bytes int) error {
	if bytes <= 0 {
		return nil
	}
	if r := c.lib.cuMemcpyHtoDAsync(dst, src, uintptr(bytes), stream); r != 0 {
		return c.lib.err("cuMemcpyHtoDAsync", r)
	}
	return nil
}

func (c *cudaContext) copyDtoH(dst unsafe.Pointer, src uintptr, bytes int) error {
	if bytes <= 0 {
		return nil
	}
	if r := c.lib.cuMemcpyDtoH(dst, src, uintptr(bytes)); r != 0 {
		return c.lib.err("cuMemcpyDtoH", r)
	}
	return nil
}

func (c *cudaContext) copyDtoD(dst, src uintptr, bytes int) error {
	if bytes <= 0 {
		return nil
	}
	if r := c.lib.cuMemcpyDtoD(dst, src, uintptr(bytes)); r != 0 {
		return c.lib.err("cuMemcpyDtoD", r)
	}
	return nil
}
