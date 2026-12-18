//go:build linux

package goformer

import (
	"fmt"

	"github.com/ebitengine/purego"
)

func openCUDALib() (*cudaLib, error) {
	var handle uintptr
	var err error
	for _, name := range []string{"libcuda.so.1", "libcuda.so"} {
		handle, err = purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err == nil {
			break
		}
	}
	if err != nil {
		return nil, fmt.Errorf("CUDA driver library not found (libcuda.so.1); install the NVIDIA driver to use the CUDA backend: %w", err)
	}
	lib := &cudaLib{}
	regs := []struct {
		fn   any
		name string
	}{
		{&lib.cuInit, "cuInit"},
		{&lib.cuDeviceGetCount, "cuDeviceGetCount"},
		{&lib.cuDeviceGet, "cuDeviceGet"},
		{&lib.cuDeviceGetName, "cuDeviceGetName"},
		{&lib.cuDeviceTotalMem, "cuDeviceTotalMem_v2"},
		{&lib.cuDeviceGetAttribute, "cuDeviceGetAttribute"},
		{&lib.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"},
		{&lib.cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2"},
		{&lib.cuCtxSetCurrent, "cuCtxSetCurrent"},
		{&lib.cuModuleLoadData, "cuModuleLoadData"},
		{&lib.cuModuleUnload, "cuModuleUnload"},
		{&lib.cuModuleGetFunction, "cuModuleGetFunction"},
		{&lib.cuMemAlloc, "cuMemAlloc_v2"},
		{&lib.cuMemFree, "cuMemFree_v2"},
		{&lib.cuMemcpyHtoD, "cuMemcpyHtoD_v2"},
		{&lib.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"},
		{&lib.cuMemcpyDtoH, "cuMemcpyDtoH_v2"},
		{&lib.cuMemcpyDtoD, "cuMemcpyDtoD_v2"},
		{&lib.cuMemGetInfo, "cuMemGetInfo_v2"},
		{&lib.cuStreamCreate, "cuStreamCreate"},
		{&lib.cuStreamDestroy, "cuStreamDestroy_v2"},
		{&lib.cuStreamSynchronize, "cuStreamSynchronize"},
		{&lib.cuLaunchKernel, "cuLaunchKernel"},
		{&lib.cuGetErrorName, "cuGetErrorName"},
	}
	for _, r := range regs {
		addr, err := purego.Dlsym(handle, r.name)
		if err != nil {
			return nil, fmt.Errorf("CUDA driver symbol %s not found: %w", r.name, err)
		}
		purego.RegisterFunc(r.fn, addr)
	}
	return lib, nil
}
