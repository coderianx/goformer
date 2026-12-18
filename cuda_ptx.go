package goformer

import _ "embed"

// cudaKernelPTX is the embedded PTX for the CUDA backend. It is generated from
// cuda_kernels.cu by scripts/gen-cuda-ptx.sh and committed so that users do
// not need a CUDA toolkit, nvcc or clang at build time.
//
//go:embed cuda_kernels.ptx
var cudaKernelPTX []byte
