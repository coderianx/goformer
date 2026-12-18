//go:build !linux

package goformer

import "errors"

func openCUDALib() (*cudaLib, error) {
	return nil, errors.New("the CUDA backend is only supported on Linux in this version")
}
