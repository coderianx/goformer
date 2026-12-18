//go:build !unix

package goformer

import "os"

// mmapFile reads the file into memory on platforms without mmap support.
func mmapFile(f *os.File, _ int64) ([]byte, func() error, error) {
	data, err := os.ReadFile(f.Name())
	if err != nil {
		return nil, nil, err
	}
	return data, func() error { return nil }, nil
}
