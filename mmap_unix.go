//go:build unix

package goformer

import (
	"fmt"
	"os"
	"syscall"
)

// mmapFile maps the file read-only into memory and returns the mapped bytes
// together with a function that unmaps them.
func mmapFile(f *os.File, size int64) ([]byte, func() error, error) {
	if size <= 0 {
		return nil, func() error { return nil }, nil
	}
	maxInt := int64(^uint(0) >> 1)
	if size > maxInt {
		return nil, nil, fmt.Errorf("file too large to map: %d bytes", size)
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, err
	}
	return data, func() error { return syscall.Munmap(data) }, nil
}
