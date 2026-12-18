package goformer

import (
	"fmt"
	"strconv"
	"strings"
)

// DeviceInfo describes an available accelerator device.
type DeviceInfo struct {
	// Type is the device backend, currently "cuda" for NVIDIA GPUs.
	Type string
	// ID is the device ordinal within its backend (e.g. 0 for "cuda:0").
	ID int
	// Name is the human-readable device name reported by the driver.
	Name string
	// MemoryBytes is the total device memory in bytes.
	MemoryBytes int64
	// ComputeMajor and ComputeMinor describe the CUDA compute capability.
	ComputeMajor int
	ComputeMinor int
}

// AvailableDevices returns the accelerator devices available on this machine.
// It returns an empty slice when no CUDA driver or GPU is present. The CPU is
// always available and is not listed here.
func AvailableDevices() []DeviceInfo {
	devices, err := cudaListDevices()
	if err != nil {
		return nil
	}
	return devices
}

type deviceKind int

const (
	deviceCPU deviceKind = iota
	deviceCUDA
	deviceAuto
)

type deviceSpec struct {
	kind   deviceKind
	cudaID int
}

func parseDeviceSpec(s string) (deviceSpec, error) {
	v := strings.ToLower(strings.TrimSpace(s))
	switch {
	case v == "" || v == "cpu":
		return deviceSpec{kind: deviceCPU}, nil
	case v == "auto":
		return deviceSpec{kind: deviceAuto}, nil
	case v == "cuda":
		return deviceSpec{kind: deviceCUDA}, nil
	case strings.HasPrefix(v, "cuda:"):
		n, err := strconv.Atoi(v[len("cuda:"):])
		if err != nil || n < 0 {
			return deviceSpec{}, fmt.Errorf("invalid device %q: expected cuda:<non-negative device id>", s)
		}
		return deviceSpec{kind: deviceCUDA, cudaID: n}, nil
	default:
		return deviceSpec{}, fmt.Errorf("invalid device %q: use \"cpu\", \"cuda\", \"cuda:N\" or \"auto\"", s)
	}
}

// WithDevice selects the compute device used by LoadModel:
//
//	"cpu"    - run inference on the CPU (default)
//	"cuda"   - run inference on CUDA device 0
//	"cuda:N" - run inference on CUDA device N
//	"auto"   - use CUDA device 0 when available and the model fits in its
//	           memory; otherwise fall back to the CPU
//
// An invalid device string is reported by LoadModel. CUDA requires an NVIDIA
// driver; no CUDA toolkit or C compiler is needed at build or run time.
func WithDevice(device string) LoadOption {
	return func(c *loadConfig) { c.device = device }
}
