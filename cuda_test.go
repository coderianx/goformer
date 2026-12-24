package goformer

import (
	"fmt"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func cudaAvailable(t *testing.T) []DeviceInfo {
	t.Helper()
	devs := AvailableDevices()
	if len(devs) == 0 {
		t.Skip("no CUDA device available")
	}
	return devs
}

func TestCUDADevices(t *testing.T) {
	devs := cudaAvailable(t)
	for _, d := range devs {
		t.Logf("device %d: %s (%s, cc %d.%d, %.0f MiB)", d.ID, d.Name, d.Type, d.ComputeMajor, d.ComputeMinor, float64(d.MemoryBytes)/(1<<20))
		if d.Type != "cuda" || d.Name == "" || d.MemoryBytes <= 0 {
			t.Errorf("unexpected device info: %+v", d)
		}
		if d.ComputeMajor < 8 {
			t.Errorf("unexpected compute capability %d.%d", d.ComputeMajor, d.ComputeMinor)
		}
	}
}

func maxAbsDiff(a, b []float32) (float64, int) {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var maxDiff float64
	idx := 0
	for i := 0; i < n; i++ {
		if d := math.Abs(float64(a[i] - b[i])); d > maxDiff {
			maxDiff = d
			idx = i
		}
	}
	return maxDiff, idx
}

func TestCUDASyntheticModels(t *testing.T) {
	cudaAvailable(t)
	for _, family := range []string{"qwen2", "llama", "qwen3", "qwen3_moe", "nanbeige", "minimax_m2", "muse_glimmer", "mistral", "phi3", "gemma2", "gemma3cg", "olmo2", "granite", "smollm3"} {
		t.Run(family, func(t *testing.T) {
			dir := writeSyntheticModelDir(t, family, "BF16")
			cpu, err := LoadModel(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer cpu.Close()
			gpu, err := LoadModel(dir, WithDevice("cuda"))
			if err != nil {
				t.Fatalf("load CUDA model: %v", err)
			}
			defer gpu.Close()
			if gpu.Device() != "cuda:0" {
				t.Fatalf("Device() = %q, want cuda:0", gpu.Device())
			}
			if cpu.Device() != "cpu" {
				t.Fatalf("CPU Device() = %q, want cpu", cpu.Device())
			}

			tok, err := LoadTokenizer(dir)
			if err != nil {
				t.Fatal(err)
			}
			msgs := []Message{{Role: "user", Content: "hi"}}
			prompt, err := tok.ApplyChatTemplate(msgs, WithAddGenerationPrompt(true))
			if err != nil {
				t.Fatal(err)
			}
			// Prompt longer than one prefill chunk in some cases; also add a
			// second multi-token forward to exercise KV cache reuse.
			ids := append(append([]int{}, prompt...), prompt...)

			cpuLogits := modelLogits(t, cpu, ids)
			gpuLogits := modelLogits(t, gpu, ids)
			if len(cpuLogits) != len(gpuLogits) {
				t.Fatalf("logit length mismatch: %d vs %d", len(cpuLogits), len(gpuLogits))
			}
			diff, at := maxAbsDiff(cpuLogits, gpuLogits)
			var maxAbs float64
			for _, v := range cpuLogits {
				if a := math.Abs(float64(v)); a > maxAbs {
					maxAbs = a
				}
			}
			fmt.Printf("%s synthetic logits: max diff %.6f at %d (max abs %.4f), cpu argmax=%d gpu argmax=%d\n",
				family, diff, at, maxAbs, argmaxFloat32(cpuLogits), argmaxFloat32(gpuLogits))
			if diff > 0.02*(1+maxAbs) {
				t.Fatalf("CUDA logits differ too much: max diff %v (max abs %v)", diff, maxAbs)
			}

			cpuOut, err := cpu.Generate(ids, WithMaxNewTokens(5), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatal(err)
			}
			gpuOut, err := gpu.Generate(ids, WithMaxNewTokens(5), WithDoSample(false), WithRepetitionPenalty(1.0))
			if err != nil {
				t.Fatalf("CUDA Generate: %v", err)
			}
			if len(cpuOut) != len(gpuOut) {
				t.Fatalf("generated length mismatch: cpu=%d gpu=%d", len(cpuOut), len(gpuOut))
			}
			for i := range cpuOut {
				if cpuOut[i] != gpuOut[i] {
					t.Fatalf("token mismatch at %d: cpu=%d gpu=%d", i, cpuOut[i], gpuOut[i])
				}
			}

			// Chat with streaming on GPU must work and match between runs.
			var streamed strings.Builder
			ans, err := gpu.Chat(tok, msgs, WithMaxNewTokens(4), WithDoSample(true), WithSeed(7),
				WithStream(func(s string) bool { streamed.WriteString(s); return true }))
			if err != nil {
				t.Fatalf("CUDA Chat: %v", err)
			}
			if ans != streamed.String() {
				t.Fatalf("stream mismatch: %q vs %q", ans, streamed.String())
			}
		})
	}
}

func TestDeviceSpecParsing(t *testing.T) {
	cases := []struct {
		in   string
		kind deviceKind
		id   int
	}{
		{"", deviceCPU, 0},
		{"cpu", deviceCPU, 0},
		{"CPU", deviceCPU, 0},
		{"cuda", deviceCUDA, 0},
		{"cuda:1", deviceCUDA, 1},
		{" CUDA:2 ", deviceCUDA, 2},
		{"auto", deviceAuto, 0},
	}
	for _, tc := range cases {
		got, err := parseDeviceSpec(tc.in)
		if err != nil || got.kind != tc.kind || got.cudaID != tc.id {
			t.Errorf("parseDeviceSpec(%q) = %+v, %v", tc.in, got, err)
		}
	}
	for _, bad := range []string{"gpu", "cuda:", "cuda:-1", "cuda:x", "metal", "cpu:0"} {
		if _, err := parseDeviceSpec(bad); err == nil {
			t.Errorf("parseDeviceSpec(%q) succeeded", bad)
		}
	}
	// Invalid device strings fail LoadModel before any file or network access.
	if _, err := LoadModel("not-used", WithDevice("bogus")); err == nil || !strings.Contains(err.Error(), "invalid device") {
		t.Errorf("LoadModel with invalid device = %v", err)
	}
}

func TestDeviceSelection(t *testing.T) {
	dir := writeSyntheticModelDir(t, "qwen2", "BF16")
	cpu, err := LoadModel(dir, WithDevice("cpu"))
	if err != nil {
		t.Fatal(err)
	}
	if cpu.Device() != "cpu" {
		t.Fatalf("cpu device = %q", cpu.Device())
	}
	cpu.Close()

	hasCUDA := len(AvailableDevices()) > 0
	auto, err := LoadModel(dir, WithDevice("auto"))
	if err != nil {
		t.Fatal(err)
	}
	wantAuto := "cpu"
	if hasCUDA {
		wantAuto = "cuda:0"
	}
	if auto.Device() != wantAuto {
		t.Fatalf("auto device = %q, want %q", auto.Device(), wantAuto)
	}
	auto.Close()

	if hasCUDA {
		if _, err := LoadModel(dir, WithDevice("cuda:99")); err == nil {
			t.Error("LoadModel(cuda:99) succeeded")
		}
	}
}

func TestCUDAConcurrentGenerate(t *testing.T) {
	cudaAvailable(t)
	dir := writeSyntheticModelDir(t, "gemma3cg", "BF16")
	m, err := LoadModel(dir, WithDevice("cuda"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tok, err := LoadTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	msgs := []Message{{Role: "user", Content: "hi"}}
	prompt, err := tok.ApplyChatTemplate(msgs, WithAddGenerationPrompt(true))
	if err != nil {
		t.Fatal(err)
	}
	want, err := m.Generate(prompt, WithMaxNewTokens(5), WithDoSample(false))
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got, err := m.Generate(prompt, WithMaxNewTokens(5), WithDoSample(false))
			if err != nil {
				errs <- err
				return
			}
			if !reflect.DeepEqual(got, want) {
				errs <- fmt.Errorf("worker %d: got %v want %v", i, got, want)
			}
		}(i)
	}
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var sb strings.Builder
			ans, err := m.Chat(tok, msgs, WithMaxNewTokens(4), WithDoSample(true), WithSeed(3),
				WithStream(func(s string) bool { sb.WriteString(s); return true }))
			if err != nil {
				errs <- err
				return
			}
			if ans != sb.String() {
				errs <- fmt.Errorf("stream mismatch: %q vs %q", ans, sb.String())
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}
