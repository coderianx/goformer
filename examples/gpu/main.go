// Command gpu demonstrates running a Hugging Face model on an NVIDIA GPU
// through Goformer's optional CUDA backend. The same program works on the CPU
// with -device cpu (or -device auto to prefer CUDA and fall back to the CPU).
//
// Example:
//
//	go run ./examples/gpu -model "Qwen/Qwen2.5-0.5B-Instruct" "What is the Go programming language?"
//	go run ./examples/gpu -model "Qwen/Qwen2.5-0.5B-Instruct" -greedy -max-new-tokens 64 "2+2=?"
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/coderianx/goformer"
)

func main() {
	modelID := flag.String("model", "Qwen/Qwen2.5-0.5B-Instruct", "Hugging Face model ID or local model directory")
	device := flag.String("device", "cuda", `compute device: "cuda", "cuda:N", "auto" or "cpu"`)
	maxTokens := flag.Int("max-new-tokens", 200, "maximum number of new tokens to generate")
	temperature := flag.Float64("temperature", 0.7, "sampling temperature")
	greedy := flag.Bool("greedy", false, "use greedy decoding instead of sampling")
	flag.Parse()

	question := strings.TrimSpace(strings.Join(flag.Args(), " "))
	if question == "" {
		question = "What is the Go programming language?"
	}

	// Show the CUDA devices visible to the NVIDIA driver (empty on CPU-only machines).
	if devices := goformer.AvailableDevices(); len(devices) == 0 {
		fmt.Fprintln(os.Stderr, "no CUDA devices found; trying the requested device anyway")
	} else {
		for _, d := range devices {
			fmt.Fprintf(os.Stderr, "device %s:%d  %s  cc %d.%d  %.1f GiB\n",
				d.Type, d.ID, d.Name, d.ComputeMajor, d.ComputeMinor, float64(d.MemoryBytes)/(1<<30))
		}
	}

	tokenizer, err := goformer.AutoTokenizer.FromPretrained(*modelID)
	if err != nil {
		fmt.Fprintln(os.Stderr, "failed to load tokenizer:", err)
		os.Exit(1)
	}

	t0 := time.Now()
	model, err := goformer.AutoModelForCausalLM.FromPretrained(*modelID, goformer.WithDevice(*device))
	if err != nil {
		fmt.Fprintln(os.Stderr, "failed to load model:", err)
		os.Exit(1)
	}
	defer model.Close()
	loadTime := time.Since(t0)
	fmt.Fprintf(os.Stderr, "loaded %s (%s) on %s in %v\n", *modelID, model.ModelType(), model.Device(), loadTime.Round(time.Millisecond))

	messages := []goformer.Message{{Role: "user", Content: question}}

	// Track token timings while Chat decodes the answer.
	start := time.Now()
	var firstToken, lastToken time.Time
	tokens := 0
	answer, err := model.Chat(tokenizer, messages,
		goformer.WithMaxNewTokens(*maxTokens),
		goformer.WithTemperature(*temperature),
		goformer.WithDoSample(!*greedy),
		goformer.WithOnToken(func(id int) bool {
			now := time.Now()
			if firstToken.IsZero() {
				firstToken = now
			}
			lastToken = now
			tokens++
			return true
		}),
		goformer.WithStream(func(text string) bool {
			fmt.Print(text)
			return true
		}),
	)
	fmt.Println()
	if err != nil {
		fmt.Fprintln(os.Stderr, "generation failed:", err)
		os.Exit(1)
	}
	total := time.Since(start)
	_ = answer

	// Report simple timings: time to the first generated token (includes prompt
	// prefill) and the decode speed between the first and last token.
	ttft := time.Duration(0)
	decodeRate := 0.0
	if !firstToken.IsZero() {
		ttft = firstToken.Sub(start)
	}
	if tokens > 1 && lastToken.After(firstToken) {
		decodeRate = float64(tokens-1) / lastToken.Sub(firstToken).Seconds()
	}
	fmt.Fprintf(os.Stderr, "\ndevice=%s tokens=%d first_token=%v total=%v decode=%.1f tok/s\n",
		model.Device(), tokens, ttft.Round(time.Millisecond), total.Round(time.Millisecond), decodeRate)
}
