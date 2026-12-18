// Command chat is a small streaming chat example.
//
// Usage:
//
//	go run ./examples/chat -model "Qwen/Qwen2.5-0.5B-Instruct" -device cuda "What is the Go programming language?"
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/coderianx/goformer"
)

func main() {
	modelID := flag.String("model", "Qwen/Qwen2.5-0.5B-Instruct", "Hugging Face model ID or local model directory")
	device := flag.String("device", "cpu", `compute device: "cpu", "cuda", "cuda:N" or "auto"`)
	maxTokens := flag.Int("max-new-tokens", 200, "maximum number of new tokens to generate")
	temperature := flag.Float64("temperature", 0.7, "sampling temperature")
	greedy := flag.Bool("greedy", false, "use greedy decoding instead of sampling")
	flag.Parse()

	question := strings.TrimSpace(strings.Join(flag.Args(), " "))
	if question == "" {
		question = "What is the Go programming language?"
	}

	tokenizer, err := goformer.AutoTokenizer.FromPretrained(*modelID)
	if err != nil {
		fmt.Fprintln(os.Stderr, "failed to load tokenizer:", err)
		os.Exit(1)
	}
	model, err := goformer.AutoModelForCausalLM.FromPretrained(*modelID, goformer.WithDevice(*device))
	if err != nil {
		fmt.Fprintln(os.Stderr, "failed to load model:", err)
		os.Exit(1)
	}
	defer model.Close()

	messages := []goformer.Message{{Role: "user", Content: question}}
	_, err = model.Chat(tokenizer, messages,
		goformer.WithMaxNewTokens(*maxTokens),
		goformer.WithTemperature(*temperature),
		goformer.WithDoSample(!*greedy),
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
}
