// Command quickstart demonstrates the transformers-style API: load a
// tokenizer and a causal language model by Hugging Face model ID, apply the
// chat template, generate tokens and decode the result.
package main

import (
	"fmt"
	"log"

	"github.com/coderianx/goformer"
)

func main() {
	modelID := "Qwen/Qwen2.5-0.5B-Instruct"

	// Load the tokenizer and model by model ID (downloaded from the Hub if needed).
	tokenizer, err := goformer.AutoTokenizer.FromPretrained(modelID)
	if err != nil {
		log.Fatal(err)
	}
	// Pass goformer.WithDevice("cuda") (or "auto") to run on an NVIDIA GPU.
	model, err := goformer.AutoModelForCausalLM.FromPretrained(modelID)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	messages := []goformer.Message{
		{Role: "user", Content: "What is the Go programming language?"},
	}

	// apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
	inputs, err := tokenizer.ApplyChatTemplate(messages, goformer.WithAddGenerationPrompt(true))
	if err != nil {
		log.Fatal(err)
	}

	// model.generate(inputs, max_new_tokens=200, temperature=0.7, do_sample=True)
	outputs, err := model.Generate(inputs,
		goformer.WithMaxNewTokens(200),
		goformer.WithTemperature(0.7),
		goformer.WithDoSample(true),
	)
	if err != nil {
		log.Fatal(err)
	}

	// tokenizer.decode(outputs[0], skip_special_tokens=True)
	generated := outputs[len(inputs):]
	fmt.Println(tokenizer.Decode(generated, goformer.WithSkipSpecialTokens(true)))
}
