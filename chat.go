package goformer

import (
	"context"
	"errors"
	"strings"
)

// Chat is a high-level convenience that renders the tokenizer's chat template
// (with add_generation_prompt=true), generates a response and returns the
// decoded text of the newly generated tokens (special tokens skipped).
//
// It accepts both GenerateOption values (WithMaxNewTokens, WithTemperature,
// WithTopP, WithStream, ...) and ChatTemplateOption values
// (WithEnableThinking, WithTemplateVariable, ...).
func (m *CausalLM) Chat(tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error) {
	return chatWithGenerate(tokenizer, messages, opts, m.generate)
}

// ChatContext is Chat with a context. It is equivalent to calling Chat with
// WithContext(ctx) appended to the options.
func (m *CausalLM) ChatContext(ctx context.Context, tokenizer *Tokenizer, messages []Message, opts ...ChatOption) (string, error) {
	opts = append(opts[:len(opts):len(opts)], WithContext(ctx))
	return m.Chat(tokenizer, messages, opts...)
}

type generateFunc func([]int, *generateParams) ([]int, error)

// chatWithGenerate implements Chat for both CausalLM and Engine.
func chatWithGenerate(tokenizer *Tokenizer, messages []Message, opts []ChatOption, gen generateFunc) (string, error) {
	if tokenizer == nil {
		return "", errors.New("goformer: tokenizer is nil")
	}
	co := &chatOptions{tpl: chatTemplateConfig{addGenerationPrompt: true}}
	for _, o := range opts {
		if o != nil {
			o.applyChat(co)
		}
	}
	genOpts := co.gen
	userOnToken := genOpts.onToken
	stream := genOpts.stream

	ids, err := tokenizer.ApplyChatTemplate(messages, func(c *chatTemplateConfig) { *c = co.tpl })
	if err != nil {
		return "", err
	}
	dec := &textStreamDecoder{t: tokenizer, skipSpecial: true}
	var sb strings.Builder
	genOpts.onToken = func(tokenID int) bool {
		piece := dec.add(tokenID)
		if piece != "" {
			sb.WriteString(piece)
			if stream != nil && !stream(piece) {
				return false
			}
		}
		if userOnToken != nil {
			return userOnToken(tokenID)
		}
		return true
	}
	if _, err := gen(ids, &genOpts); err != nil {
		return "", err
	}
	if tail := dec.flush(); tail != "" {
		sb.WriteString(tail)
		if stream != nil {
			stream(tail)
		}
	}
	return sb.String(), nil
}

// chatOptions collects generation and chat-template options for Chat.
type chatOptions struct {
	gen generateParams
	tpl chatTemplateConfig
}

// ChatOption is implemented by GenerateOption and ChatTemplateOption, so both
// kinds of options can be passed to CausalLM.Chat.
type ChatOption interface {
	applyChat(*chatOptions)
}

func (o GenerateOption) applyChat(c *chatOptions) {
	if o != nil {
		o(&c.gen)
	}
}

func (o ChatTemplateOption) applyChat(c *chatOptions) {
	if o != nil {
		o(&c.tpl)
	}
}
