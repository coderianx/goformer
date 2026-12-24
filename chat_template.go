package goformer

import (
	"errors"
	"fmt"
	"strings"
)

// ChatTemplateOption configures chat template rendering.
type ChatTemplateOption func(*chatTemplateConfig)

type chatTemplateConfig struct {
	addGenerationPrompt bool
	vars                map[string]any
}

// WithAddGenerationPrompt controls whether the rendered prompt ends with the
// assistant turn header. It mirrors add_generation_prompt=True in transformers.
func WithAddGenerationPrompt(add bool) ChatTemplateOption {
	return func(c *chatTemplateConfig) { c.addGenerationPrompt = add }
}

// WithTemplateVariable passes an extra variable to the chat template (for
// example enable_thinking=false for Qwen3 models).
func WithTemplateVariable(name string, value any) ChatTemplateOption {
	return func(c *chatTemplateConfig) {
		if c.vars == nil {
			c.vars = make(map[string]any)
		}
		c.vars[name] = value
	}
}

// WithEnableThinking enables or disables thinking mode for models whose chat
// template supports the enable_thinking variable (e.g. Qwen3). It is shorthand
// for WithTemplateVariable("enable_thinking", enable).
func WithEnableThinking(enable bool) ChatTemplateOption {
	return WithTemplateVariable("enable_thinking", enable)
}

func resolveChatTemplateConfig(opts []ChatTemplateOption) chatTemplateConfig {
	cfg := chatTemplateConfig{}
	for _, o := range opts {
		if o != nil {
			o(&cfg)
		}
	}
	return cfg
}

// RenderChatTemplate renders the tokenizer's chat template (Jinja) for the
// given conversation and returns the resulting prompt string, without
// tokenizing it.
func (t *Tokenizer) RenderChatTemplate(messages []Message, opts ...ChatTemplateOption) (string, error) {
	if strings.TrimSpace(t.chatTemplate) == "" {
		return "", errors.New("goformer: tokenizer has no chat template")
	}
	cfg := resolveChatTemplateConfig(opts)
	tpl, err := parseChatTemplate(t.chatTemplate)
	if err != nil {
		return "", fmt.Errorf("goformer: parse chat template: %w", err)
	}
	ctx := newEvalContext(t, messages, cfg)
	return tpl.render(ctx)
}

// ApplyChatTemplate renders the chat template and tokenizes it, returning the
// token IDs of the prompt. Unlike Encode, no extra special tokens are added
// after tokenization (the template itself contains them), matching
// tokenizer.apply_chat_template(..., tokenize=True) in transformers.
func (t *Tokenizer) ApplyChatTemplate(messages []Message, opts ...ChatTemplateOption) ([]int, error) {
	rendered, err := t.RenderChatTemplate(messages, opts...)
	if err != nil {
		return nil, err
	}
	return t.encode(rendered, false), nil
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

func (t *templateAST) render(ctx *evalContext) (string, error) {
	var sb strings.Builder
	if err := renderNodes(&sb, ctx, t.nodes); err != nil {
		return "", err
	}
	return sb.String(), nil
}

func bindLoopVars(scope map[string]any, vars []string, item any) error {
	if len(vars) == 1 {
		scope[vars[0]] = item
		return nil
	}
	parts, err := toAnySlice(item)
	if err != nil || len(parts) != len(vars) {
		return fmt.Errorf("cannot unpack loop item %v into %d variables", item, len(vars))
	}
	for j, nm := range vars {
		scope[nm] = parts[j]
	}
	return nil
}

func renderNodes(sb *strings.Builder, ctx *evalContext, nodes []tmplNode) error {
	for _, n := range nodes {
		switch x := n.(type) {
		case *textNode:
			sb.WriteString(x.text)
		case *outputNode:
			v, err := x.expr.eval(ctx)
			if err != nil {
				return err
			}
			sb.WriteString(toOutputString(v))
		case *ifNode:
			done := false
			for _, br := range x.branches {
				c, err := br.cond.eval(ctx)
				if err != nil {
					return err
				}
				if truthy(c) {
					if err := renderNodes(sb, ctx, br.body); err != nil {
						return err
					}
					done = true
					break
				}
			}
			if !done {
				if err := renderNodes(sb, ctx, x.elseBody); err != nil {
					return err
				}
			}
		case *forNode:
			iv, err := x.iter.eval(ctx)
			if err != nil {
				return err
			}
			items, err := toAnySlice(iv)
			if err != nil {
				return err
			}
			if x.cond != nil {
				filtered := make([]any, 0, len(items))
				fscope := map[string]any{}
				ctx.push(fscope)
				for _, item := range items {
					if err := bindLoopVars(fscope, x.varNames, item); err != nil {
						ctx.pop()
						return err
					}
					keep, err := x.cond.eval(ctx)
					if err != nil {
						ctx.pop()
						return err
					}
					if truthy(keep) {
						filtered = append(filtered, item)
					}
				}
				ctx.pop()
				items = filtered
			}
			if len(items) == 0 {
				if err := renderNodes(sb, ctx, x.elseBody); err != nil {
					return err
				}
				continue
			}
			scope := map[string]any{}
			ctx.push(scope)
			for i, item := range items {
				if err := bindLoopVars(scope, x.varNames, item); err != nil {
					ctx.pop()
					return err
				}
				scope["loop"] = loopInfo{index0: i, length: len(items)}
				if err := renderNodes(sb, ctx, x.body); err != nil {
					ctx.pop()
					return err
				}
			}
			ctx.pop()
		case *setNode:
			v, err := x.value.eval(ctx)
			if err != nil {
				return err
			}
			if x.attr != "" {
				base := ctx.get(x.name)
				ns, ok := base.(*namespaceObj)
				if !ok {
					return fmt.Errorf("cannot set attribute %q on %s (only namespace objects are supported)", x.attr, x.name)
				}
				ns.fields[x.attr] = v
			} else {
				ctx.set(x.name, v)
			}
		case *macroNode:
			ctx.set(x.name, &macroValue{name: x.name, params: x.params, body: x.body})
		}
	}
	return nil
}
