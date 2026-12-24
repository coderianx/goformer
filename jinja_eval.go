package goformer

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

type undefinedValue struct{ name string }

type boundMethod struct {
	recv any
	name string
}

type builtinFunc func(args []any, kwargs map[string]any) (any, error)

type namespaceObj struct {
	fields map[string]any
}

type loopInfo struct {
	index0 int
	length int
}

type evalContext struct {
	scopes []map[string]any
	tok    *Tokenizer
	now    time.Time
}

func newEvalContext(tok *Tokenizer, messages []Message, cfg chatTemplateConfig) *evalContext {
	msgVals := make([]any, 0, len(messages))
	for _, m := range messages {
		mm := map[string]any{
			"role":    m.Role,
			"content": m.Content,
		}
		if m.Name != "" {
			mm["name"] = m.Name
		}
		msgVals = append(msgVals, mm)
	}
	root := map[string]any{
		"messages":              msgVals,
		"add_generation_prompt": cfg.addGenerationPrompt,
		"bos_token":             tok.bosToken,
		"eos_token":             tok.eosToken,
	}
	for k, v := range cfg.vars {
		root[k] = v
	}
	return &evalContext{
		scopes: []map[string]any{root},
		tok:    tok,
		now:    time.Now(),
	}
}

func (c *evalContext) get(name string) any {
	for i := len(c.scopes) - 1; i >= 0; i-- {
		if v, ok := c.scopes[i][name]; ok {
			return v
		}
	}
	return undefinedValue{name: name}
}

func (c *evalContext) set(name string, v any) {
	c.scopes[len(c.scopes)-1][name] = v
}

func (c *evalContext) push(scope map[string]any) { c.scopes = append(c.scopes, scope) }
func (c *evalContext) pop()                      { c.scopes = c.scopes[:len(c.scopes)-1] }

func isUndefined(v any) bool {
	_, ok := v.(undefinedValue)
	return ok
}

func truthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case undefinedValue:
		return false
	case bool:
		return x
	case int:
		return x != 0
	case int64:
		return x != 0
	case float64:
		return x != 0 && !math.IsNaN(x)
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	case *namespaceObj:
		return true
	default:
		return true
	}
}

func toOutputString(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case undefinedValue:
		return ""
	case string:
		return x
	case bool:
		if x {
			return "True"
		}
		return "False"
	case int:
		return strconv.Itoa(x)
	case int64:
		return strconv.FormatInt(x, 10)
	case float64:
		if x == math.Trunc(x) && !math.IsInf(x, 0) && !math.IsNaN(x) {
			return strconv.FormatFloat(x, 'f', 1, 64)
		}
		return strconv.FormatFloat(x, 'g', -1, 64)
	case []any:
		parts := make([]string, len(x))
		for i, it := range x {
			parts[i] = toOutputString(it)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case map[string]any:
		return fmt.Sprint(x)
	default:
		return fmt.Sprint(v)
	}
}

func toNumber(v any) (float64, bool, bool) {
	// returns (value, isInt, ok)
	switch x := v.(type) {
	case int:
		return float64(x), true, true
	case int64:
		return float64(x), true, true
	case float64:
		return x, false, true
	case bool:
		return 0, false, false
	}
	return 0, false, false
}

func toIntIndex(v any) (int, error) {
	switch x := v.(type) {
	case int:
		return x, nil
	case int64:
		return int(x), nil
	case float64:
		if x == math.Trunc(x) {
			return int(x), nil
		}
	}
	return 0, fmt.Errorf("expected integer index, got %v", v)
}

func valuesEqual(a, b any) bool {
	if isUndefined(a) || isUndefined(b) {
		return false
	}
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	af, aInt, aNum := toNumber(a)
	bf, bInt, bNum := toNumber(b)
	if aNum && bNum {
		if aInt && bInt {
			return af == bf
		}
		return af == bf
	}
	if as, ok := a.(string); ok {
		bs, ok2 := b.(string)
		return ok2 && as == bs
	}
	if ab, ok := a.(bool); ok {
		bb, ok2 := b.(bool)
		return ok2 && ab == bb
	}
	return reflect.DeepEqual(a, b)
}

func (e *attrExpr) eval(ctx *evalContext) (any, error) {
	base, err := e.base.eval(ctx)
	if err != nil {
		return nil, err
	}
	return attrGet(base, e.name)
}

func attrGet(base any, name string) (any, error) {
	switch x := base.(type) {
	case map[string]any:
		if v, ok := x[name]; ok {
			return v, nil
		}
		switch name {
		case "keys", "values", "items", "get":
			return &boundMethod{recv: x, name: name}, nil
		}
		return undefinedValue{name: name}, nil
	case *namespaceObj:
		if v, ok := x.fields[name]; ok {
			return v, nil
		}
		return undefinedValue{name: name}, nil
	case loopInfo:
		switch name {
		case "index0":
			return int64(x.index0), nil
		case "index":
			return int64(x.index0 + 1), nil
		case "first":
			return x.index0 == 0, nil
		case "last":
			return x.index0 == x.length-1, nil
		case "length":
			return int64(x.length), nil
		case "revindex":
			return int64(x.length - x.index0), nil
		case "revindex0":
			return int64(x.length - x.index0 - 1), nil
		}
		return undefinedValue{name: name}, nil
	case string:
		if isStringMethod(name) {
			return &boundMethod{recv: x, name: name}, nil
		}
		return undefinedValue{name: name}, nil
	case []any:
		if name == "count" || name == "index" {
			return &boundMethod{recv: x, name: name}, nil
		}
		return undefinedValue{name: name}, nil
	case undefinedValue:
		return nil, fmt.Errorf("%s is undefined", x.name)
	case nil:
		return nil, fmt.Errorf("cannot access attribute %q of none", name)
	default:
		return nil, fmt.Errorf("value of type %T has no attribute %q", base, name)
	}
}

func (e *indexExpr) eval(ctx *evalContext) (any, error) {
	base, err := e.base.eval(ctx)
	if err != nil {
		return nil, err
	}
	idx, err := e.index.eval(ctx)
	if err != nil {
		return nil, err
	}
	switch x := base.(type) {
	case map[string]any:
		key, ok := idx.(string)
		if !ok {
			return nil, fmt.Errorf("map index must be a string, got %v", idx)
		}
		if v, ok := x[key]; ok {
			return v, nil
		}
		return undefinedValue{name: key}, nil
	case []any:
		i, err := toIntIndex(idx)
		if err != nil {
			return nil, err
		}
		if i < 0 {
			i += len(x)
		}
		if i < 0 || i >= len(x) {
			return nil, fmt.Errorf("list index %d out of range", i)
		}
		return x[i], nil
	case string:
		i, err := toIntIndex(idx)
		if err != nil {
			return nil, err
		}
		runes := []rune(x)
		if i < 0 {
			i += len(runes)
		}
		if i < 0 || i >= len(runes) {
			return nil, fmt.Errorf("string index %d out of range", i)
		}
		return string(runes[i]), nil
	case undefinedValue:
		return nil, fmt.Errorf("%s is undefined", x.name)
	default:
		return nil, fmt.Errorf("value of type %T is not subscriptable", base)
	}
}

func sliceBounds(n int, start, end, step any, hasStart, hasEnd, hasStep bool) (int, int, int, error) {
	st := 1
	if hasStep {
		v, err := toIntIndex(step)
		if err != nil {
			return 0, 0, 0, err
		}
		if v == 0 {
			return 0, 0, 0, fmt.Errorf("slice step cannot be zero")
		}
		st = v
	}
	clamp := func(v, lo, hi int) int {
		if v < lo {
			return lo
		}
		if v > hi {
			return hi
		}
		return v
	}
	var s, e int
	if st > 0 {
		s, e = 0, n
		if hasStart {
			v, err := toIntIndex(start)
			if err != nil {
				return 0, 0, 0, err
			}
			if v < 0 {
				v += n
			}
			s = clamp(v, 0, n)
		}
		if hasEnd {
			v, err := toIntIndex(end)
			if err != nil {
				return 0, 0, 0, err
			}
			if v < 0 {
				v += n
			}
			e = clamp(v, 0, n)
		}
	} else {
		s, e = n-1, -1
		if hasStart {
			v, err := toIntIndex(start)
			if err != nil {
				return 0, 0, 0, err
			}
			if v < 0 {
				v += n
			}
			s = clamp(v, -1, n-1)
		}
		if hasEnd {
			v, err := toIntIndex(end)
			if err != nil {
				return 0, 0, 0, err
			}
			if v < 0 {
				v += n
			}
			e = clamp(v, -1, n-1)
		}
	}
	return s, e, st, nil
}

func (e *sliceExpr) eval(ctx *evalContext) (any, error) {
	base, err := e.base.eval(ctx)
	if err != nil {
		return nil, err
	}
	var sv, ev, stv any
	hasStart := e.start != nil
	hasEnd := e.end != nil
	hasStep := e.step != nil
	if hasStart {
		if sv, err = e.start.eval(ctx); err != nil {
			return nil, err
		}
	}
	if hasEnd {
		if ev, err = e.end.eval(ctx); err != nil {
			return nil, err
		}
	}
	if hasStep {
		if stv, err = e.step.eval(ctx); err != nil {
			return nil, err
		}
	}
	switch x := base.(type) {
	case []any:
		s, en, st, err := sliceBounds(len(x), sv, ev, stv, hasStart, hasEnd, hasStep)
		if err != nil {
			return nil, err
		}
		var out []any
		if st > 0 {
			for i := s; i < en; i += st {
				out = append(out, x[i])
			}
		} else {
			for i := s; i > en; i += st {
				out = append(out, x[i])
			}
		}
		return out, nil
	case string:
		runes := []rune(x)
		s, en, st, err := sliceBounds(len(runes), sv, ev, stv, hasStart, hasEnd, hasStep)
		if err != nil {
			return nil, err
		}
		var sb strings.Builder
		if st > 0 {
			for i := s; i < en; i += st {
				sb.WriteRune(runes[i])
			}
		} else {
			for i := s; i > en; i += st {
				sb.WriteRune(runes[i])
			}
		}
		return sb.String(), nil
	case undefinedValue:
		return nil, fmt.Errorf("%s is undefined", x.name)
	default:
		return nil, fmt.Errorf("value of type %T is not sliceable", base)
	}
}

func evalArgs(ctx *evalContext, args []callArg) ([]any, map[string]any, error) {
	var pos []any
	kw := map[string]any{}
	for _, a := range args {
		v, err := a.val.eval(ctx)
		if err != nil {
			return nil, nil, err
		}
		if a.name == "" {
			pos = append(pos, v)
		} else {
			kw[a.name] = v
		}
	}
	return pos, kw, nil
}

func (e *callExpr) eval(ctx *evalContext) (any, error) {
	callee, err := e.callee.eval(ctx)
	if err != nil {
		return nil, err
	}
	args, kwargs, err := evalArgs(ctx, e.args)
	if err != nil {
		return nil, err
	}
	switch fn := callee.(type) {
	case builtinFunc:
		return fn(args, kwargs)
	case *boundMethod:
		return callMethod(fn.recv, fn.name, args, kwargs)
	case *macroValue:
		return fn.call(ctx, args, kwargs)
	default:
		return nil, fmt.Errorf("value %v is not callable", callee)
	}
}

func (m *macroValue) call(ctx *evalContext, args []any, kwargs map[string]any) (any, error) {
	scope := make(map[string]any, len(m.params))
	for i, name := range m.params {
		switch {
		case i < len(args):
			scope[name] = args[i]
		case kwargs != nil && kwargs[name] != nil:
			scope[name] = kwargs[name]
		default:
			scope[name] = undefinedValue{name: name}
		}
	}
	ctx.push(scope)
	defer ctx.pop()
	var sb strings.Builder
	if err := renderNodes(&sb, ctx, m.body); err != nil {
		return nil, err
	}
	return sb.String(), nil
}

func callBuiltinVar(ctx *evalContext, name string) (any, bool) {
	switch name {
	case "raise_exception":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			msg := "chat template error"
			if len(args) > 0 {
				msg = toOutputString(args[0])
			}
			return nil, errors.New(msg)
		}), true
	case "strftime_now":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			if len(args) < 1 {
				return nil, fmt.Errorf("strftime_now requires a format argument")
			}
			return strftime(ctx.now, toOutputString(args[0])), nil
		}), true
	case "namespace":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			ns := &namespaceObj{fields: map[string]any{}}
			for k, v := range kwargs {
				ns.fields[k] = v
			}
			return ns, nil
		}), true
	case "range":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			var start, stop, step int64 = 0, 0, 1
			var err error
			switch len(args) {
			case 1:
				stop, err = toInt64(args[0])
			case 2:
				start, err = toInt64(args[0])
				if err == nil {
					stop, err = toInt64(args[1])
				}
			case 3:
				start, err = toInt64(args[0])
				if err == nil {
					stop, err = toInt64(args[1])
				}
				if err == nil {
					step, err = toInt64(args[2])
				}
			default:
				return nil, fmt.Errorf("range expects 1 to 3 arguments")
			}
			if err != nil {
				return nil, err
			}
			if step == 0 {
				return nil, fmt.Errorf("range step cannot be zero")
			}
			var out []any
			if step > 0 {
				for i := start; i < stop; i += step {
					out = append(out, i)
				}
			} else {
				for i := start; i > stop; i += step {
					out = append(out, i)
				}
			}
			return out, nil
		}), true
	case "dict":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			m := map[string]any{}
			for k, v := range kwargs {
				m[k] = v
			}
			return m, nil
		}), true
	case "cycler":
		return builtinFunc(func(args []any, kwargs map[string]any) (any, error) {
			return nil, fmt.Errorf("cycler is not supported in chat templates")
		}), true
	}
	return nil, false
}

func toInt64(v any) (int64, error) {
	switch x := v.(type) {
	case int:
		return int64(x), nil
	case int64:
		return x, nil
	case float64:
		if x == math.Trunc(x) {
			return int64(x), nil
		}
	}
	return 0, fmt.Errorf("expected integer, got %v", v)
}

func callMethod(recv any, name string, args []any, kwargs map[string]any) (any, error) {
	switch x := recv.(type) {
	case string:
		return callStringMethod(x, name, args)
	case []any:
		switch name {
		case "count":
			cnt := 0
			target := argOrNil(args, 0)
			for _, it := range x {
				if valuesEqual(it, target) {
					cnt++
				}
			}
			return int64(cnt), nil
		case "index":
			target := argOrNil(args, 0)
			for i, it := range x {
				if valuesEqual(it, target) {
					return int64(i), nil
				}
			}
			return nil, fmt.Errorf("item not in list")
		}
	case map[string]any:
		switch name {
		case "keys":
			ks := make([]string, 0, len(x))
			for k := range x {
				ks = append(ks, k)
			}
			sort.Strings(ks)
			out := make([]any, len(ks))
			for i, k := range ks {
				out[i] = k
			}
			return out, nil
		case "values":
			ks := make([]string, 0, len(x))
			for k := range x {
				ks = append(ks, k)
			}
			sort.Strings(ks)
			out := make([]any, len(ks))
			for i, k := range ks {
				out[i] = x[k]
			}
			return out, nil
		case "items":
			ks := make([]string, 0, len(x))
			for k := range x {
				ks = append(ks, k)
			}
			sort.Strings(ks)
			out := make([]any, len(ks))
			for i, k := range ks {
				out[i] = []any{k, x[k]}
			}
			return out, nil
		case "get":
			key := toOutputString(argOrNil(args, 0))
			if v, ok := x[key]; ok {
				return v, nil
			}
			if len(args) > 1 {
				return args[1], nil
			}
			return nil, nil
		}
	}
	return nil, fmt.Errorf("value of type %T has no method %q", recv, name)
}

// titleCase mirrors Python's str.title(): the first letter of each word is
// uppercased and the remaining letters are lowercased.
func titleCase(s string) string {
	var sb strings.Builder
	sb.Grow(len(s))
	inWord := false
	for _, r := range s {
		if unicode.IsLetter(r) {
			if inWord {
				sb.WriteRune(unicode.ToLower(r))
			} else {
				sb.WriteRune(unicode.ToUpper(r))
			}
			inWord = true
		} else {
			sb.WriteRune(r)
			inWord = false
		}
	}
	return sb.String()
}

func argOrNil(args []any, i int) any {
	if i < len(args) {
		return args[i]
	}
	return nil
}

func isStringMethod(name string) bool {
	switch name {
	case "strip", "lstrip", "rstrip", "split", "startswith", "endswith", "replace", "lower", "upper", "title", "capitalize":
		return true
	}
	return false
}

func callStringMethod(s, name string, args []any) (any, error) {
	strArg := func(i int) (string, bool) {
		if i < len(args) {
			return toOutputString(args[i]), true
		}
		return "", false
	}
	switch name {
	case "strip":
		if chars, ok := strArg(0); ok {
			return strings.Trim(s, chars), nil
		}
		return strings.TrimSpace(s), nil
	case "lstrip":
		if chars, ok := strArg(0); ok {
			return strings.TrimLeft(s, chars), nil
		}
		return strings.TrimLeftFunc(s, unicode.IsSpace), nil
	case "rstrip":
		if chars, ok := strArg(0); ok {
			return strings.TrimRight(s, chars), nil
		}
		return strings.TrimRightFunc(s, unicode.IsSpace), nil
	case "split":
		sep, hasSep := strArg(0)
		maxSplit := -1
		if len(args) > 1 {
			ms, err := toIntIndex(args[1])
			if err != nil {
				return nil, err
			}
			maxSplit = ms
		}
		var parts []string
		if !hasSep || args[0] == nil {
			parts = strings.Fields(s)
			if maxSplit >= 0 && len(parts) > maxSplit+1 {
				parts = append(parts[:maxSplit], strings.Join(parts[maxSplit:], " "))
			}
		} else if maxSplit >= 0 {
			parts = strings.SplitN(s, sep, maxSplit+1)
		} else {
			parts = strings.Split(s, sep)
		}
		out := make([]any, len(parts))
		for i, p := range parts {
			out[i] = p
		}
		return out, nil
	case "startswith":
		prefix, _ := strArg(0)
		return strings.HasPrefix(s, prefix), nil
	case "endswith":
		suffix, _ := strArg(0)
		return strings.HasSuffix(s, suffix), nil
	case "replace":
		old, _ := strArg(0)
		nw, _ := strArg(1)
		if len(args) > 2 {
			cnt, err := toIntIndex(args[2])
			if err != nil {
				return nil, err
			}
			return strings.Replace(s, old, nw, cnt), nil
		}
		return strings.ReplaceAll(s, old, nw), nil
	case "lower":
		return strings.ToLower(s), nil
	case "upper":
		return strings.ToUpper(s), nil
	case "title":
		return titleCase(s), nil
	case "capitalize":
		if s == "" {
			return "", nil
		}
		r, sz := utf8.DecodeRuneInString(s)
		return string(unicode.ToUpper(r)) + strings.ToLower(s[sz:]), nil
	case "join":
		// Not a string method in Python; only available as a filter.
		return nil, fmt.Errorf("string has no method %q", name)
	}
	return nil, fmt.Errorf("string has no method %q", name)
}

func (e *condExpr) eval(ctx *evalContext) (any, error) {
	c, err := e.cond.eval(ctx)
	if err != nil {
		return nil, err
	}
	if truthy(c) {
		return e.then.eval(ctx)
	}
	return e.els.eval(ctx)
}

func (e *listExpr) eval(ctx *evalContext) (any, error) {
	out := make([]any, len(e.items))
	for i, it := range e.items {
		v, err := it.eval(ctx)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (e *dictExpr) eval(ctx *evalContext) (any, error) {
	m := make(map[string]any, len(e.keys))
	for i := range e.keys {
		k, err := e.keys[i].eval(ctx)
		if err != nil {
			return nil, err
		}
		v, err := e.vals[i].eval(ctx)
		if err != nil {
			return nil, err
		}
		m[toOutputString(k)] = v
	}
	return m, nil
}
