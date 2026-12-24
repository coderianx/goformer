package goformer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

func (e *filterExpr) eval(ctx *evalContext) (any, error) {
	base, err := e.base.eval(ctx)
	if err != nil {
		return nil, err
	}
	args, kwargs, err := evalArgs(ctx, e.args)
	if err != nil {
		return nil, err
	}
	return applyFilter(e.name, base, args, kwargs)
}

func applyFilter(name string, v any, args []any, kwargs map[string]any) (any, error) {
	switch name {
	case "trim":
		s := toOutputString(v)
		if len(args) > 0 && args[0] != nil {
			return strings.Trim(s, toOutputString(args[0])), nil
		}
		return strings.TrimSpace(s), nil
	case "length", "count":
		switch x := v.(type) {
		case string:
			return int64(utf8.RuneCountInString(x)), nil
		case []any:
			return int64(len(x)), nil
		case map[string]any:
			return int64(len(x)), nil
		case *namespaceObj:
			return int64(len(x.fields)), nil
		case undefinedValue:
			return int64(0), nil
		default:
			return nil, fmt.Errorf("length filter: value of type %T has no length", v)
		}
	case "tojson":
		indent := 0
		if iv, ok := kwargs["indent"]; ok {
			n, err := toIntIndex(iv)
			if err != nil {
				return nil, err
			}
			indent = n
		}
		return toJSON(v, indent)
	case "string":
		return toOutputString(v), nil
	case "int":
		switch x := v.(type) {
		case int64:
			return x, nil
		case int:
			return int64(x), nil
		case float64:
			return int64(x), nil
		case bool:
			if x {
				return int64(1), nil
			}
			return int64(0), nil
		case string:
			n, err := strconv.ParseInt(strings.TrimSpace(x), 10, 64)
			if err != nil {
				if f, ferr := strconv.ParseFloat(strings.TrimSpace(x), 64); ferr == nil {
					return int64(f), nil
				}
				return int64(0), nil
			}
			return n, nil
		}
		return nil, fmt.Errorf("int filter: cannot convert %v", v)
	case "float":
		if f, _, ok := toNumber(v); ok {
			return f, nil
		}
		if s, ok := v.(string); ok {
			f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
			if err != nil {
				return float64(0), nil
			}
			return f, nil
		}
		return nil, fmt.Errorf("float filter: cannot convert %v", v)
	case "lower":
		return strings.ToLower(toOutputString(v)), nil
	case "upper":
		return strings.ToUpper(toOutputString(v)), nil
	case "title":
		return titleCase(toOutputString(v)), nil
	case "capitalize":
		s := toOutputString(v)
		if s == "" {
			return "", nil
		}
		r, sz := utf8.DecodeRuneInString(s)
		return string(unicode.ToUpper(r)) + strings.ToLower(s[sz:]), nil
	case "replace":
		s := toOutputString(v)
		old := toOutputString(argOrNil(args, 0))
		nw := toOutputString(argOrNil(args, 1))
		if len(args) > 2 {
			cnt, err := toIntIndex(args[2])
			if err != nil {
				return nil, err
			}
			return strings.Replace(s, old, nw, cnt), nil
		}
		return strings.ReplaceAll(s, old, nw), nil
	case "join":
		sep := ""
		if len(args) > 0 && args[0] != nil {
			sep = toOutputString(args[0])
		}
		items, err := toAnySlice(v)
		if err != nil {
			return nil, fmt.Errorf("join filter: %w", err)
		}
		parts := make([]string, len(items))
		for i, it := range items {
			parts[i] = toOutputString(it)
		}
		return strings.Join(parts, sep), nil
	case "default", "d":
		useFalsy := false
		if len(args) > 1 {
			useFalsy = truthy(args[1])
		}
		if isUndefined(v) || (useFalsy && !truthy(v)) {
			if len(args) > 0 {
				return args[0], nil
			}
			return "", nil
		}
		return v, nil
	case "list":
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		return items, nil
	case "selectattr", "rejectattr":
		if len(args) < 1 {
			return nil, fmt.Errorf("%s filter requires an attribute name", name)
		}
		attrName := toOutputString(args[0])
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		out := make([]any, 0, len(items))
		for _, it := range items {
			av, aerr := attrGet(it, attrName)
			if aerr != nil {
				av = undefinedValue{name: attrName}
			}
			var keep bool
			if len(args) >= 2 {
				keep, err = evalTestName(toOutputString(args[1]), av, args[2:])
				if err != nil {
					return nil, err
				}
			} else {
				keep = truthy(av)
			}
			if name == "rejectattr" {
				keep = !keep
			}
			if keep {
				out = append(out, it)
			}
		}
		return out, nil
	case "first":
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return undefinedValue{name: "first"}, nil
		}
		return items[0], nil
	case "unique":
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		caseSensitive := true
		if cs, ok := kwargs["case_sensitive"]; ok {
			caseSensitive = truthy(cs)
		}
		var out []any
		for _, it := range items {
			dup := false
			for _, prev := range out {
				if filterValuesEqual(prev, it, caseSensitive) {
					dup = true
					break
				}
			}
			if !dup {
				out = append(out, it)
			}
		}
		return out, nil
	case "sort":
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		caseSensitive := false
		if cs, ok := kwargs["case_sensitive"]; ok {
			caseSensitive = truthy(cs)
		}
		reverse := false
		if rv, ok := kwargs["reverse"]; ok {
			reverse = truthy(rv)
		}
		out := append([]any(nil), items...)
		sort.SliceStable(out, func(i, j int) bool {
			less := filterLess(out[i], out[j], caseSensitive)
			if reverse {
				return filterLess(out[j], out[i], caseSensitive)
			}
			return less
		})
		return out, nil
	case "last":
		items, err := toAnySlice(v)
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return undefinedValue{name: "last"}, nil
		}
		return items[len(items)-1], nil
	case "escape", "e":
		s := toOutputString(v)
		r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", "'", "&#39;", `"`, "&#34;")
		return r.Replace(s), nil
	case "safe":
		return v, nil
	default:
		return nil, fmt.Errorf("unsupported filter %q", name)
	}
}

func filterValuesEqual(a, b any, caseSensitive bool) bool {
	if !caseSensitive {
		as, aok := a.(string)
		bs, bok := b.(string)
		if aok && bok {
			return strings.EqualFold(as, bs)
		}
	}
	return valuesEqual(a, b)
}

func filterLess(a, b any, caseSensitive bool) bool {
	if af, _, aok := toNumber(a); aok {
		if bf, _, bok := toNumber(b); bok {
			return af < bf
		}
	}
	as, aok := a.(string)
	bs, bok := b.(string)
	if aok && bok {
		if !caseSensitive {
			as, bs = strings.ToLower(as), strings.ToLower(bs)
		}
		return as < bs
	}
	return toOutputString(a) < toOutputString(b)
}

func toJSON(v any, indent int) (string, error) {
	// Convert undefined to nil and normalize Go types for encoding/json.
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if indent > 0 {
		enc.SetIndent("", strings.Repeat(" ", indent))
	}
	if err := enc.Encode(normalizeJSONValue(v)); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}

func normalizeJSONValue(v any) any {
	switch x := v.(type) {
	case undefinedValue:
		return nil
	case []any:
		out := make([]any, len(x))
		for i, it := range x {
			out[i] = normalizeJSONValue(it)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = normalizeJSONValue(val)
		}
		return out
	case *namespaceObj:
		out := make(map[string]any, len(x.fields))
		for k, val := range x.fields {
			out[k] = normalizeJSONValue(val)
		}
		return out
	case int:
		return int64(x)
	}
	return v
}

func toAnySlice(v any) ([]any, error) {
	switch x := v.(type) {
	case []any:
		return x, nil
	case string:
		runes := []rune(x)
		out := make([]any, len(runes))
		for i, r := range runes {
			out[i] = string(r)
		}
		return out, nil
	case map[string]any:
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
	case undefinedValue:
		return nil, fmt.Errorf("%s is undefined", x.name)
	case nil:
		return nil, fmt.Errorf("cannot iterate over none")
	default:
		return nil, fmt.Errorf("value of type %T is not iterable", v)
	}
}
