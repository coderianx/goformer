package goformer

import (
	"fmt"
	"math"
	"strings"
)

func (e *unaryExpr) eval(ctx *evalContext) (any, error) {
	x, err := e.x.eval(ctx)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "not":
		return !truthy(x), nil
	case "-":
		switch n := x.(type) {
		case int64:
			return -n, nil
		case int:
			return -int64(n), nil
		case float64:
			return -n, nil
		}
		return nil, fmt.Errorf("unary - applied to %v", x)
	}
	return nil, fmt.Errorf("unknown unary operator %q", e.op)
}

// evalTestName evaluates a named Jinja test (and optional arguments). It is
// used by the selectattr/rejectattr filters as well as the "is" operator.
func evalTestName(name string, v any, args []any) (bool, error) {
	switch name {
	case "equalto", "eq", "==":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return valuesEqual(v, args[0]), nil
	case "ne", "!=":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return !valuesEqual(v, args[0]), nil
	case "in":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return testIn(v, args[0])
	case "greaterthan", "gt", ">":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return compareOrdered(v, args[0], ">")
	case "lessthan", "lt", "<":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return compareOrdered(v, args[0], "<")
	case "sameas", "same":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", name)
		}
		return valuesEqual(v, args[0]), nil
	}
	t := &testExpr{name: name}
	return evalTest(t, v, args)
}

func testIn(v, container any) (bool, error) {
	switch c := container.(type) {
	case string:
		s, ok := v.(string)
		if !ok {
			return false, nil
		}
		return strings.Contains(c, s), nil
	case []any:
		for _, it := range c {
			if valuesEqual(it, v) {
				return true, nil
			}
		}
		return false, nil
	case map[string]any:
		k, ok := v.(string)
		if !ok {
			return false, nil
		}
		_, ok = c[k]
		return ok, nil
	default:
		return false, nil
	}
}

func compareOrdered(a, b any, op string) (bool, error) {
	af, _, aNum := toNumber(a)
	bf, _, bNum := toNumber(b)
	if aNum && bNum {
		if op == ">" {
			return af > bf, nil
		}
		return af < bf, nil
	}
	as, aok := a.(string)
	bs, bok := b.(string)
	if aok && bok {
		if op == ">" {
			return as > bs, nil
		}
		return as < bs, nil
	}
	return false, fmt.Errorf("cannot compare %v %s %v", a, op, b)
}

func evalTest(t *testExpr, v any, args []any) (bool, error) {
	var res bool
	switch t.name {
	case "sameas", "same":
		if len(args) < 1 {
			return false, fmt.Errorf("test %q requires an argument", t.name)
		}
		res = valuesEqual(v, args[0])
	case "defined":
		res = !isUndefined(v)
	case "undefined":
		res = isUndefined(v)
	case "none":
		res = v == nil
	case "string":
		_, res = v.(string)
	case "mapping":
		switch v.(type) {
		case map[string]any, *namespaceObj:
			res = true
		}
	case "iterable":
		switch v.(type) {
		case string, []any, map[string]any:
			res = true
		}
	case "sequence":
		switch v.(type) {
		case string, []any:
			res = true
		}
	case "number":
		switch v.(type) {
		case int, int64, float64:
			res = true
		}
	case "integer":
		switch v.(type) {
		case int, int64:
			res = true
		}
	case "float":
		_, res = v.(float64)
	case "boolean":
		_, res = v.(bool)
	case "true":
		b, ok := v.(bool)
		res = ok && b
	case "false":
		b, ok := v.(bool)
		res = ok && !b
	case "even":
		n, err := toInt64(v)
		if err != nil {
			return false, err
		}
		res = n%2 == 0
	case "odd":
		n, err := toInt64(v)
		if err != nil {
			return false, err
		}
		res = n%2 != 0
	default:
		return false, fmt.Errorf("unsupported test %q", t.name)
	}
	if t.negate {
		return !res, nil
	}
	return res, nil
}

func (e *testExpr) eval(ctx *evalContext) (any, error) {
	v, err := e.x.eval(ctx)
	if err != nil {
		return nil, err
	}
	args, _, err := evalArgs(ctx, e.args)
	if err != nil {
		return nil, err
	}
	return evalTest(e, v, args)
}

func (e *binaryExpr) eval(ctx *evalContext) (any, error) {
	switch e.op {
	case "and":
		l, err := e.l.eval(ctx)
		if err != nil {
			return nil, err
		}
		if !truthy(l) {
			return l, nil
		}
		return e.r.eval(ctx)
	case "or":
		l, err := e.l.eval(ctx)
		if err != nil {
			return nil, err
		}
		if truthy(l) {
			return l, nil
		}
		return e.r.eval(ctx)
	}
	l, err := e.l.eval(ctx)
	if err != nil {
		return nil, err
	}
	r, err := e.r.eval(ctx)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "==":
		return valuesEqual(l, r), nil
	case "!=":
		return !valuesEqual(l, r), nil
	case "in", "not in":
		var found bool
		switch rx := r.(type) {
		case string:
			ls, ok := l.(string)
			if !ok {
				return nil, fmt.Errorf("'in <string>' requires string as left operand")
			}
			found = strings.Contains(rx, ls)
		case []any:
			for _, it := range rx {
				if valuesEqual(it, l) {
					found = true
					break
				}
			}
		case map[string]any:
			key, ok := l.(string)
			if !ok {
				return nil, fmt.Errorf("'in <map>' requires string as left operand")
			}
			_, found = rx[key]
		case undefinedValue, nil:
			// Jinja treats membership tests against undefined values as false
			// (templates such as Granite's guard optional "controls" this way).
			found = false
		default:
			return nil, fmt.Errorf("value of type %T is not a container", r)
		}
		if e.op == "not in" {
			found = !found
		}
		return found, nil
	case "<", ">", "<=", ">=":
		lf, _, lNum := toNumber(l)
		rf, _, rNum := toNumber(r)
		if lNum && rNum {
			switch e.op {
			case "<":
				return lf < rf, nil
			case ">":
				return lf > rf, nil
			case "<=":
				return lf <= rf, nil
			case ">=":
				return lf >= rf, nil
			}
		}
		ls, lok := l.(string)
		rs, rok := r.(string)
		if lok && rok {
			switch e.op {
			case "<":
				return ls < rs, nil
			case ">":
				return ls > rs, nil
			case "<=":
				return ls <= rs, nil
			case ">=":
				return ls >= rs, nil
			}
		}
		return nil, fmt.Errorf("cannot compare %v %s %v", l, e.op, r)
	case "~":
		return toOutputString(l) + toOutputString(r), nil
	case "+":
		if ls, ok := l.(string); ok {
			rs, ok2 := r.(string)
			if !ok2 {
				return nil, fmt.Errorf("cannot concatenate string and %T", r)
			}
			return ls + rs, nil
		}
		if ll, ok := l.([]any); ok {
			rl, ok2 := r.([]any)
			if !ok2 {
				return nil, fmt.Errorf("cannot concatenate list and %T", r)
			}
			out := make([]any, 0, len(ll)+len(rl))
			out = append(out, ll...)
			out = append(out, rl...)
			return out, nil
		}
		return arithmetic(e.op, l, r)
	case "-", "*", "/", "//", "%":
		return arithmetic(e.op, l, r)
	default:
		return nil, fmt.Errorf("unsupported operator %q", e.op)
	}
}

func arithmetic(op string, l, r any) (any, error) {
	lf, lInt, lNum := toNumber(l)
	rf, rInt, rNum := toNumber(r)
	if !lNum || !rNum {
		return nil, fmt.Errorf("operator %s requires numbers, got %T and %T", op, l, r)
	}
	bothInt := lInt && rInt
	switch op {
	case "+":
		if bothInt {
			return int64(lf) + int64(rf), nil
		}
		return lf + rf, nil
	case "-":
		if bothInt {
			return int64(lf) - int64(rf), nil
		}
		return lf - rf, nil
	case "*":
		if bothInt {
			return int64(lf) * int64(rf), nil
		}
		return lf * rf, nil
	case "/":
		if rf == 0 {
			return nil, fmt.Errorf("division by zero")
		}
		return lf / rf, nil
	case "//":
		if rf == 0 {
			return nil, fmt.Errorf("division by zero")
		}
		if bothInt {
			a, b := int64(lf), int64(rf)
			q := a / b
			if (a%b != 0) && ((a < 0) != (b < 0)) {
				q--
			}
			return q, nil
		}
		return math.Floor(lf / rf), nil
	case "%":
		if rf == 0 {
			return nil, fmt.Errorf("modulo by zero")
		}
		if bothInt {
			a, b := int64(lf), int64(rf)
			m := a % b
			if m != 0 && ((m < 0) != (b < 0)) {
				m += b
			}
			return m, nil
		}
		return math.Mod(lf, rf), nil
	}
	return nil, fmt.Errorf("unsupported operator %q", op)
}
