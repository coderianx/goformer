package goformer

import (
	"fmt"
	"strings"
	"unicode"
)

// template AST nodes

type tmplNode interface{}

type textNode struct{ text string }
type outputNode struct{ expr exprNode }

type ifBranch struct {
	cond exprNode
	body []tmplNode
}

type ifNode struct {
	branches []ifBranch
	elseBody []tmplNode
}

type forNode struct {
	varNames []string
	iter     exprNode
	cond     exprNode // optional loop filter: for x in seq if cond
	body     []tmplNode
	elseBody []tmplNode
}

type setNode struct {
	name  string
	attr  string // non-empty for namespace attribute assignment (ns.attr = ...)
	value exprNode
}

type macroNode struct {
	name   string
	params []string
	body   []tmplNode
}

type macroValue struct {
	name   string
	params []string
	body   []tmplNode
}

type templateAST struct {
	nodes []tmplNode
}

func firstKeyword(s string) (string, string) {
	s = strings.TrimSpace(s)
	for i, r := range s {
		if unicode.IsSpace(r) {
			return s[:i], strings.TrimSpace(s[i:])
		}
	}
	return s, ""
}

func parseChatTemplate(src string) (*templateAST, error) {
	// Jinja's default keep_trailing_newline=False strips a single trailing
	// newline from the template source.
	if strings.HasSuffix(src, "\r\n") {
		src = src[:len(src)-2]
	} else if strings.HasSuffix(src, "\n") {
		src = src[:len(src)-1]
	}
	toks, err := lexTemplate(src)
	if err != nil {
		return nil, err
	}
	p := &tmplParser{toks: toks}
	nodes, stop, err := p.parseBlock(nil)
	if err != nil {
		return nil, err
	}
	if stop != "" {
		return nil, fmt.Errorf("unexpected tag {%% %s %%}", stop)
	}
	return &templateAST{nodes: nodes}, nil
}

type tmplParser struct {
	toks []tmplToken
	pos  int
}

// parseBlock parses nodes until end of input or one of the stop keywords.
// On return with a stop keyword, p.pos points at the stop token.
func (p *tmplParser) parseBlock(stops []string) ([]tmplNode, string, error) {
	var nodes []tmplNode
	for p.pos < len(p.toks) {
		tok := p.toks[p.pos]
		switch tok.kind {
		case tmplText:
			nodes = append(nodes, &textNode{text: tok.text})
			p.pos++
		case tmplOutput:
			ex, err := parseExpression(tok.text)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %w", tok.line, err)
			}
			nodes = append(nodes, &outputNode{expr: ex})
			p.pos++
		case tmplStmt:
			stmt := strings.TrimSpace(tok.text)
			kw, _ := firstKeyword(stmt)
			for _, s := range stops {
				if kw == s {
					return nodes, stmt, nil
				}
			}
			switch kw {
			case "if":
				n, err := p.parseIf()
				if err != nil {
					return nil, "", err
				}
				nodes = append(nodes, n)
			case "for":
				n, err := p.parseFor()
				if err != nil {
					return nil, "", err
				}
				nodes = append(nodes, n)
			case "set":
				n, err := p.parseSet()
				if err != nil {
					return nil, "", err
				}
				nodes = append(nodes, n)
			case "macro":
				n, err := p.parseMacro(stmt)
				if err != nil {
					return nil, "", err
				}
				nodes = append(nodes, n)
			case "generation", "endgeneration":
				// Transformers assistant-span markers are transparent when
				// rendering a chat prompt.
				p.pos++
			default:
				return nil, "", fmt.Errorf("line %d: unsupported template tag {%% %s %%}", tok.line, stmt)
			}
		}
	}
	if len(stops) > 0 {
		return nil, "", fmt.Errorf("unexpected end of template (expected %s)", strings.Join(stops, " or "))
	}
	return nodes, "", nil
}

func (p *tmplParser) parseIf() (*ifNode, error) {
	line := p.toks[p.pos].line
	kw, rest := firstKeyword(p.toks[p.pos].text)
	if kw != "if" {
		return nil, fmt.Errorf("line %d: expected if", line)
	}
	cond, err := parseExpression(rest)
	if err != nil {
		return nil, fmt.Errorf("line %d: if condition: %w", line, err)
	}
	p.pos++
	node := &ifNode{}
	for {
		body, stop, err := p.parseBlock([]string{"elif", "else", "endif"})
		if err != nil {
			return nil, err
		}
		node.branches = append(node.branches, ifBranch{cond: cond, body: body})
		if stop == "" {
			return nil, fmt.Errorf("line %d: unclosed if block", line)
		}
		stopLine := p.toks[p.pos].line
		stopKw, stopRest := firstKeyword(stop)
		p.pos++
		switch stopKw {
		case "elif":
			cond, err = parseExpression(stopRest)
			if err != nil {
				return nil, fmt.Errorf("line %d: elif condition: %w", stopLine, err)
			}
		case "else":
			body, stop, err := p.parseBlock([]string{"endif"})
			if err != nil {
				return nil, err
			}
			if stop == "" {
				return nil, fmt.Errorf("line %d: unclosed if block (missing endif)", line)
			}
			p.pos++
			node.elseBody = body
			return node, nil
		case "endif":
			return node, nil
		}
	}
}

func (p *tmplParser) parseFor() (*forNode, error) {
	line := p.toks[p.pos].line
	kw, rest := firstKeyword(p.toks[p.pos].text)
	if kw != "for" {
		return nil, fmt.Errorf("line %d: expected for", line)
	}
	// Split "vars in expr". Find the " in " separator outside brackets.
	inIdx := -1
	depth := 0
	for i := 0; i+3 < len(rest); i++ {
		switch rest[i] {
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			depth--
		}
		if depth == 0 && strings.HasPrefix(rest[i:], " in ") {
			inIdx = i
			break
		}
	}
	if inIdx < 0 {
		return nil, fmt.Errorf("line %d: invalid for tag (expected for x in iterable)", line)
	}
	varPart := strings.TrimSpace(rest[:inIdx])
	iterPart := strings.TrimSpace(rest[inIdx+4:])
	var vars []string
	for _, v := range strings.Split(varPart, ",") {
		v = strings.TrimSpace(v)
		if v == "" || !isIdentifier(v) {
			return nil, fmt.Errorf("line %d: invalid loop variable %q", line, v)
		}
		vars = append(vars, v)
	}
	var iterExprStr, condStr string
	if before, after, ok := splitTopLevelIf(iterPart); ok {
		iterExprStr = strings.TrimSpace(before)
		condStr = strings.TrimSpace(after)
	} else {
		iterExprStr = iterPart
	}
	iter, err := parseExpression(iterExprStr)
	if err != nil {
		return nil, fmt.Errorf("line %d: for iterable: %w", line, err)
	}
	var cond exprNode
	if condStr != "" {
		cond, err = parseExpression(condStr)
		if err != nil {
			return nil, fmt.Errorf("line %d: for filter: %w", line, err)
		}
	}
	p.pos++
	node := &forNode{varNames: vars, iter: iter, cond: cond}
	body, stop, err := p.parseBlock([]string{"else", "endfor"})
	if err != nil {
		return nil, err
	}
	if stop == "" {
		return nil, fmt.Errorf("line %d: unclosed for block (missing endfor)", line)
	}
	node.body = body
	stopKw, stopRest := firstKeyword(stop)
	p.pos++
	if stopKw == "else" {
		if strings.TrimSpace(stopRest) != "" {
			return nil, fmt.Errorf("line %d: unexpected content after else", line)
		}
		elseBody, stop2, err := p.parseBlock([]string{"endfor"})
		if err != nil {
			return nil, err
		}
		if stop2 == "" {
			return nil, fmt.Errorf("line %d: unclosed for block (missing endfor)", line)
		}
		p.pos++
		node.elseBody = elseBody
	}
	return node, nil
}

// splitTopLevelIf splits a for-loop iterable and its optional filter condition
// at the top-level " if " keyword (outside strings and brackets).
func splitTopLevelIf(s string) (before, after string, ok bool) {
	depth := 0
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == '\\' {
				i++
				continue
			}
			if c == quote {
				quote = 0
			}
			continue
		}
		switch c {
		case '\'', '"':
			quote = c
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			depth--
		}
		if depth == 0 && quote == 0 && strings.HasPrefix(s[i:], " if ") {
			return s[:i], s[i+4:], true
		}
	}
	return s, "", false
}

func (p *tmplParser) parseMacro(stmt string) (*macroNode, error) {
	rest := strings.TrimSpace(strings.TrimPrefix(stmt, "macro"))
	open := strings.IndexByte(rest, '(')
	close := strings.LastIndexByte(rest, ')')
	if open <= 0 || close < open || strings.TrimSpace(rest[close+1:]) != "" {
		return nil, fmt.Errorf("invalid macro signature %q", stmt)
	}
	name := strings.TrimSpace(rest[:open])
	params := []string{}
	if argStr := strings.TrimSpace(rest[open+1 : close]); argStr != "" {
		for _, part := range strings.Split(argStr, ",") {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			if eq := strings.IndexByte(part, '='); eq >= 0 {
				return nil, fmt.Errorf("macro %s: default arguments are not supported", name)
			}
			params = append(params, part)
		}
	}
	p.pos++
	body, stop, err := p.parseBlock([]string{"endmacro"})
	if err != nil {
		return nil, err
	}
	if stop == "" {
		return nil, fmt.Errorf("unclosed macro %q", name)
	}
	p.pos++ // consume endmacro
	return &macroNode{name: name, params: params, body: body}, nil
}

func (p *tmplParser) parseSet() (*setNode, error) {
	line := p.toks[p.pos].line
	kw, rest := firstKeyword(p.toks[p.pos].text)
	if kw != "set" {
		return nil, fmt.Errorf("line %d: expected set", line)
	}
	eq := -1
	for i := 0; i < len(rest); i++ {
		if rest[i] == '=' {
			if i+1 < len(rest) && rest[i+1] == '=' {
				i++
				continue
			}
			eq = i
			break
		}
	}
	if eq < 0 {
		return nil, fmt.Errorf("line %d: unsupported set tag (block set is not supported): %s", line, rest)
	}
	target := strings.TrimSpace(rest[:eq])
	valueStr := strings.TrimSpace(rest[eq+1:])
	node := &setNode{}
	if dot := strings.IndexByte(target, '.'); dot >= 0 {
		node.name = strings.TrimSpace(target[:dot])
		node.attr = strings.TrimSpace(target[dot+1:])
		if !isIdentifier(node.name) || !isIdentifier(node.attr) {
			return nil, fmt.Errorf("line %d: invalid set target %q", line, target)
		}
	} else {
		node.name = target
		if !isIdentifier(node.name) {
			return nil, fmt.Errorf("line %d: invalid set target %q", line, target)
		}
	}
	val, err := parseExpression(valueStr)
	if err != nil {
		return nil, fmt.Errorf("line %d: set expression: %w", line, err)
	}
	node.value = val
	p.pos++
	return node, nil
}

func isIdentifier(s string) bool {
	if s == "" {
		return false
	}
	for i, r := range s {
		if i == 0 {
			if r != '_' && !unicode.IsLetter(r) {
				return false
			}
		} else if r != '_' && !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			return false
		}
	}
	return true
}

type exprNode interface {
	eval(*evalContext) (any, error)
}

type literalExpr struct{ val any }

func (e *literalExpr) eval(*evalContext) (any, error) { return e.val, nil }

type varExpr struct{ name string }

func (e *varExpr) eval(ctx *evalContext) (any, error) {
	v := ctx.get(e.name)
	if _, ok := v.(undefinedValue); ok {
		if fn, ok := callBuiltinVar(ctx, e.name); ok {
			return fn, nil
		}
	}
	return v, nil
}

type attrExpr struct {
	base exprNode
	name string
}

type indexExpr struct {
	base  exprNode
	index exprNode
}

type sliceExpr struct {
	base       exprNode
	start, end exprNode
	step       exprNode
}

type callArg struct {
	name string
	val  exprNode
}

type callExpr struct {
	callee exprNode
	args   []callArg
}

type filterExpr struct {
	base exprNode
	name string
	args []callArg
}

type unaryExpr struct {
	op string
	x  exprNode
}

type binaryExpr struct {
	op   string
	l, r exprNode
}

type condExpr struct {
	cond, then, els exprNode
}

type testExpr struct {
	x      exprNode
	name   string
	negate bool
	args   []callArg
}

type listExpr struct{ items []exprNode }
type dictExpr struct {
	keys []exprNode
	vals []exprNode
}

type exprParser struct {
	toks []exprToken
	pos  int
}

func parseExpression(src string) (exprNode, error) {
	toks, err := lexExpr(src)
	if err != nil {
		return nil, err
	}
	p := &exprParser{toks: toks}
	e, err := p.parseConditional()
	if err != nil {
		return nil, err
	}
	if p.cur().kind != exprEOF {
		return nil, fmt.Errorf("unexpected token %q in expression %q", p.cur().text, strings.TrimSpace(src))
	}
	return e, nil
}

func (p *exprParser) cur() exprToken { return p.toks[p.pos] }
func (p *exprParser) peek(n int) exprToken {
	if p.pos+n >= len(p.toks) {
		return exprToken{kind: exprEOF}
	}
	return p.toks[p.pos+n]
}
func (p *exprParser) next() exprToken {
	t := p.toks[p.pos]
	if p.pos < len(p.toks)-1 {
		p.pos++
	}
	return t
}
func (p *exprParser) isIdent(s string) bool {
	t := p.cur()
	return t.kind == exprIdent && t.text == s
}
func (p *exprParser) acceptIdent(s string) bool {
	if p.isIdent(s) {
		p.next()
		return true
	}
	return false
}
func (p *exprParser) isOp(s string) bool {
	t := p.cur()
	return t.kind == exprOp && t.text == s
}
func (p *exprParser) acceptOp(s string) bool {
	if p.isOp(s) {
		p.next()
		return true
	}
	return false
}
func (p *exprParser) expectOp(s string) error {
	if !p.acceptOp(s) {
		return fmt.Errorf("expected %q, got %q", s, p.cur().text)
	}
	return nil
}
func (p *exprParser) expectIdent() (string, error) {
	t := p.cur()
	if t.kind != exprIdent {
		return "", fmt.Errorf("expected identifier, got %q", t.text)
	}
	p.next()
	return t.text, nil
}

func (p *exprParser) testArgStarts() bool {
	t := p.cur()
	switch t.kind {
	case exprNumber, exprString:
		return true
	case exprIdent:
		switch t.text {
		case "and", "or", "not", "in", "is", "if", "else", "elif", "for", "endfor", "endif", "endmacro":
			return false
		}
		return true
	case exprOp:
		switch t.text {
		case "(", "[", "-", "+":
			return true
		}
	}
	return false
}

func (p *exprParser) parseConditional() (exprNode, error) {
	e, err := p.parseOr()
	if err != nil {
		return nil, err
	}
	if p.acceptIdent("if") {
		cond, err := p.parseOr()
		if err != nil {
			return nil, err
		}
		if !p.acceptIdent("else") {
			return nil, fmt.Errorf("expected else in conditional expression")
		}
		els, err := p.parseConditional()
		if err != nil {
			return nil, err
		}
		return &condExpr{cond: cond, then: e, els: els}, nil
	}
	return e, nil
}

func (p *exprParser) parseOr() (exprNode, error) {
	l, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.acceptIdent("or") {
		r, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		l = &binaryExpr{op: "or", l: l, r: r}
	}
	return l, nil
}

func (p *exprParser) parseAnd() (exprNode, error) {
	l, err := p.parseNot()
	if err != nil {
		return nil, err
	}
	for p.acceptIdent("and") {
		r, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		l = &binaryExpr{op: "and", l: l, r: r}
	}
	return l, nil
}

func (p *exprParser) parseNot() (exprNode, error) {
	if p.acceptIdent("not") {
		x, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "not", x: x}, nil
	}
	return p.parseComparison()
}

func (p *exprParser) parseComparison() (exprNode, error) {
	l, err := p.parseConcat()
	if err != nil {
		return nil, err
	}
	for {
		t := p.cur()
		if t.kind == exprOp && (t.text == "==" || t.text == "!=" || t.text == "<" || t.text == ">" || t.text == "<=" || t.text == ">=") {
			p.next()
			r, err := p.parseConcat()
			if err != nil {
				return nil, err
			}
			l = &binaryExpr{op: t.text, l: l, r: r}
			continue
		}
		if p.isIdent("in") {
			p.next()
			r, err := p.parseConcat()
			if err != nil {
				return nil, err
			}
			l = &binaryExpr{op: "in", l: l, r: r}
			continue
		}
		if p.isIdent("not") && p.peek(1).kind == exprIdent && p.peek(1).text == "in" {
			p.next()
			p.next()
			r, err := p.parseConcat()
			if err != nil {
				return nil, err
			}
			l = &binaryExpr{op: "not in", l: l, r: r}
			continue
		}
		if p.isIdent("is") {
			p.next()
			negate := p.acceptIdent("not")
			name, err := p.expectIdent()
			if err != nil {
				return nil, fmt.Errorf("expected test name after 'is': %w", err)
			}
			var targs []callArg
			if p.acceptOp("(") {
				targs, err = p.parseCallArgs()
				if err != nil {
					return nil, err
				}
			} else if p.testArgStarts() {
				arg, err := p.parseUnary()
				if err != nil {
					return nil, err
				}
				targs = append(targs, callArg{val: arg})
			}
			l = &testExpr{x: l, name: name, negate: negate, args: targs}
			continue
		}
		break
	}
	return l, nil
}

// parseConcat parses Jinja's "~" string-concatenation operator. It binds
// looser than + and tighter than comparisons.
func (p *exprParser) parseConcat() (exprNode, error) {
	l, err := p.parseAdd()
	if err != nil {
		return nil, err
	}
	for p.acceptOp("~") {
		r, err := p.parseAdd()
		if err != nil {
			return nil, err
		}
		l = &binaryExpr{op: "~", l: l, r: r}
	}
	return l, nil
}

func (p *exprParser) parseAdd() (exprNode, error) {
	l, err := p.parseMul()
	if err != nil {
		return nil, err
	}
	for {
		if p.acceptOp("+") {
			r, err := p.parseMul()
			if err != nil {
				return nil, err
			}
			l = &binaryExpr{op: "+", l: l, r: r}
		} else if p.acceptOp("-") {
			r, err := p.parseMul()
			if err != nil {
				return nil, err
			}
			l = &binaryExpr{op: "-", l: l, r: r}
		} else {
			break
		}
	}
	return l, nil
}

func (p *exprParser) parseMul() (exprNode, error) {
	l, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	for {
		var op string
		switch {
		case p.isOp("*"):
			op = "*"
		case p.isOp("/"):
			op = "/"
		case p.isOp("//"):
			op = "//"
		case p.isOp("%"):
			op = "%"
		default:
			return l, nil
		}
		p.next()
		r, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		l = &binaryExpr{op: op, l: l, r: r}
	}
}

func (p *exprParser) parseUnary() (exprNode, error) {
	if p.isOp("-") {
		p.next()
		x, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &unaryExpr{op: "-", x: x}, nil
	}
	if p.isOp("+") {
		p.next()
		return p.parseUnary()
	}
	return p.parsePostfix()
}

func (p *exprParser) parsePostfix() (exprNode, error) {
	node, err := p.parsePrimary()
	if err != nil {
		return nil, err
	}
	for {
		switch {
		case p.acceptOp("."):
			name, err := p.expectIdent()
			if err != nil {
				return nil, fmt.Errorf("expected attribute name after '.': %w", err)
			}
			node = &attrExpr{base: node, name: name}
		case p.acceptOp("["):
			node, err = p.parseSubscript(node)
			if err != nil {
				return nil, err
			}
		case p.acceptOp("("):
			args, err := p.parseCallArgs()
			if err != nil {
				return nil, err
			}
			node = &callExpr{callee: node, args: args}
		case p.acceptOp("|"):
			name, err := p.expectIdent()
			if err != nil {
				return nil, fmt.Errorf("expected filter name after '|': %w", err)
			}
			var args []callArg
			if p.acceptOp("(") {
				args, err = p.parseCallArgs()
				if err != nil {
					return nil, err
				}
			}
			node = &filterExpr{base: node, name: name, args: args}
		default:
			return node, nil
		}
	}
}

// parseSubscript parses what follows '[' (already consumed) through ']'.
func (p *exprParser) parseSubscript(base exprNode) (exprNode, error) {
	var start, end, step exprNode
	var err error
	isSlice := false
	if !p.isOp(":") && !p.isOp("]") {
		start, err = p.parseExpressionForSubscript()
		if err != nil {
			return nil, err
		}
	}
	if p.acceptOp("]") {
		if start == nil {
			return nil, fmt.Errorf("empty subscript")
		}
		return &indexExpr{base: base, index: start}, nil
	}
	if !p.acceptOp(":") {
		return nil, fmt.Errorf("expected ']' or ':' in subscript, got %q", p.cur().text)
	}
	isSlice = true
	if !p.isOp(":") && !p.isOp("]") {
		end, err = p.parseExpressionForSubscript()
		if err != nil {
			return nil, err
		}
	}
	if p.acceptOp(":") {
		if !p.isOp("]") {
			step, err = p.parseExpressionForSubscript()
			if err != nil {
				return nil, err
			}
		}
	}
	if err := p.expectOp("]"); err != nil {
		return nil, err
	}
	if !isSlice {
		return nil, fmt.Errorf("invalid subscript")
	}
	return &sliceExpr{base: base, start: start, end: end, step: step}, nil
}

// parseExpressionForSubscript parses a full expression but stops before ':'
// or ']' (which a plain expression parser would not consume anyway).
func (p *exprParser) parseExpressionForSubscript() (exprNode, error) {
	return p.parseConditional()
}

func (p *exprParser) parseCallArgs() ([]callArg, error) {
	var args []callArg
	if p.acceptOp(")") {
		return args, nil
	}
	for {
		var name string
		if p.cur().kind == exprIdent && p.peek(1).kind == exprOp && p.peek(1).text == "=" {
			name = p.next().text
			p.next()
		}
		val, err := p.parseConditional()
		if err != nil {
			return nil, err
		}
		args = append(args, callArg{name: name, val: val})
		if p.acceptOp(")") {
			return args, nil
		}
		if err := p.expectOp(","); err != nil {
			return nil, err
		}
		if p.acceptOp(")") {
			return args, nil
		}
	}
}

func (p *exprParser) parsePrimary() (exprNode, error) {
	t := p.cur()
	switch t.kind {
	case exprNumber, exprString:
		p.next()
		return &literalExpr{val: t.val}, nil
	case exprIdent:
		switch t.text {
		case "true", "True":
			p.next()
			return &literalExpr{val: true}, nil
		case "false", "False":
			p.next()
			return &literalExpr{val: false}, nil
		case "none", "None", "null":
			p.next()
			return &literalExpr{val: nil}, nil
		}
		p.next()
		return &varExpr{name: t.text}, nil
	case exprOp:
		switch t.text {
		case "(":
			p.next()
			e, err := p.parseConditional()
			if err != nil {
				return nil, err
			}
			if err := p.expectOp(")"); err != nil {
				return nil, err
			}
			return e, nil
		case "[":
			p.next()
			var items []exprNode
			if p.acceptOp("]") {
				return &listExpr{}, nil
			}
			for {
				item, err := p.parseConditional()
				if err != nil {
					return nil, err
				}
				items = append(items, item)
				if p.acceptOp("]") {
					break
				}
				if err := p.expectOp(","); err != nil {
					return nil, err
				}
				if p.acceptOp("]") {
					break
				}
			}
			return &listExpr{items: items}, nil
		case "{":
			p.next()
			d := &dictExpr{}
			if p.acceptOp("}") {
				return d, nil
			}
			for {
				var key exprNode
				if p.cur().kind == exprString || p.cur().kind == exprNumber {
					key = &literalExpr{val: p.cur().val}
					p.next()
				} else if p.cur().kind == exprIdent {
					key = &literalExpr{val: p.cur().text}
					p.next()
				} else {
					return nil, fmt.Errorf("invalid dict key %q", p.cur().text)
				}
				if err := p.expectOp(":"); err != nil {
					return nil, err
				}
				val, err := p.parseConditional()
				if err != nil {
					return nil, err
				}
				d.keys = append(d.keys, key)
				d.vals = append(d.vals, val)
				if p.acceptOp("}") {
					break
				}
				if err := p.expectOp(","); err != nil {
					return nil, err
				}
				if p.acceptOp("}") {
					break
				}
			}
			return d, nil
		}
	}
	return nil, fmt.Errorf("unexpected token %q in expression", t.text)
}
