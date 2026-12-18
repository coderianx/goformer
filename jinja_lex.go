package goformer

import (
	"fmt"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ---------------------------------------------------------------------------
// Template lexer / parser
// ---------------------------------------------------------------------------

type tmplTokenKind int

const (
	tmplText tmplTokenKind = iota
	tmplOutput
	tmplStmt
)

type tmplToken struct {
	kind tmplTokenKind
	text string
	line int
}

func findTemplateClose(s string, start int, closeDelim string) (int, error) {
	var quote byte
	for i := start; i+1 < len(s); i++ {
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
		if c == '\'' || c == '"' {
			quote = c
			continue
		}
		if s[i] == closeDelim[0] && s[i+1] == closeDelim[1] {
			return i, nil
		}
	}
	return 0, fmt.Errorf("unclosed template tag (missing %q)", closeDelim)
}

func lexTemplate(src string) ([]tmplToken, error) {
	var toks []tmplToken
	var text strings.Builder
	textLine := 1
	line := 1
	trimNext := false

	appendText := func(s string) {
		if s == "" {
			return
		}
		if trimNext {
			s = strings.TrimLeftFunc(s, unicode.IsSpace)
			trimNext = false
			if s == "" {
				return
			}
		}
		text.WriteString(s)
	}
	flushText := func() {
		if text.Len() > 0 {
			toks = append(toks, tmplToken{kind: tmplText, text: text.String(), line: textLine})
			text.Reset()
		}
	}

	i := 0
	for i < len(src) {
		// Find next opening delimiter.
		idx := -1
		for j := i; j+1 < len(src); j++ {
			if src[j] == '{' && (src[j+1] == '{' || src[j+1] == '%' || src[j+1] == '#') {
				idx = j
				break
			}
		}
		if idx < 0 {
			appendText(src[i:])
			line += strings.Count(src[i:], "\n")
			break
		}
		if idx > i {
			appendText(src[i:idx])
			line += strings.Count(src[i:idx], "\n")
		}
		if text.Len() == 0 {
			textLine = line
		}
		open := src[idx+1]
		contentStart := idx + 2
		trimLeft := contentStart < len(src) && src[contentStart] == '-'
		if trimLeft {
			contentStart++
		}
		switch open {
		case '#':
			p := strings.Index(src[contentStart:], "#}")
			if p < 0 {
				return nil, fmt.Errorf("line %d: unclosed template comment", line)
			}
			closePos := contentStart + p
			trimRight := closePos > contentStart && src[closePos-1] == '-'
			if trimLeft {
				trimmed := strings.TrimRightFunc(text.String(), unicode.IsSpace)
				text.Reset()
				text.WriteString(trimmed)
			}
			flushText()
			if trimRight {
				trimNext = true
			}
			line += strings.Count(src[idx:closePos+2], "\n")
			i = closePos + 2
		case '{', '%':
			closeDelim := "}}"
			kind := tmplOutput
			if open == '%' {
				closeDelim = "%}"
				kind = tmplStmt
			}
			closePos, err := findTemplateClose(src, contentStart, closeDelim)
			if err != nil {
				return nil, fmt.Errorf("line %d: %w", line, err)
			}
			trimRight := closePos > contentStart && src[closePos-1] == '-'
			contentEnd := closePos
			if trimRight {
				contentEnd--
			}
			if trimLeft {
				trimmed := strings.TrimRightFunc(text.String(), unicode.IsSpace)
				text.Reset()
				text.WriteString(trimmed)
			} else if open == '%' {
				// lstrip_blocks: strip leading whitespace on the line before a
				// block tag when nothing else precedes the tag on that line.
				s := text.String()
				if nl := strings.LastIndexByte(s, '\n'); nl >= 0 {
					if strings.Trim(s[nl+1:], " \t") == "" {
						text.Reset()
						text.WriteString(s[:nl+1])
					}
				} else if strings.Trim(s, " \t") == "" {
					text.Reset()
				}
			}
			flushText()
			content := src[contentStart:contentEnd]
			toks = append(toks, tmplToken{kind: kind, text: content, line: line})
			if trimRight {
				trimNext = true
			}
			line += strings.Count(src[idx:closePos+2], "\n")
			i = closePos + 2
			// trim_blocks: remove the first newline after a block tag.
			if kind == tmplStmt && !trimRight && i < len(src) {
				if src[i] == '\n' {
					i++
					line++
				} else if src[i] == '\r' && i+1 < len(src) && src[i+1] == '\n' {
					i += 2
					line++
				}
			}
		}
	}
	flushText()
	return toks, nil
}

// ---------------------------------------------------------------------------
// Expression lexer / parser
// ---------------------------------------------------------------------------

type exprTokKind int

const (
	exprIdent exprTokKind = iota
	exprNumber
	exprString
	exprOp
	exprEOF
)

type exprToken struct {
	kind exprTokKind
	text string
	val  any
	pos  int
}

func lexExpr(s string) ([]exprToken, error) {
	var toks []exprToken
	i := 0
	for i < len(s) {
		c := s[i]
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			i++
			continue
		}
		if c == '\'' || c == '"' {
			quote := c
			start := i
			i++
			var sb strings.Builder
			closed := false
			for i < len(s) {
				ch := s[i]
				if ch == '\\' && i+1 < len(s) {
					i++
					e := s[i]
					switch e {
					case 'n':
						sb.WriteByte('\n')
					case 't':
						sb.WriteByte('\t')
					case 'r':
						sb.WriteByte('\r')
					case '\\':
						sb.WriteByte('\\')
					case '\'':
						sb.WriteByte('\'')
					case '"':
						sb.WriteByte('"')
					case '0':
						sb.WriteByte(0)
					case 'u':
						if i+4 < len(s) {
							if v, err := strconv.ParseUint(s[i+1:i+5], 16, 32); err == nil {
								sb.WriteRune(rune(v))
								i += 4
							} else {
								sb.WriteByte('\\')
								sb.WriteByte('u')
							}
						} else {
							sb.WriteByte('\\')
							sb.WriteByte('u')
						}
					default:
						sb.WriteByte('\\')
						sb.WriteByte(e)
					}
					i++
					continue
				}
				if ch == quote {
					i++
					closed = true
					break
				}
				sb.WriteByte(ch)
				i++
			}
			if !closed {
				return nil, fmt.Errorf("unterminated string literal starting at %q", s[start:])
			}
			toks = append(toks, exprToken{kind: exprString, text: s[start:i], val: sb.String(), pos: start})
			continue
		}
		if c >= '0' && c <= '9' {
			start := i
			isFloat := false
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				i++
			}
			if i < len(s) && s[i] == '.' && i+1 < len(s) && s[i+1] >= '0' && s[i+1] <= '9' {
				isFloat = true
				i++
				for i < len(s) && s[i] >= '0' && s[i] <= '9' {
					i++
				}
			}
			text := s[start:i]
			if isFloat {
				f, err := strconv.ParseFloat(text, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid number %q", text)
				}
				toks = append(toks, exprToken{kind: exprNumber, text: text, val: f, pos: start})
			} else {
				n, err := strconv.ParseInt(text, 10, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid number %q", text)
				}
				toks = append(toks, exprToken{kind: exprNumber, text: text, val: n, pos: start})
			}
			continue
		}
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c >= utf8.RuneSelf {
			start := i
			for i < len(s) {
				r, sz := utf8.DecodeRuneInString(s[i:])
				if r == '_' || unicode.IsLetter(r) || unicode.IsDigit(r) {
					i += sz
					continue
				}
				break
			}
			// Numeric-looking prefix handled above; here an identifier.
			for i < len(s) && s[i] >= '0' && s[i] <= '9' {
				i++
			}
			toks = append(toks, exprToken{kind: exprIdent, text: s[start:i], pos: start})
			continue
		}
		// Operators.
		two := ""
		if i+1 < len(s) {
			two = s[i : i+2]
		}
		switch two {
		case "==", "!=", "<=", ">=", "//", "**":
			toks = append(toks, exprToken{kind: exprOp, text: two, pos: i})
			i += 2
			continue
		}
		if strings.ContainsRune("+-*/%<>~|()[]{},:.=", rune(c)) {
			toks = append(toks, exprToken{kind: exprOp, text: string(c), pos: i})
			i++
			continue
		}
		return nil, fmt.Errorf("unexpected character %q in expression", string(c))
	}
	toks = append(toks, exprToken{kind: exprEOF, pos: len(s)})
	return toks, nil
}
