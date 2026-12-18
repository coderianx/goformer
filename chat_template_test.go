package goformer

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"
)

func renderTemplateForTest(t *testing.T, template string, messages []Message, opts ...ChatTemplateOption) (string, error) {
	t.Helper()
	tok := &Tokenizer{chatTemplate: template, bosToken: "<bos>", eosToken: "<eos>"}
	return tok.RenderChatTemplate(messages, opts...)
}

func TestChatTemplateRendering(t *testing.T) {
	msgs := []Message{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}}
	cases := []struct {
		name     string
		template string
		msgs     []Message
		opts     []ChatTemplateOption
		want     string
	}{
		{
			name:     "loop",
			template: `{% for m in messages %}{{ loop.index }}:{{ m.role }}={{ m.content }}{% if not loop.last %}|{% endif %}{% endfor %}`,
			msgs:     msgs,
			want:     "1:user=a|2:assistant=b",
		},
		{
			name:     "whitespace trim and trim_blocks",
			template: "A\n{%- if true %}\n  B\n{%- endif %}\nC\n",
			msgs:     msgs,
			want:     "A  BC",
		},
		{
			name:     "inline whitespace control",
			template: "Hello   {{- 'X' -}}   World\n{% set v = 3 %}v={{ v }}\n",
			msgs:     msgs,
			want:     "HelloXWorld\nv=3",
		},
		{
			name:     "filters and string methods",
			template: `{{ messages|length }} {{ messages[1:]|length }} {{ messages[::-1][0].role }} {{ '  hi  '|trim }} {{ content.split('x')|length }} {{ content.split('x')[0] }} {{ content.startswith('a') }}`,
			msgs:     msgs,
			opts:     []ChatTemplateOption{WithTemplateVariable("content", "axbx")},
			want:     "2 1 assistant hi 3 a True",
		},
		{
			name:     "namespace",
			template: "{%- set ns = namespace(found=false) %}\n{%- for m in messages %}\n{%- if m.role == 'assistant' %}{% set ns.found = true %}{% endif %}\n{%- endfor %}\n{{ ns.found }}",
			msgs:     msgs,
			want:     "True",
		},
		{
			name:     "undefined and tests",
			template: `{% if missing is not defined and missing2 is undefined %}ok{% endif %}|{{ missing }}|{{ missing | default('d') }}|{{ s is string }}|{{ messages is iterable }}|{{ obj is mapping }}|{{ n is none }}|{{ flag is false }}`,
			msgs:     msgs,
			opts: []ChatTemplateOption{
				WithTemplateVariable("s", "str"),
				WithTemplateVariable("obj", map[string]any{"a": 1}),
				WithTemplateVariable("n", nil),
				WithTemplateVariable("flag", false),
			},
			want: "ok||d|True|True|True|True|True",
		},
		{
			name:     "conditionals and operators",
			template: `{{ 'yes' if messages|length > 1 else 'no' }}|{{ 'role' in messages[0] }}|{{ 'tool_calls' in messages[0] }}|{{ not flag }}|{{ 7 // 2 }}|{{ 7 % 3 }}|{{ -3 + 5 * 2 }}`,
			msgs:     msgs,
			opts:     []ChatTemplateOption{WithTemplateVariable("flag", false)},
			want:     "yes|True|False|True|3|1|7",
		},
		{
			name:     "for else and slicing",
			template: `{% for m in [] %}x{% else %}empty{% endfor %}|{% for m in messages %}{{ m.role[0:1] }}{% endfor %}`,
			msgs:     msgs,
			want:     "empty|ua",
		},
		{
			name:     "generation prompt and tokens",
			template: "{{ bos_token }}{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}{% if add_generation_prompt %}{{ eos_token }}assistant:{% endif %}",
			msgs:     msgs,
			opts:     []ChatTemplateOption{WithAddGenerationPrompt(true)},
			want:     "<bos>user:aassistant:b<eos>assistant:",
		},
		{
			name:     "enable thinking variable",
			template: `{% if enable_thinking is defined and enable_thinking is false %}off{% else %}on{% endif %}`,
			msgs:     msgs,
			opts:     []ChatTemplateOption{WithEnableThinking(false)},
			want:     "off",
		},
		{
			name:     "assistant reasoning_content access",
			template: `{{ messages[0].reasoning_content is defined }}`,
			msgs:     msgs,
			want:     "False",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := renderTemplateForTest(t, tc.template, tc.msgs, tc.opts...)
			if err != nil {
				t.Fatalf("render: %v", err)
			}
			if got != tc.want {
				t.Fatalf("rendered %q, want %q", got, tc.want)
			}
		})
	}
}

func TestChatTemplateToJSON(t *testing.T) {
	obj := map[string]any{"a": 1, "b": []any{"x", true}}
	out, err := renderTemplateForTest(t, `{{ obj | tojson }}`, nil, WithTemplateVariable("obj", obj))
	if err != nil {
		t.Fatal(err)
	}
	var decoded any
	if err := json.Unmarshal([]byte(out), &decoded); err != nil {
		t.Fatalf("tojson output is not valid JSON: %q (%v)", out, err)
	}
	if !reflect.DeepEqual(decoded, map[string]any{"a": float64(1), "b": []any{"x", true}}) {
		t.Fatalf("decoded JSON = %#v", decoded)
	}
	// JSON must not HTML-escape <, > and &.
	out, err = renderTemplateForTest(t, `{{ obj | tojson(indent=2) }}`, nil, WithTemplateVariable("obj", map[string]any{"html": "<a>&"}))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, `"<a>&"`) {
		t.Errorf("tojson escaped HTML characters: %q", out)
	}
	if !strings.Contains(out, "\n") {
		t.Errorf("tojson(indent=2) did not indent: %q", out)
	}
}

func TestStrftime(t *testing.T) {
	tm := time.Date(2026, time.December, 18, 15, 4, 5, 0, time.UTC)
	got := strftime(tm, "%d %b %Y %H:%M:%S %A %B %y %I %p %j %w %F %T %%")
	want := "18 Dec 2026 15:04:05 Friday December 26 03 PM 352 5 2026-12-18 15:04:05 %"
	if got != want {
		t.Errorf("strftime = %q, want %q", got, want)
	}
}

func TestChatTemplateErrors(t *testing.T) {
	msgs := []Message{{Role: "user", Content: "hi"}}
	if _, err := renderTemplateForTest(t, `{{ raise_exception("System role not supported") }}`, msgs); err == nil || !strings.Contains(err.Error(), "System role not supported") {
		t.Errorf("raise_exception error = %v", err)
	}
	if _, err := renderTemplateForTest(t, `{{ missing.attr }}`, msgs); err == nil {
		t.Error("attribute access on undefined did not fail")
	}
	bad := []string{
		`{{ 'unterminated }}`,
		`{% if true %}no endif`,
		`{% for m in messages %}no endfor`,
		`{% unknown %}`,
		`{{ 1 + }}`,
		`{% set x %}{% endset %}`,
	}
	for _, tmpl := range bad {
		if _, err := renderTemplateForTest(t, tmpl, msgs); err == nil {
			t.Errorf("template %q parsed/rendered without error", tmpl)
		}
	}
	// Runtime errors.
	for _, tmpl := range []string{
		`{% set x = 1 %}{% set x.y = 2 %}`,
		`{{ messages[0] + 1 }}`,
		`{{ 1 / 0 }}`,
		`{{ "a" - 1 }}`,
		`{{ unknown_filter | no_such_filter }}`,
		`{% for x in 5 %}{% endfor %}`,
	} {
		// All except the filter one (unknown filter is a runtime error) should fail.
		if _, err := renderTemplateForTest(t, tmpl, msgs); err == nil {
			t.Errorf("template %q rendered without error", tmpl)
		}
	}
	// No chat template configured.
	tok := &Tokenizer{}
	if _, err := tok.RenderChatTemplate(msgs); err == nil {
		t.Error("RenderChatTemplate without template succeeded")
	}
}
