package goformer

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func TestLoadOptionsAndDefaults(t *testing.T) {
	cfg := defaultLoadConfig()
	if cfg.revision != "main" && cfg.revision != "" {
		t.Logf("revision default from env/config: %q", cfg.revision)
	}
	opts := []LoadOption{
		WithCacheDir("/tmp/cache-x"),
		WithRevision("v1.2"),
		WithToken("tok"),
		WithEndpoint("https://mirror.example/"),
		WithLocalFilesOnly(),
		WithProgress(func(string, int64, int64) {}),
		WithHTTPClient(http.DefaultClient),
	}
	for _, o := range opts {
		o(cfg)
	}
	if cfg.cacheDir != "/tmp/cache-x" || cfg.revision != "v1.2" || cfg.token != "tok" ||
		cfg.endpoint != "https://mirror.example" || !cfg.localOnly || cfg.progress == nil || cfg.client == nil {
		t.Fatalf("options not applied: %+v", cfg)
	}
	if got := cfg.hubURL("Qwen/Qwen2.5-0.5B-Instruct", "model.safetensors"); got != "https://mirror.example/Qwen/Qwen2.5-0.5B-Instruct/resolve/v1.2/model.safetensors" {
		t.Errorf("hubURL = %q", got)
	}
}

func TestResolveModelDirLocalAndCache(t *testing.T) {
	local := t.TempDir()
	dir, isLocal, err := resolveModelDir(local, defaultLoadConfig())
	if err != nil || !isLocal || dir != local {
		t.Fatalf("resolveModelDir(local) = %q, %v, %v", dir, isLocal, err)
	}
	cache := t.TempDir()
	cfg := defaultLoadConfig()
	WithCacheDir(cache)(cfg)
	WithRevision("v1")(cfg)
	dir, isLocal, err = resolveModelDir("Org/Model-Name", cfg)
	if err != nil || isLocal {
		t.Fatalf("resolveModelDir(hub id) = %q, %v, %v", dir, isLocal, err)
	}
	want := filepath.Join(cache, "Org", "Model-Name", "v1")
	if dir != want {
		t.Errorf("cache dir = %q, want %q", dir, want)
	}
	if st, err := os.Stat(dir); err != nil || !st.IsDir() {
		t.Errorf("cache dir was not created: %v", err)
	}
	if _, _, err := resolveModelDir("./does-not-exist-model-dir", cfg); err == nil {
		t.Error("missing local path accepted")
	}
	for _, bad := range []string{"", "   ", "../escape", "a/b/c", "org//model", "org/..", "/abs/missing"} {
		if _, _, err := resolveModelDir(bad, cfg); err == nil {
			t.Errorf("invalid model ID %q accepted", bad)
		}
	}
	if got, err := expandHome("~/models/x"); err != nil || !strings.HasSuffix(got, filepath.Join("models", "x")) {
		t.Errorf("expandHome = %q, %v", got, err)
	}
}

func TestSafeRelativeName(t *testing.T) {
	good := map[string]string{
		"model.safetensors":                "model.safetensors",
		"model-00001-of-00002.safetensors": "model-00001-of-00002.safetensors",
		"sub/dir/file.bin":                 filepath.FromSlash("sub/dir/file.bin"),
		"a/./b":                            filepath.FromSlash("a/b"),
	}
	for in, want := range good {
		got, err := safeRelativeName(in)
		if err != nil || got != want {
			t.Errorf("safeRelativeName(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	for _, bad := range []string{"", "/etc/passwd", "../evil", "a/../../evil", "..", ".", "a/\x00b"} {
		if got, err := safeRelativeName(bad); err == nil {
			t.Errorf("safeRelativeName(%q) accepted as %q", bad, got)
		}
	}
}

func TestEnsureFilesDownloadResumeAndAuth(t *testing.T) {
	payload := make([]byte, 300_000)
	for i := range payload {
		payload[i] = byte(i * 7)
	}
	var flakyRequests atomic.Int32
	var mu sync.Mutex
	var progressMax int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/org/model/resolve/main/config.json":
			_, _ = w.Write([]byte(`{"ok":true}`))
		case r.URL.Path == "/org/model/resolve/main/optional.json":
			http.NotFound(w, r)
		case r.URL.Path == "/org/model/resolve/main/flaky.txt":
			if flakyRequests.Add(1) < 2 {
				http.Error(w, "try again", http.StatusInternalServerError)
				return
			}
			_, _ = w.Write([]byte("flaky-ok"))
		case r.URL.Path == "/org/model/resolve/main/big.bin":
			rangeHdr := r.Header.Get("Range")
			if strings.HasPrefix(rangeHdr, "bytes=") {
				start, err := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(rangeHdr, "bytes="), "-"))
				if err == nil && start > 0 && start < len(payload) {
					w.Header().Set("Content-Range", "bytes "+strconv.Itoa(start)+"-"+strconv.Itoa(len(payload)-1)+"/"+strconv.Itoa(len(payload)))
					w.Header().Set("Content-Length", strconv.Itoa(len(payload)-start))
					w.WriteHeader(http.StatusPartialContent)
					_, _ = w.Write(payload[start:])
					return
				}
			}
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			_, _ = w.Write(payload)
		case r.URL.Path == "/gated/model/resolve/main/secret.txt":
			if r.Header.Get("Authorization") != "Bearer good-token" {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
			_, _ = w.Write([]byte("secret"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	cfg := defaultLoadConfig()
	cfg.endpoint = server.URL
	cfg.client = server.Client()
	cfg.progress = func(file string, downloaded, total int64) {
		if file == "big.bin" && total > 0 {
			mu.Lock()
			if downloaded > progressMax {
				progressMax = downloaded
			}
			mu.Unlock()
		}
	}
	dir := t.TempDir()

	// Pre-create a partial download to exercise HTTP range resume.
	if err := os.WriteFile(filepath.Join(dir, "big.bin.part"), payload[:12345], 0o644); err != nil {
		t.Fatal(err)
	}
	files := []remoteFile{
		{name: "config.json"},
		{name: "optional.json", optional: true},
		{name: "big.bin"},
		{name: "flaky.txt"},
	}
	if err := cfg.ensureFiles(dir, "org/model", files); err != nil {
		t.Fatalf("ensureFiles: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "config.json")); string(b) != `{"ok":true}` {
		t.Errorf("config.json content = %q", b)
	}
	if _, err := os.Stat(filepath.Join(dir, "optional.json")); !os.IsNotExist(err) {
		t.Errorf("optional missing file should not be created, stat err = %v", err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "big.bin"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatalf("resumed big.bin mismatch: got %d bytes, want %d", len(got), len(payload))
	}
	if _, err := os.Stat(filepath.Join(dir, "big.bin.part")); !os.IsNotExist(err) {
		t.Errorf(".part file should be renamed away, stat err = %v", err)
	}
	if progressMax != int64(len(payload)) {
		t.Errorf("progress max = %d, want %d", progressMax, len(payload))
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "flaky.txt")); string(b) != "flaky-ok" {
		t.Errorf("flaky.txt = %q (retry did not succeed)", b)
	}

	// A required missing file returns an error; an optional one does not.
	if err := cfg.ensureFiles(dir, "org/model", []remoteFile{{name: "missing-required.txt"}}); err == nil {
		t.Error("missing required remote file did not fail")
	}

	// Gated file: authentication error without token, success with token.
	gdir := t.TempDir()
	err = cfg.downloadFile(t.Context(), "gated/model", "secret.txt", filepath.Join(gdir, "secret.txt"))
	if err == nil {
		t.Fatal("gated download without token succeeded")
	}
	if !strings.Contains(err.Error(), "denied") {
		t.Errorf("gated error = %v, want helpful denial message", err)
	}
	WithToken("good-token")(cfg)
	if err := cfg.ensureFiles(gdir, "gated/model", []remoteFile{{name: "secret.txt"}}); err != nil {
		t.Fatalf("gated download with token: %v", err)
	}
	if b, _ := os.ReadFile(filepath.Join(gdir, "secret.txt")); string(b) != "secret" {
		t.Errorf("secret.txt = %q", b)
	}

	// Local-files-only mode never touches the network.
	lcfg := defaultLoadConfig()
	lcfg.localOnly = true
	if err := lcfg.ensureFiles(dir, "org/model", []remoteFile{{name: "config.json"}}); err != nil {
		t.Errorf("localOnly with cached file failed: %v", err)
	}
	if err := lcfg.ensureFiles(dir, "org/model", []remoteFile{{name: "absent.json"}}); err == nil {
		t.Error("localOnly with missing file did not fail")
	}
}

func TestReadIndexShards(t *testing.T) {
	dir := t.TempDir()
	idx := map[string]any{
		"metadata":   map[string]any{"total_size": 10},
		"weight_map": map[string]string{"a": "model-00002-of-00002.safetensors", "b": "model-00001-of-00002.safetensors", "c": "model-00002-of-00002.safetensors"},
	}
	b, _ := json.Marshal(idx)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	shards, err := readIndexShards(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(shards) != 2 || shards[0] != "model-00001-of-00002.safetensors" || shards[1] != "model-00002-of-00002.safetensors" {
		t.Errorf("shards = %v", shards)
	}
	// Malicious shard name is rejected.
	b, _ = json.Marshal(map[string]any{"weight_map": map[string]string{"a": "../evil.safetensors"}})
	os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), b, 0o644)
	if _, err := readIndexShards(dir); err == nil {
		t.Error("path traversal in index accepted")
	}
}
