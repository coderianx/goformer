package goformer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

// LoadOption configures how model files are located and downloaded.
type LoadOption func(*loadConfig)

type loadConfig struct {
	cacheDir  string
	revision  string
	token     string
	endpoint  string
	localOnly bool
	device    string
	progress  func(file string, downloaded, total int64)
	progressM sync.Mutex
	client    *http.Client
	ggufFile  string
}

func defaultLoadConfig() *loadConfig {
	return &loadConfig{
		revision: "main",
		device:   "cpu",
		endpoint: firstNonEmpty(os.Getenv("HF_ENDPOINT"), "https://huggingface.co"),
		token:    firstNonEmpty(os.Getenv("HF_TOKEN"), os.Getenv("HUGGING_FACE_HUB_TOKEN")),
		client: &http.Client{
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				DialContext:           (&net.Dialer{Timeout: 30 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				TLSHandshakeTimeout:   15 * time.Second,
				ResponseHeaderTimeout: 60 * time.Second,
				ExpectContinueTimeout: time.Second,
				ForceAttemptHTTP2:     true,
				MaxIdleConnsPerHost:   8,
			},
		},
	}
}

// WithCacheDir sets the directory where downloaded model files are stored.
// Defaults to $GOFORMER_CACHE, or <user cache dir>/goformer.
func WithCacheDir(dir string) LoadOption {
	return func(c *loadConfig) { c.cacheDir = dir }
}

// WithRevision selects the Hugging Face Hub revision (branch, tag or commit).
// Defaults to "main".
func WithRevision(revision string) LoadOption {
	return func(c *loadConfig) { c.revision = revision }
}

// WithToken sets the Hugging Face access token used for gated or private
// repositories. Defaults to $HF_TOKEN or $HUGGING_FACE_HUB_TOKEN.
func WithToken(token string) LoadOption {
	return func(c *loadConfig) { c.token = token }
}

// WithEndpoint overrides the Hugging Face Hub endpoint (for mirrors).
// Defaults to $HF_ENDPOINT, or https://huggingface.co.
func WithEndpoint(endpoint string) LoadOption {
	return func(c *loadConfig) { c.endpoint = strings.TrimRight(endpoint, "/") }
}

// WithLocalFilesOnly disables network access; files must already be cached or
// modelID must point to a local directory.
func WithLocalFilesOnly() LoadOption {
	return func(c *loadConfig) { c.localOnly = true }
}

// WithHTTPClient overrides the HTTP client used for downloads.
func WithHTTPClient(client *http.Client) LoadOption {
	return func(c *loadConfig) { c.client = client }
}

// WithGGUFFile selects a GGUF weights file inside the model repository or
// local model directory (for example "model-q4_k_m.gguf"). When loading from
// the Hub, the GGUF file and optional tokenizer/generation files are fetched;
// the model configuration and tokenizer can be built from GGUF metadata. A
// local ".gguf" file path can also be passed directly to LoadModel or
// LoadTokenizer without this option.
func WithGGUFFile(name string) LoadOption {
	return func(c *loadConfig) { c.ggufFile = name }
}

// WithProgress registers a callback that receives download progress in bytes.
// It is safe to call from multiple goroutines (files are downloaded
// concurrently), but the callback itself is invoked serially.
func WithProgress(fn func(file string, downloaded, total int64)) LoadOption {
	return func(c *loadConfig) { c.progress = fn }
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}

func (c *loadConfig) effectiveCacheDir() (string, error) {
	if c.cacheDir != "" {
		return expandHome(c.cacheDir)
	}
	if env := os.Getenv("GOFORMER_CACHE"); env != "" {
		return expandHome(env)
	}
	base, err := os.UserCacheDir()
	if err != nil {
		home, herr := os.UserHomeDir()
		if herr != nil {
			return "", fmt.Errorf("cannot determine cache directory: %w", err)
		}
		base = filepath.Join(home, ".cache")
	}
	return filepath.Join(base, "goformer"), nil
}

func expandHome(p string) (string, error) {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		if p == "~" {
			return home, nil
		}
		return filepath.Join(home, p[2:]), nil
	}
	return p, nil
}

func isDir(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.IsDir()
}

// resolveModelDir returns a local directory containing the model files and
// whether the directory is a user-provided local path. If modelID does not
// point to an existing local directory it is resolved through the Hugging Face
// Hub into the local cache.
func resolveModelDir(modelID string, cfg *loadConfig) (string, bool, error) {
	modelID = strings.TrimSpace(modelID)
	if modelID == "" {
		return "", false, errors.New("model ID is empty")
	}
	expanded, err := expandHome(modelID)
	if err != nil {
		return "", false, err
	}
	if isDir(expanded) {
		abs, err := filepath.Abs(expanded)
		if err != nil {
			return "", false, err
		}
		return abs, true, nil
	}
	if filepath.IsAbs(expanded) || strings.HasPrefix(modelID, ".") || strings.HasPrefix(modelID, "~") {
		return "", false, fmt.Errorf("local model directory %q does not exist", modelID)
	}

	// Validate a Hub repository ID ("name" or "org/name") and build the cache path.
	parts := strings.Split(modelID, "/")
	if len(parts) > 2 {
		return "", false, fmt.Errorf("invalid model ID %q: expected \"name\" or \"org/name\"", modelID)
	}
	for _, p := range parts {
		if p == "" || p == "." || p == ".." || strings.ContainsAny(p, `\`) {
			return "", false, fmt.Errorf("invalid model ID %q", modelID)
		}
	}
	cacheDir, err := cfg.effectiveCacheDir()
	if err != nil {
		return "", false, err
	}
	revDir := cfg.revision
	if revDir == "" {
		revDir = "main"
	}
	revDir = strings.NewReplacer("/", "__", "\\", "__", "..", "_").Replace(revDir)
	dir := filepath.Join(append([]string{cacheDir}, parts...)...)
	dir = filepath.Join(dir, revDir)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", false, fmt.Errorf("create cache directory: %w", err)
	}
	return dir, false, nil
}

// remoteFile describes a file to fetch from the Hub.
type remoteFile struct {
	name     string
	optional bool
}

var errNotFound = errors.New("file not found")

// ensureFiles downloads the requested files into dir (unless already present
// or localOnly is set). downloads are performed concurrently.
func (c *loadConfig) ensureFiles(dir, modelID string, files []remoteFile) error {
	if c.localOnly {
		for _, f := range files {
			if !f.optional {
				if _, err := os.Stat(filepath.Join(dir, f.name)); err != nil {
					return fmt.Errorf("local files only: required file %q is missing in %s", f.name, dir)
				}
			}
		}
		return nil
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sem := make(chan struct{}, 4)
	var wg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error
	for _, f := range files {
		dst := filepath.Join(dir, f.name)
		if st, err := os.Stat(dst); err == nil && st.Mode().IsRegular() && st.Size() > 0 {
			continue
		}
		f := f
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			err := c.downloadFile(ctx, modelID, f.name, dst)
			if err != nil {
				if f.optional && errors.Is(err, errNotFound) {
					return
				}
				errMu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("download %s: %w", f.name, err)
					cancel()
				}
				errMu.Unlock()
			}
		}()
	}
	wg.Wait()
	return firstErr
}

func escapePath(p string) string {
	segs := strings.Split(p, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return strings.Join(segs, "/")
}

func (c *loadConfig) hubURL(modelID, file string) string {
	rev := c.revision
	if rev == "" {
		rev = "main"
	}
	return strings.TrimRight(c.endpoint, "/") + "/" + escapePath(modelID) + "/resolve/" + url.PathEscape(rev) + "/" + escapePath(file)
}

func (c *loadConfig) authHeader(req *http.Request) {
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
}

// fileSize returns the size of an existing file, or 0.
func fileSize(path string) int64 {
	if st, err := os.Stat(path); err == nil && st.Mode().IsRegular() {
		return st.Size()
	}
	return 0
}

func (c *loadConfig) downloadFile(ctx context.Context, modelID, file, dst string) error {
	if fileSize(dst) > 0 {
		return nil
	}
	if c.client == nil {
		return errors.New("no HTTP client configured")
	}
	var lastErr error
	for attempt := 0; attempt < 4; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(time.Duration(attempt) * 400 * time.Millisecond):
			}
		}
		err := c.downloadOnce(ctx, modelID, file, dst)
		if err == nil {
			return nil
		}
		if errors.Is(err, errNotFound) || errors.Is(err, errAuth) || errors.Is(err, context.Canceled) {
			return err
		}
		lastErr = err
	}
	return lastErr
}

var errAuth = errors.New("authentication failed")

func (c *loadConfig) downloadOnce(ctx context.Context, modelID, file, dst string) error {
	part := dst + ".part"
	offset := fileSize(part)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.hubURL(modelID, file), nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "goformer/"+Version)
	c.authHeader(req)
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	switch resp.StatusCode {
	case http.StatusOK, http.StatusPartialContent:
	case http.StatusNotFound:
		return errNotFound
	case http.StatusUnauthorized, http.StatusForbidden:
		if c.token == "" {
			return fmt.Errorf("%w: access to %q was denied (HTTP %d); accept the model license on Hugging Face or pass goformer.WithToken(...) / set HF_TOKEN", errAuth, modelID, resp.StatusCode)
		}
		return fmt.Errorf("%w: access to %q was denied (HTTP %d); check that your token has access", errAuth, modelID, resp.StatusCode)
	case http.StatusRequestedRangeNotSatisfiable:
		// The partial file is inconsistent; start over on the next attempt.
		_ = os.Remove(part)
		return fmt.Errorf("server rejected resume range for %s", file)
	default:
		return fmt.Errorf("unexpected HTTP status %s", resp.Status)
	}

	appendMode := resp.StatusCode == http.StatusPartialContent && offset > 0
	if !appendMode {
		offset = 0
	}

	total := resp.ContentLength
	if appendMode {
		if total >= 0 {
			total += offset
		}
		if cr := resp.Header.Get("Content-Range"); cr != "" {
			// bytes start-end/total
			if slash := strings.LastIndex(cr, "/"); slash >= 0 {
				if t, err := strconv.ParseInt(cr[slash+1:], 10, 64); err == nil {
					total = t
				}
			}
		}
	}

	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	flags := os.O_CREATE | os.O_WRONLY
	if appendMode {
		flags |= os.O_APPEND
	} else {
		flags |= os.O_TRUNC
	}
	f, err := os.OpenFile(part, flags, 0o644)
	if err != nil {
		return err
	}

	written := offset
	buf := make([]byte, 256*1024)
	lastReport := time.Now()
	report := func(force bool) {
		if c.progress == nil {
			return
		}
		if !force && time.Since(lastReport) < 100*time.Millisecond {
			return
		}
		lastReport = time.Now()
		c.progressM.Lock()
		c.progress(file, written, total)
		c.progressM.Unlock()
	}
	report(true)
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := f.Write(buf[:n]); werr != nil {
				f.Close()
				return werr
			}
			written += int64(n)
			report(false)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			f.Close()
			// Keep the partial file around so the next attempt can resume.
			return rerr
		}
	}
	if err := f.Close(); err != nil {
		return err
	}
	report(true)
	if total >= 0 && written != total {
		return fmt.Errorf("incomplete download of %s: got %d of %d bytes", file, written, total)
	}
	if written == 0 {
		_ = os.Remove(part)
		return fmt.Errorf("downloaded empty file %s", file)
	}
	if err := os.Rename(part, dst); err != nil {
		return err
	}
	return nil
}

// localFileExists reports whether dir/name exists and is non-empty.
func localFileExists(dir, name string) bool {
	return fileSize(filepath.Join(dir, name)) > 0
}

func readJSONFile(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(data, v); err != nil {
		return fmt.Errorf("parse %s: %w", path, err)
	}
	return nil
}
