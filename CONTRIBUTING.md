# Contributing Guide

Thanks for your interest in contributing to Goformer! This project aims to run Hugging Face models in pure Go; contributions should be small, verifiable and consistent with the existing API.

## Development Environment

- Go 1.24 or newer
- Git

Basic commands:

```bash
go build ./...
go vet ./...
go test ./...
go test -race ./...
```

Integration test against a real model (optional; requires network access or a local model directory):

```bash
GOFORMER_TEST_MODEL=/path/to/model-dir go test -run TestIntegrationRealModel -v
```

## Code Layout

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the architecture and the responsibilities of each file. In short:

- The public API consists only of the exported types and functions in the root package; internal helpers start with a lowercase letter.
- Platform-specific code (mmap, AVX2) is isolated behind build tags, and a pure Go fallback always exists.
- New model families implement the `causalModel` interface and register themselves in `init()` via `registerArchitecture`.

## Adding a New Model Family

1. Add the architecture/model_type mapping and family defaults to `parseModelConfig` in `config.go`.
2. Implement the `causalModel` interface in a `model_<family>.go` file and call `registerArchitecture("family", buildFn)`.
3. Validate weight names and shapes with the `weightStore` / `mustWeight` helpers.
4. Add the family to the synthetic model builder in `testutil_test.go`; test loading, `Generate`, `Chat` and `Close` behaviour.
5. Compare real model outputs against Python `transformers` (PyTorch) references: logits and greedy tokens must match.
6. If tokenizer or chat template support is needed, extend `bpe.go` / `jinja_*.go` and run differential tests against Python `tokenizers` / `transformers`.

## Pull Request Rules

- Code must be formatted with `gofmt` (`gofmt -l .` must be empty).
- `go vet ./...` and `go test ./...` must pass; run `go test -race ./...` as well for concurrency-related changes.
- New behaviour needs tests; error messages should tell the user what is wrong and, when possible, how to fix it.
- Avoid breaking changes to the public API; if one is unavoidable, call it out clearly in the PR description.
- Update the README and related documentation (supported models, options).
- License: contributions are accepted under the MIT License.

## Reporting Bugs

When filing a bug report, please include:

- Goformer version / commit and Go version
- Operating system and architecture (`GOOS`/`GOARCH`, CPU features)
- Model ID and `config.json` architecture
- Minimal code snippet that reproduces the issue and the full error message
- Expected and actual behaviour

For security-related issues (e.g. path traversal in downloads, memory safety), report them directly to the maintainer instead of opening a public issue.
