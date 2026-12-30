# Docker Image Optimizer

Cut container image size and unnecessary layers, from one Go file.

Docker Image Optimizer analyzes a Dockerfile for the patterns that bloat
images, scores it 0-100, and rewrites it into a leaner version. It is a
single file with zero dependencies: no `go.mod`, no third-party packages,
nothing to install. If you have Go, you can run it.

## Quick start

```bash
git clone https://github.com/mianabdulmoeez/docker-image-optimizer.git
cd docker-image-optimizer

go run main.go demo                          # see it work on a bloated example
go run main.go analyze Dockerfile            # score and findings
go run main.go optimize Dockerfile -o Dockerfile.optimized
go run main.go optimize --aggressive Dockerfile   # also swap to slim/alpine bases
go run main.go image myapp:latest            # inspect a built image (needs docker CLI)
go run main.go selftest                      # built-in test suite
```

Build a single binary:

```bash
go build -o dio main.go        # Linux / macOS
go build -o dio.exe main.go    # Windows
```

## What it flags

- Large or unpinned base images (`ubuntu:latest`, full `node`, `python`)
- Cache-busting `COPY . .` before dependency install, so every code change
  re-runs the whole install layer
- Consecutive `RUN` layers that should be merged
- Package-manager caches (apt, pip, npm, apk) kept in the layer that
  created them
- Build tools shipping in a single-stage final image
- Secrets baked into `ENV`
- Running as root
- Missing `.dockerignore`

## What the optimizer rewrites

- Merges consecutive `RUN` layers
- Copies dependency manifests before application source, so build cache
  survives code changes
- Adds cache cleanup and no-cache package flags in the same layer
- Converts local `ADD` to `COPY`
- With `--aggressive`, swaps known bases to slim/alpine variants

## CI gate

Exit codes: `0` ok, `1` error or a `--fail-on` threshold was hit, `2` bad
usage. That makes it usable as a CI check:

```bash
go run main.go analyze --fail-on high Dockerfile
```

JSON output is available for tooling that wants to consume the findings.

## License

MIT. Use it, fork it, ship it.
