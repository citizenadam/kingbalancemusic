# Agent Setup

How to install, run and verify King Balance Studio.

## Install

```bash
./install.sh
```

Checks `uv`, `go`, `cargo` and `trunk`, adds the `wasm32-unknown-unknown` Rust target,
creates `.venv` and installs `py/requirements.txt`.

## Run

```bash
./run.sh
```

Builds the WASM UI when stale, compiles the server and serves on http://127.0.0.1:8434
(the next open port is used when it is taken).

## Models

Weights are not in the repository (~15 GB per model). Download them from the studio
(Generate rail → **Download now**) or:

```bash
hf download longyu1315/king-balance-preview --local-dir ./models/king-balance-preview
hf download longyu1315/king-diverse-preview --local-dir ./models/king-diverse-preview
```

## Verify changes

```bash
gofmt -l *.go
go vet ./...
go test ./...
staticcheck ./...
(cd frontend && cargo check --target wasm32-unknown-unknown)
(cd frontend && trunk build --release)   # when the served UI must be rebuilt
```

## Layout

- `frontend/` - Rust egui/eframe UI compiled to WASM (zero CSS/DOM; one canvas)
- `*.go` - Go backend: HTTP API, job queue, subprocess supervision, WAV/media handling
- `py/studio_generate.py` - inference bridge driving the King Balance models
- `runs/` - generated songs, logs and presets (gitignored)
