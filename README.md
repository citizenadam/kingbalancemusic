# King Balance Studio

Local web studio for the King Balance preview music models. The UI is Rust/egui compiled to
WebAssembly (one canvas, no HTML/CSS UI) and the server is Rust (axum) - the same language on both
sides, with Python only for the model runtime.

![King Balance Studio](docs/screenshots/studio.png)

## Credits

- **Models** — `king-balance-preview` and `king-diverse-preview` are created by
  [longyu1315](https://huggingface.co/longyu1315) on Hugging Face:
  [king-balance-preview](https://huggingface.co/longyu1315/king-balance-preview) ·
  [king-diverse-preview](https://huggingface.co/longyu1315/king-diverse-preview)
- **Runtime & base model** — both checkpoints are built on
  [ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
  ([Hugging Face](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)); inference runs through
  that project's `acemusic` package.
- **License** — model weights are released under the ACE Music v1 Flash Community License
  Agreement; see each model's model card and its `LICENSE*` files. This studio's own code is MIT
  (see [LICENSE](LICENSE)).

## Requirements

- **NVIDIA GPU with CUDA only.** Tested on an RTX 3090 (24 GB). AMD/ROCm is not supported.
- Linux. Build tools: the **Rust toolchain** (`cargo`/`rustup`) with the `wasm32-unknown-unknown` target plus [trunk](https://trunkrs.dev) for the UI, and `cargo` for the server. Prebuilt binaries are on the GitHub releases page; building from source needs both.
- Python 3.12 with [uv](https://docs.astral.sh/uv/) (inference runtime)
- `ffmpeg` for MP3/FLAC export
- Disk: **~15 GB per model** (~30 GB for both)

## Install

```bash
./install.sh          # Rust wasm target, Python venv and dependencies
./run.sh              # builds the WASM UI when stale, then starts the studio
```

Open the printed address (default http://127.0.0.1:8434; if the port is taken the next open
one is used).

### Models

The weights are not stored in this repository. Download them either from the studio
(select the model in the Generate rail and press **Download now**; it warns before the ~15 GB
transfer, checks free disk space and can be cancelled) or with the HF CLI:

```bash
hf download longyu1315/king-balance-preview --local-dir ./models/king-balance-preview
hf download longyu1315/king-diverse-preview --local-dir ./models/king-diverse-preview
```

Both models are served when present; switching between them reloads the LM, DiT and decoder
(a minute or two).

## Screenshots

| | |
| --- | --- |
| ![Generating](docs/screenshots/generating.png) | ![GPU paused](docs/screenshots/gpu-paused.png) |
| Live generation with the stage stepper and log | GPU paused: the queue is held and no GPU memory is used |

## Using the studio

- **Generate rail**: style caption, structured lyrics (`[Verse 1]`-style tags; `[Instrumental]`
  or empty for none), seed (`fixed` / `random` / `increment` + lock), duration cap, model selector.
  `Advanced / Technical` exposes LM sampling, DiT & scheduler, conditioning and runtime flags.
- **Two-stage**: generate a plan (BPM, key, meter, caption) first, edit it, then render audio.
- **Songs table** + inspector: filter/sort/select, waveform (click to play from a point, A/B loop,
  transport), provenance with a ✓ per executed field, plan diff, cached-token re-render,
  WAV/MP3/FLAC export, run log, delete.
- **Queue drawer**: pending/active jobs, cancellation, presets, copy-request JSON.
- **GPU button**: pauses the queue and (after confirmation) stops the running job, so the app
  holds zero GPU memory until resumed.

Songs live on disk under `runs/jobs/<job-id>/` (`job.json` provenance, `run.log`,
`output/001/song.wav`, cached `stage1_tokens.json`, `generation_manifest.json`); presets are in
`runs/presets.json`.

## Development

```bash
(cd frontend && trunk build --release)   # rebuild the WASM UI (also done by ./run.sh when stale)
cargo build --release --manifest-path server/Cargo.toml
cargo fmt --manifest-path server/Cargo.toml --check
cargo clippy --manifest-path server/Cargo.toml -- -D warnings
cargo test --manifest-path server/Cargo.toml
(cd frontend && cargo check --target wasm32-unknown-unknown)
```

Releases: pushing a `v*` tag runs `.github/workflows/release.yml`, which builds the UI once and publishes Linux (first) and Windows archives on the GitHub release.

Server flags: `-addr`, `-models` (comma-separated model directories), `-runs`, `-python`, `-devices`.
