#!/usr/bin/env bash
# Set up the King Balance Studio build environment.
# Usage: ./install.sh
set -euo pipefail
cd "$(dirname "$0")"

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "missing: $1" >&2
    echo "  install it: $2" >&2
    exit 1
  fi
}

need uv "https://docs.astral.sh/uv/getting-started/installation/"
need go "https://go.dev/doc/install"
need cargo "https://rustup.rs"

if ! rustup target list --installed | grep -qx wasm32-unknown-unknown; then
  echo "[install] adding the wasm32-unknown-unknown Rust target"
  rustup target add wasm32-unknown-unknown
fi
if ! command -v trunk >/dev/null 2>&1; then
  echo "missing: trunk" >&2
  echo "  install it: cargo install trunk --locked   (or a release from https://github.com/trunk-rs/trunk/releases)" >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "[install] creating .venv (Python 3.12)"
  uv venv --python 3.12 .venv
fi
echo "[install] installing Python dependencies"
uv pip install --python .venv/bin/python -r py/requirements.txt

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[install] warning: ffmpeg is not installed; MP3/FLAC export will be unavailable" >&2
fi

echo
echo "Done. Start the studio with: ./run.sh"
