#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src frontend/index.html frontend/Cargo.toml -newer frontend/dist/index.html -print -quit 2>/dev/null)" ]; then
  echo "[kingbalance] building WASM UI (trunk)…" >&2
  (cd frontend && trunk build --release)
fi

cargo build --release --manifest-path server/Cargo.toml
exec server/target/release/kingbalance-server "$@"
