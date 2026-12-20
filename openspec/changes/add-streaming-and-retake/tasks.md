## 1. Measurements and decisions (do first)

- [ ] 1.1 Benchmark the upstream `acemusic` LM runtime (`backend/pytorch/lm_nanovllm.py`, streaming deltas) against the bundled `models/<model>/inference/batched_nanovllm.py` on the 3090 for one 180 s music stage; record tokens/s and peak VRAM.
- [ ] 1.2 Measure a streaming window on the 3090: DiT+decoder seconds and peak VRAM with LM, DiT and decoder all resident; compare against the 20.48 s hop and record first-window latency for 256-frame and 768-frame first windows.
- [x] 1.3 Decide the D2 streaming hook (upstream worker vs repo-owned wrapper around the bundled LM) and first-window default from 1.1–1.2; write the numbers into the change notes/design Open Questions.

## 2. Checkpoint core (Python bridge)

- [x] 2.1 Add checkpoint writer/reader to `py/studio_generate.py`: atomic `checkpoint.npz` (metadata JSON + `latent`, `pending_pcm`, token cursor arrays) with shape validation; reject corrupt files with a clear error.
- [x] 2.2 Persist the checkpoint in the existing whole-song completion path (full latent, token cursor, empty pending PCM) and expose its path in the manifest.
- [x] 2.3 Verify round-trip: load a saved checkpoint, validate shapes, and confirm the committed frame/token counts match the job's audio and `stage1_tokens.json`.
- [x] 2.4 Add configurable checkpoint cadence: `checkpointIntervalSeconds` request/job field + `--checkpoint-interval` bridge arg, default 30 s, allow any positive value including sub-second when explicitly requested, reject invalid values, write rolling checkpoint at most once per interval and always at complete/cancel/failure; UI Advanced presets (5 s, 30 s, custom) with sub-second warning.

## 3. Streaming bridge

- [x] 3.1 Implement the chosen LM token streaming hook (D2) so music tokens are delivered to the bridge as they are sampled, without editing anything under `models/`.
- [x] 3.2 Implement the windowed renderer: 25 fps/48 kHz geometry, first window, hop 512, overlap 256, `redo` 12/16/32, locked-prefix check, overlap fade, stable-end commit rule, final-window tail commit.
- [x] 3.3 Add `--stream` (and `--streaming false` whole-song) mode that keeps LM + DiT + decoder resident in the same process, applies fixed headroom gain, appends committed f32le stereo PCM to `output/001/stream.f32`, flushes, prints `[ACE-Stream] {json}` per window, and refreshes the checkpoint.
- [x] 3.4 Finalize a streamed job: write mastered 24-bit `song.wav`, remove `stream.f32`, write checkpoint + manifest with `streaming`, window geometry and window timings.
- [x] 3.5 Handle cancel, error and SIGTERM mid-stream: keep committed PCM and checkpoint, flush state, exit non-zero with a clear `[ACE-Error]` line.

## 4. Server streaming and audio endpoints

- [x] 4.1 Add serde-default job fields (`streaming`, `committedSeconds`, `windowsRendered`, `firstAudioSeconds`, `streamBufferSeconds`, `hasCheckpoint`, `checkpointBytes`, `dirBytes`, `retakeOf`, `cutSeconds`, `retakeKind`, `experimental`) to `server/src/types.rs` and mirrored `frontend/src/api.rs`.
- [x] 4.2 Parse `[ACE-Stream]` lines in `manager.rs` and update job state monotonically; pass `--stream`/whole-song flag from the generate request (default streaming on for new jobs, rerender unchanged unless requested).
- [x] 4.3 Refresh `checkpointBytes`/`dirBytes`/`hasCheckpoint` on load, artifact refresh, finish, clean and delete without walking directories on every status poll.
- [x] 4.4 Implement provisional WAV streaming in `exports.rs::handle_audio`: when a job is running and committed audio exists, synthesize the WAV header from committed bytes and stream chunks; clamp Range to committed audio, return 416 past it, and never `fs::read` the whole file.
- [x] 4.5 Update waveform endpoint to read committed `stream.f32` while a streamed job runs (growing counts) and `song.wav` after completion; return markers/header data consistent with the provisional length.
- [x] 4.6 Add server tests for streaming job fields, audio range clamping/416, waveform during streaming, and chunked response behaviour.

## 5. Frontend live playback

- [x] 5.1 Detail view: show streaming state, committed duration, buffered lead and last-window timings for running streamed jobs.
- [x] 5.2 Grow the waveform while a streamed job runs (re-fetch waveform as `committedSeconds` increases) and clamp the visible playable range to committed audio.
- [x] 5.3 Audio player: allow Play once committed audio exists; on underrun reload the live WAV snapshot and resume at the previous position; on completion switch to the mastered WAV while preserving playhead position.
- [x] 5.4 Generate rail: expose the streaming toggle (default on) so users can choose whole-song rendering.

## 6. Segment retake

- [x] 6.1 Add `POST /api/jobs/{id}/retake` (`cutSeconds`, optional `seed`): validate parent state/checkpoint/cut range, snap cut to the even 0.08 s frame grid, choose a new default seed, create the child job with `retakeOf`/`cutSeconds`/`retakeKind`, return 201.
- [x] 6.2 Bridge `--retake-from <parent job dir> --cut-seconds <aligned>`: load parent checkpoint and audio, copy prefix PCM up to the cut into the child, fork the timeline (latents prefix + pending old PCM window), truncate the LM token cursor, resume LM with the child seed, stream the suffix, write the child's own checkpoint.
- [x] 6.3 Verify retake invariants: prefix samples byte-identical, parent directory untouched, child streams and finalizes, chained retake works, deleting the parent leaves the child playable/retakable.
- [x] 6.4 UI retake controls: place a cut marker on the waveform (even-frame aligned feedback), enable Retake only for finished jobs with a checkpoint (explain when disabled), optional seed input, show child lineage on child and parent views.
- [x] 6.5 Record retake provenance in job JSON/manifest (`retakeOf`, `cutSeconds`, cut frame, seed, streaming).

## 7. Confirmed clean and delete

- [x] 7.1 Add `DELETE /api/jobs/{id}/checkpoint` (non-active only, returns `freedBytes`, updates job fields), make `DELETE /api/jobs/{id}` return `freedBytes`, add `POST /api/checkpoints/clean` (non-active jobs only, returns count and freed bytes).
- [x] 7.2 UI: show checkpoint and folder sizes in library rows and detail; per-song Clean checkpoint and Delete song confirmations displaying exact bytes to free; update state after completion.
- [x] 7.3 UI: bulk Clean checkpoints confirmation with total bytes freed, disabled when nothing to clean.
- [x] 7.4 Server tests for clean/delete/bulk rejection of active jobs and correct freed-byte accounting.

## 8. Disk usage panel

- [x] 8.1 Add `GET /api/disk`: `statvfs` total/free for the runs volume, `runs/` category breakdown, model dir sizes, largest jobs list; compute in `spawn_blocking`, cache ≤2 s, invalidate on finish/delete/clean/download.
- [x] 8.2 Top bar: add disk usage indicator next to the GPU pill; click toggles a panel with filesystem totals, categories, model sizes, largest jobs and a Refresh button.
- [x] 8.3 Wire the panel's Clean checkpoints / per-job clean / delete actions through the confirmed endpoints, showing freed bytes and refreshing the panel and top-bar indicator afterwards; surface errors as toasts.
- [ ] 8.4 Server and UI tests for `/api/disk` categories, cache invalidation after mutation, and disabled actions for active jobs.

## 9. Experimental score editing (flag off by default)

- [x] 9.1 Add server flag `--experimental-score-edit`; validate `score` (K: header + complete bar), `scoreSemitones` ±12, `scoreOctaves` ±2, and retake `abcPrefix` (complete-bar prefix of stored score); reject when disabled with an explicit error.
- [x] 9.2 Implement given-score generation and score-prefix retake in `py/studio_generate.py` following upstream semantics, marking provenance `experimental: true`.
- [x] 9.3 UI score inputs and score-retake control hidden/disabled unless the server reports the flag on; mark experimental jobs in provenance display.

## 10. Verification, docs and tracking

- [x] 10.1 Run Go/Rust/Python quality gates: `cargo fmt --manifest-path server/Cargo.toml --check`, `cargo clippy --manifest-path server/Cargo.toml -- -D warnings`, `cargo test --manifest-path server/Cargo.toml`, `(cd frontend && cargo check --target wasm32-unknown-unknown)`, and the Python checks required for `py/studio_generate.py`.
- [ ] 10.2 Run the app end to end: generate a streamed song and listen while it renders, retake from a waveform cut, clean a checkpoint, delete a song, bulk-clean checkpoints, open the disk panel and verify the numbers match disk; confirm the README keeps its existing updates (only append new sections if asked).
- [x] 10.3 Create beads child issues for the implementation groups under `kbp-igp` and close them as tasks complete; keep `openspec/changes/add-streaming-and-retake` artifacts in sync if decisions change.
