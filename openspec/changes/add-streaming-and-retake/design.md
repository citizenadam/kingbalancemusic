## Context

King Balance Studio is a Rust (axum) server + Rust/egui WASM frontend + one Python inference subprocess per job (`py/studio_generate.py`). Models are king-balance-preview / king-diverse-preview, fine-tuned from ACE-Music-V1-Flash (looped LM → DiT → convolutional audio decoder, 48 kHz stereo, 25 latent frames/s). The studio currently runs jobs in two blocking stages: LM writes all music tokens, unloads, then DiT+decoder render the whole song (`full_context=True`), then a mastered WAV is produced. There is no live audio and no partial regeneration.

The installed `acemusic` 0.3.1 package already contains the upstream streaming timeline (`acemusic/timeline.py`: window overlap 256 frames, hop 512, `redo` 12/16/32, `stable_pcm_end`, `fork`) and windowed DiT rendering (`AceMusicFlashDiT.generate(reference=..., redo=..., full_context=False)`), plus upstream `Session.fork` retake semantics and ABC score handling. The studio's bridge imports other parts of `acemusic` (`options`, `lm.contract`, `backend.pytorch.dit`, `audio_decoder`) but bypasses these.

Relevant studio facts:
- Jobs live at `runs/jobs/<id>/` (`job.json`, `run.log`, `output/001/{song.wav,stage1_tokens.json}`, `output/generation_manifest.json`, `output/plan.json`). Model dirs are `models/<id>/{lm,dit,decoder}` (~15 GB each).
- Queue concurrency is 1; server parses bridge stdout for stages (`manager.rs` around `[ACE-FastInfer]` lines); frontend polls `/api/status` and `/api/jobs` every 0.8 s, detail every 0.7 s.
- `GET /api/jobs/{id}/audio` (`exports.rs::handle_audio`) serves `song.wav` via `serve_file_range`, which `fs::read`s the whole file per request. Waveform/markers are computed from that WAV by Rust.
- GPU pause is enforced at the queue layer because models only exist inside the per-job subprocess and exit between jobs (the app holds 0 VRAM when idle).
- The LM path uses the model repo's bundled `models/<model>/inference/batched_nanovllm.py` (`MultiGPUBatchedNanoVLLMPool._sample_stage_batch`, B=1 here). That function accumulates tokens internally and returns only when finished; it has no token callback. The file lives inside the gitignored model download.
- A model download progress bar already exists (`generate.rs`, `/api/status` model fields); no change needed there.

## Goals / Non-Goals

**Goals:**
- Stream generation: playable audio becomes available while the song is still being generated, with live progress and waveform.
- Cut-point retake: regenerate a song forward from any even frame in committed audio into a self-contained child job; parent untouched; optional gated ABC score retake / given-score generation.
- Per-song checkpoint: store compact retake state, surface its size per song, and provide confirmed clean/delete actions (per song and bulk).
- Top-bar disk usage indicator and panel with breakdown, model sizes, largest jobs and cleanup actions.
- Keep zero daemons, keep existing whole-song path, cached-token rerender, exports and GPU-pause semantics.

**Non-Goals:**
- Resident model daemon / upstream engine sidecar or worker processes.
- Middle-only inpainting or suffix-preserving replacement (Flash regenerates forward from a cut only).
- Bit-identical audio between streaming and whole-song renders for one seed.
- Concurrent GPU jobs or AMD/ROCm support.
- Changing model weights or editing files under `models/`.

## Decisions

### D1: No sidecar — extend the per-job Python process
All new capability stays inside `py/studio_generate.py`, spawned per job as today.
- *Alternative*: run upstream `acemusic/engine.py` as a resident sidecar with separate LM and audio worker processes. Rejected: adds a daemon and 2–3 processes, complicates lifecycle/queue/GPU-pause (resident models would hold VRAM while idle), and conflicts with the existing "one job = one subprocess, zero VRAM idle" model.
- Stream mode loads LM and DiT+decoder in the same process and keeps them resident for the duration of the job. Whole-song mode keeps the current sequential load/unload.
- Consequence: model load time per job is unchanged (still per job), and GPU pause keeps working unchanged (pause cancels the process; nothing resident).

### D2: LM token streaming hook
`_sample_stage_batch` in the bundled model inference module is blocking and untracked. Decision from the 3090 measurement: keep the bundled batched LM and add a repo-owned single-sequence streaming sampler in `py/studio_generate.py` (`stream_music_stage`) that reuses the worker's `_prefill_batch` / `_decode_step`, penalty ring and sampling recipe and invokes `on_token` per sampled token. Nothing under `models/` is edited. Upstream `acemusic` LM runtime comparison for a 180 s stage was not run in this pass (it would require the upstream drafter/LM runtime environment); the measured bundled path gives ~21.3 tokens/s (613 tokens in 28.8 s) on the RTX 3090. Whole-song mode keeps the existing `_sample_stage_batch` path.

### D3: Windowed timeline geometry
Reuse the `acemusic.timeline.Timeline` rules without importing its file I/O layer: 25 fps frames, 48 kHz, 1920 samples/frame. Implementation uses `Timeline(redo=16, fixed_window=True)`: overlap = min(previous frames, 256 frames = 10.24 s), hop = 512 frames (20.48 s), re-render tail `redo` = 16 frames (12/16/32 allowed), first window target = 768 frames (30.72 s), matching upstream's CLI default fixed-window mode. A 256-frame first window would use `fixed_window=False`, but its first 256 frames are entirely overlap and commit zero PCM, so 768 is kept as the default; the two-way 256-vs-768 timing comparison was not run. Committed PCM for non-final windows keeps the last CONTEXT=256 frames uncommitted; the final window commits its whole end. Overlap PCM is linearly blended using `fade_weights`; locked latent prefix (overlap − redo) is validated against the previous window's latents and a mismatch aborts the job. This mirrors upstream `Timeline.next_window` / `accept` / `stable_pcm_end` semantics, which are the reference behavior.

### D4: Progressive PCM publication and serving
- Python appends committed stereo float32le (48 kHz) to `output/001/stream.f32`, flushes, then prints one structured line `[ACE-Stream] {json}` with `window_start`, `window_end`, `locked`, `redo`, `final`, `committed_samples`, `dit_seconds`, `decoder_seconds` and `peak_mb`. The manager parses that line (same mechanism as existing stage lines) and updates job fields; it never advances `committedSeconds` past the flushed line.
- While running, a non-final window renders into a fixed headroom gain (upstream `OUTPUT_GAIN = 0.45`, no per-window normalization) because global loudness normalization is impossible mid-song.
- `/api/jobs/{id}/audio`: if `song.wav` exists and job complete → current behavior (mastered WAV). Else build a WAV header for the committed byte length and **stream** the raw file in chunks with Range support (no `fs::read` of the whole file); ranges past committed bytes → 416. A `?live=1` query is not needed: the endpoint selects provisional vs final by job state/artifacts.
- Waveform during streaming is computed by Rust from `stream.f32` committed bytes; after completion from `song.wav`.
- On completion, Python writes the mastered 24-bit `song.wav` (existing loudness path) and deletes `stream.f32` to avoid keeping both (~384 KB/s raw vs ~288 KB/s WAV; raw 4 min ≈ 92 MB). The UI switches the audio element URL/session to the mastered file while keeping the playhead; for provisional playback the browser media element receives a snapshot WAV, and the UI handles underrun by reloading the snapshot and seeking to the last known position once more audio commits.

### D5: Progress fields
Add serde-default (camelCase wire) fields to `Job` / `api.rs::Job`: `streaming: bool`, `committedSeconds: f64`, `windowsRendered: i32`, `firstAudioSeconds: f64`, `streamBufferSeconds: f64`, `hasCheckpoint: bool`, `checkpointBytes: i64`, `dirBytes: i64`, `retakeOf: String`, `cutSeconds: f64`, `retakeKind: String`, `experimental: bool`. Existing fields keep meaning. `refresh_artifacts` also stats `checkpoint.npz` and the job dir (cheap metadata/size cache) rather than walking on every 0.8 s poll — `dirBytes` computed on load/finish/clean/delete only.

### D6: Retake execution
- Request: `POST /api/jobs/{id}/retake` `{cutSeconds, seed?}` (+ `abcPrefix` when experimental flag on).
- Server validates parent (exists, not queued/running, has checkpoint), snaps cut to even frame `floor(cutSeconds*25)` then even, ensures ≤ committed frames; picks a new seed if omitted; stores `retakeOf`, `cutSeconds`, `cutFrame`, `retakeKind="audio"`.
- Executes as a normal job of the same script with `--retake-from <parent job dir> --cut-seconds <aligned> --dit-seed <new>`. Python reads the parent checkpoint and parent audio, copies prefix PCM `[0, cut)` into the child's committed stream at the start, initializes a forked timeline from parent latents up to the cut frame with pending old PCM (up to 10.24 s) for the fade, truncates the LM ids cursor to exactly the cut's music-token count, and resumes the LM from the parent's plan/prompt prefix with the child seed. It renders windows from `previous = cutFrame` forward and streams the suffix.
- The child's output is one complete audio file: parent prefix unchanged, then a blend/render from the cut onward. Parent directory is never modified.
- Retake children are self-contained (they copy the prefix and own their checkpoint/tokens), so parent delete/clean is safe.

### D7: Checkpoint format and cadence
`runs/jobs/<id>/checkpoint.npz` (stdlib `np.savez` via numpy, already a dependency):
- `metadata` JSON: schema version, condition, caption/lyrics, plan text/source, lm seed, dit seed, sampling, sampler/steps/shift/loudness, window geometry, streaming flag, committed samples, token cursor count.
- arrays: `latent` float32 [frames, 128]; `pending_pcm` float32 [samples, 2] (≤ 256 frames); `music_ids` int32 (raw LM ids needed for resume) and/or `music_tokens` int32; optional `abc` score text stays in metadata.
- Writes are atomic (`checkpoint.tmp.npz` then rename), refreshed at the job's configured checkpoint cadence, and always on complete/cancel/error. Whole-song jobs write one at completion with the full latent and empty pending PCM.
- Checkpoint cadence: request/job field `checkpointIntervalSeconds` (bridge `--checkpoint-interval`), default 30 s, configurable (e.g. 5 s, 30 s or any positive value, including sub-second such as 0.25 s). Sub-second values are accepted only when explicitly requested (never the default; UI warns that frequent saves cost disk and I/O). During streaming the bridge writes the rolling checkpoint at most once per interval (using committed elapsed time since the last write); the file is replaced atomically, and the final write always happens at completion/cancel.
- Typical size: latent 12.8 KB/s (≈ 3.8 MB for 5 min) + pending PCM ≤ 3.9 MB + token arrays ≪ 0.1 MB → ~4–8 MB per song, exposing the size in UI.
- Resume does not persist LM KV cache; it re-prefills the prompt + truncated ids (bounded by context; same behavior as upstream `Session.fork`).

### D8: Clean / delete API and confirmation UX
- `DELETE /api/jobs/{id}/checkpoint` → removes checkpoint only, returns `{freedBytes}`; 400 if queued/running or missing checkpoint.
- `DELETE /api/jobs/{id}` → existing delete, returns `{freedBytes}` now; unchanged rejection of active jobs; children untouched.
- `POST /api/checkpoints/clean` → removes checkpoints of all non-active jobs, returns `{count, freedBytes}`.
- UI: inline two-step or modal confirm showing exact bytes to be freed (consistent with existing delete confirm style); bulk confirm sums bytes; retake disabled after clean.

### D9: Disk usage endpoint and panel
- `GET /api/disk` computed in `tokio::task::spawn_blocking`: `statvfs(runs_dir)` total/free; walk `runs/jobs/*` into buckets audio (wav/mp3/flac/`stream.f32`), checkpoints (`checkpoint.npz`), tokens/manifests (`stage1_tokens.json`, `plan.json`, `generation_manifest.json`, `meta.json`), logs (`run.log`), other; `runs/presets.json` and legacy `runs/single` under presets/other. Model sizes via existing `dir_size` per configured model. `largestJobs`: top 10 by dir bytes with id, dir bytes, checkpoint bytes, state, hasAudio.
- Cache the result for ≤2 s in `Manager`, invalidated on job finish/delete/clean/download so the top bar can poll cheaply.
- Top bar: a `Disk <used>/<total>` control next to the GPU pill; clicking toggles an egui window/popover (like Diagnostics) with breakdown, model sizes, largest jobs, Refresh, Clean checkpoints (bulk), and per-job Clean/Delete using the confirmed endpoints. Poll `/api/disk` with the status loop (every ~2 s while open; slower or on-demand when closed).

### D10: Experimental score edits
`score`, `scoreSemitones`, `scoreOctaves`, and retake with `abcPrefix` are gated by a server flag (`--experimental-score-edit`, off by default) because king-* cards state the fine-tune updated `lm/` in no-abc mode. Validation follows upstream: score needs `K:` + one complete bar via `completed_abc_prefix`; `abcPrefix` must be a complete-bar prefix ending at `|`, `]`, `:`, or after a `K:` line; transposition limits ±12 semitones / ±2 octaves. Provenance marks the job `experimental: true`.

### D11: Compatibility and defaults
- New job fields are serde-default; old `job.json` loads unchanged, legacy jobs show `hasCheckpoint: false`, `checkpointBytes: 0`, `streaming: false`. `load_existing` refreshes sizes.
- New generate jobs default to `streaming: true`; `streaming: false` preserves the old whole-song render (and its manifest semantics). Cached-token rerenders keep their current whole-song behavior unless `streaming: true` is passed.
- Exports/MP3/FLAC/WAV unchanged; final mastered `song.wav` layout unchanged.
- Rollback: old server ignores added JSON fields (no `deny_unknown_fields`); removing the new routes leaves all job artifacts intact.

## Risks / Trade-offs

- **LM streaming hook unknown (D2)** → resolve by benchmarking upstream LM worker before implementing windowing; fallback wrapper lives in `py/`, never in `models/`.
- **VRAM fit and throughput on 24 GB while LM+DiT+decoder are resident** → measure window DiT+decoder seconds against the 20.48 s hop; if throughput cannot keep up, real-time underruns are visible via buffered lead and users can keep whole-song mode; staged fallback loses streaming, so the UI states that clearly.
- **Provisional WAV seeking / underrun glitches** → snapshot WAV plus underrun detection, buffer lead display, reload-and-seek; final switch to mastered file preserves position.
- **Partial/torn reads while streaming** → write PCM, flush, then announce `committedSamples`; server clamps reads to announced committed bytes.
- **Disk growth from `stream.f32`** → delete raw file after mastered `song.wav` is written; surfaced by disk panel and clean/delete.
- **Checkpoint size growth with long songs** → ~12.8 KB/s latent; displayed per song; cleanable; no prefix PCM duplication in checkpoint (prefix audio lives in job files).
- **Concurrent reads during checkpoint rewrite** → atomic tmp+rename; readers see old or new complete file.
- **Streaming vs whole-song output differs for same seed** → recorded in manifest (`streaming`, geometry); documented in UI.
- **Model directory code is untracked** → D2 wrapper kept in `py/`; benchmark verifies no reliance on modifying `models/`.

## Migration Plan

1. Run the throughput/LM benchmark (D2, D3) on the target GPU and record numbers in the change notes before enabling streaming by default.
2. Ship in this order: checkpoint writer/reader → streaming bridge + audio/waveform/progress endpoints → UI live playback → retake API/bridge → clean/delete APIs + size fields → disk endpoint + panel → experimental score edits (flag off).
3. Existing jobs remain valid; `load_existing` derives sizes; no data migration. Old jobs have no checkpoint until regenerated.
4. Rollback: stop server, revert code; job dirs and WAVs remain compatible. New job JSON fields are ignored by older servers.

## Measured notes (RTX 3090 24 GB, 2026-12-19)
- Bundled LM wrapper (stream mode, plan already written): direct short run 613 tokens in 28.8 s (~21.3 tok/s); full server run 1249 tokens in 35.4 s (~35.3 tok/s, includes 1500-token max budget? — 1250-token music limit). LM init/CUDA-graph capture 64–81 s; DiT+decoder load 37–60 s.
- Live two-window server job (all resident, 50 s song, 15-step DiT): first window 0→768 frames non-final: DiT 2.006 s, decoder 21.108 s (cold first decoder chunk includes compile warm-up), peak 9889 MB; second/final window 512→1249 frames locked 240 / redo 16: DiT 1.534 s, decoder 0.856 s. First audio arrived 165.4 s after job start (including model loads). The first window commits 20.48 s; the warm top-up window decode is ~0.86 s, and LM+render for 512 frames at ~35 tok/s is ~17 s, below the 20.48 s hop.
- Direct final-only run 613 frames (0→613, locked 0): DiT 1.645 s, decoder 22.376 s, peak 9886 MB; checkpoint 331,726 bytes (latent 613×128; pending empty). Retake 500-frame cut final 244→607 frames (locked 256, redo 0): DiT 1.918 s, decoder 22.961 s, peak 9876 MB; child server run cut 34.96 s final 618→1250 frames: DiT 1.529 s, decoder 21.608 s (cold process). Direct and server child prefixes matched parent WAV with max abs diff 0.0; parent untouched; child checkpoint/tokens self-contained.
- Implication: the cold first decoder chunk (~21 s) dominates first-window latency; once warm, per-hop decoder time (0.86 s) is well below the 20.48 s hop, so live streaming sustains realtime after the first window on the 3090. First-audio latency is still dominated by the ~65 s LM + ~38 s audio model loads per job. Upstream LM runtime comparison (task 1.1) and 256-frame first-window measurement (task 1.2) were not run in this pass.

## Open Questions

- Whether ABC score editing stays permanently behind the experimental flag after an A/B listening check on king-* checkpoints.
- Steady-state sustained-window timing (multiple 768-frame live windows) and whether a 256-frame first window helps first-audio latency; upstream 180 s LM runtime comparison also remains to be run if upstream LM becomes a candidate.
