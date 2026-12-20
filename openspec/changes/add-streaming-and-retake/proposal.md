## Why

The studio currently renders every song in one shot: the language model writes all music tokens, unloads, then the DiT and decoder render the whole song before any audio exists. Nothing plays until the render finishes, and a song cannot be partially regenerated — the only re-render path replays the full cached token sequence. The upstream ACE-Music-V1-Flash runtime (`acemusic` 0.3.1, already installed in `.venv`) ships windowed streaming and cut-point retake, but the studio's bridge (`py/studio_generate.py`) bypasses them.

Making these two capabilities available in the studio also creates per-song state (latents, token cursor, timeline) that must be visible on disk and cleanable, so the studio needs per-song checkpoint size reporting, a clean/delete path with confirmation, and a top-bar disk usage panel.

## What Changes

- **Streaming generation**: a job can publish playable audio while the song is still being generated. The single per-job Python inference process keeps LM and DiT+decoder loaded together, feeds music tokens into windowed DiT/decoder rendering (first 30.72 s window, then 20.48 s hops with overlap continuation), and appends committed PCM progressively to the job's audio. Non-streaming whole-song render remains selectable.
- **Live UI**: running jobs report committed audio duration, buffered lead, and per-window timings; the waveform grows while rendering; the audio endpoint serves the committed stream and supports seeking; underruns are surfaced.
- **Segment retake**: a completed (or paused) song can be cut at an even 25 Hz frame inside committed audio and regenerated forward from that point in a new child job, preserving the locked prefix. Optional score retake (regenerate from a complete ABC bar prefix) and given-score generation are introduced behind a validation gate because the king-* fine-tunes were trained in no-ABC mode.
- **Song checkpoints**: each job stores a small per-song checkpoint (`checkpoint.npz`: latents, token cursor, condition, committed length and boundary PCM) so it stays retakable. Checkpoint cadence is configurable (default 30 s; presets such as 5 s / 30 s; sub-second intervals allowed only as an explicit opt-in, never the default, because frequent saves cost disk and I/O). Checkpoint size and job folder size are exposed in job JSON and shown per song in the library and detail views.
- **Clean / delete with confirmation**: per-song "Clean checkpoint" (keeps audio, drops retake state) and "Delete song" (removes the whole job folder), plus bulk checkpoint cleanup; every destructive action shows the bytes it will free and requires explicit confirmation. Retake children are self-contained, so deleting a parent leaves children intact.
- **Disk usage panel**: a top-bar disk indicator alongside the GPU status opens a breakdown of `runs/` (audio/exports, checkpoints, cached tokens/manifests, logs, presets/other), model weight sizes, filesystem free/total, and the largest jobs, with the cleanup actions above.

## Capabilities

### New Capabilities
- `realtime-streaming`: progressive windowed generation, committed-audio publication, live progress and playback of a still-running song.
- `segment-retake`: cut-point regeneration of a song's suffix into a child job, including optional score-prefix retake and given-score generation.
- `song-checkpoints`: per-song checkpoint persistence, size reporting, and confirmed clean/delete operations.
- `disk-usage`: top-bar disk usage statistics panel with breakdown and management actions.

### Modified Capabilities
(none — `openspec/specs/` is empty; the studio has no existing OpenSpec capability specs)

## Impact

- `py/studio_generate.py`: new streaming, retake and checkpoint modes; LM/DiT/decoder loaded together for streamed jobs.
- `server/src/manager.rs`, `server/src/main.rs`, `server/src/types.rs`, `server/src/exports.rs`: new job fields (streaming state, checkpoint size, retake lineage), retake endpoint, committed-audio serving, disk-usage endpoint, clean/delete endpoints.
- `frontend/src/api.rs`, `frontend/src/main.rs`, `frontend/src/views/{generate,detail,jobs}.rs`, `frontend/src/audio.rs`: streaming playback and growing waveform, checkpoint size per song, clean/delete confirmations, top-bar disk panel, retake controls.
- Storage: `runs/jobs/<id>/checkpoint.npz` and streaming PCM files alongside existing `job.json`, `output/001/song.wav`, `stage1_tokens.json`.
- No new dependencies; uses the already-installed `acemusic` package classes (`acemusic.timeline`, `acemusic.backend.pytorch.dit`, `acemusic.options`). Model download progress indicator is already implemented and unchanged.
