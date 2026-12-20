## ADDED Requirements

### Requirement: Streamed generation publishes audio progressively
The bridge SHALL render streamed jobs in overlapping windows as music tokens arrive, and publish only committed PCM so playable audio exists before the song finishes.

- Music tokens are produced at 25 tokens per second of audio; a window of frames is rendered only when enough tokens for its end frame exist.
- Window geometry SHALL follow: 25 fps latent frames, 48 kHz stereo (1920 samples/frame), overlap up to 256 frames (10.24 s), hop 512 frames (20.48 s), re-render tail `redo` of 12, 16 (default) or 32 frames, locked prefix = overlap − redo.
- The first window SHALL be 256 frames (10.24 s) by default so audio starts early; a fixed-window option of 768 frames (30.72 s) remains selectable.
- Committed PCM never shrinks, is never published twice, and the locked prefix SHALL NOT change between overlapping windows.

#### Scenario: First audio published before completion
- **WHEN** a streamed job has produced enough music tokens for the first window
- **THEN** the bridge renders that window with DiT and decoder, commits its stable PCM, and the job reports `committedSeconds > 0` while state is still `running`

#### Scenario: Next window continues from the previous latent
- **WHEN** music tokens reach the next hop target
- **THEN** the bridge renders a window that starts up to 256 frames before the previous end, re-renders at most `redo` frames, appends 512 new frames, and blends the overlap seam

#### Scenario: Locked prefix mismatch is rejected
- **WHEN** a rendered window changes latent frames inside the locked prefix
- **THEN** the window is rejected and the job fails with an explicit window error instead of publishing corrupt audio

#### Scenario: Final window commits the pending tail
- **WHEN** the language model ends (EOS or token limit) and the last window is rendered
- **THEN** all remaining pending PCM is committed and the job becomes `complete`

#### Scenario: Non-streaming whole-song mode remains available
- **WHEN** a job requests `streaming: false`
- **THEN** the bridge waits for all music tokens and renders the song in one DiT pass, as before this change

### Requirement: Streamed job state exposes live progress
The server SHALL update job state from structured bridge progress lines so clients can observe streaming progress.

- Each committed window SHALL produce a machine-readable progress line carrying committed samples, window start/end frames, DiT seconds, decoder seconds and whether first PCM was produced.
- Job JSON SHALL include `streaming`, `committedSeconds`, `windowsRendered`, `firstAudioSeconds` and `streamBufferSeconds`; `committedSeconds` is monotonic and never exceeds flushed PCM on disk.
- PCM SHALL be flushed before the matching progress line is written so reads clamped to `committedSeconds` never see unflushed data.

#### Scenario: Progress updates while running
- **WHEN** a window is committed
- **THEN** `GET /api/jobs/{id}` and the job list show the increased `committedSeconds` and window timing fields while state remains `running`

#### Scenario: Cancelled streaming job keeps committed audio
- **WHEN** a running streamed job is cancelled
- **THEN** generation stops, committed PCM and the checkpoint are kept, job state becomes `cancelled`, and the committed audio is playable

#### Scenario: Failed streaming job keeps committed prefix
- **WHEN** a streamed job fails after at least one window was committed
- **THEN** already committed audio stays readable and the job error names the failing window or stage

### Requirement: Audio and waveform endpoints serve partial then final audio
The server SHALL serve a playable WAV of currently committed audio while a streamed job runs and the mastered WAV after completion.

- While a streamed job runs, `GET /api/jobs/{id}/audio` SHALL return a valid WAV constructed from the committed raw PCM; the response SHALL be streamed in chunks rather than read whole into memory.
- Byte Range requests SHALL be honoured within committed audio; a range beyond committed audio SHALL return 416; after completion ranges cover the full mastered WAV.
- `GET /api/jobs/{id}/waveform` SHALL compute buckets from the committed audio while running (growing as audio commits) and from the mastered WAV after completion.
- After completion the audio URL SHALL serve the mastered 24-bit loudness-normalized WAV.

#### Scenario: Partial audio plays during generation
- **WHEN** a client requests the audio URL of a running streamed job with committed audio
- **THEN** the response is a valid WAV containing exactly the committed samples and is playable in the browser

#### Scenario: Range beyond committed audio is rejected
- **WHEN** a Range request asks past the committed length of a running streamed job
- **THEN** the server responds 416 without waiting for more audio

#### Scenario: Completed job serves mastered audio
- **WHEN** the streamed job completes
- **THEN** the same audio URL serves the final mastered WAV and the waveform reflects the whole song

### Requirement: UI displays and plays streamed audio while running
The egui UI SHALL show streaming progress and let the user listen to a running job.

- The detail view SHALL show a growing waveform, committed duration, buffered lead (committed minus playhead) and window timings while a streamed job runs.
- Play SHALL be enabled as soon as `committedSeconds > 0`; seeking SHALL be clamped to committed audio.
- When playback reaches the buffered end while the job is still running, the UI SHALL show a buffering state and continue from the same position once more audio is committed, without restarting from zero.
- When the job completes, the UI SHALL switch to the mastered audio while preserving the playhead position.

#### Scenario: Play starts before render completes
- **WHEN** the user presses Play on a running streamed job that has committed audio
- **THEN** playback starts from the committed start and the waveform continues to grow

#### Scenario: Underrun during live playback recovers
- **WHEN** the playhead catches up with the buffered end while the job is still running
- **THEN** playback pauses with a buffering indicator and resumes at the same position after the next window commits

#### Scenario: Final audio replaces the provisional stream
- **WHEN** the job completes while the user is listening
- **THEN** the player switches to the mastered WAV and continues at the same playback position
