## ADDED Requirements

### Requirement: Cut-point retake creates a child job
The server SHALL expose `POST /api/jobs/{id}/retake` taking `{cutSeconds, seed?}` and SHALL create a new child job that regenerates the song from the cut forward.

- The parent SHALL be in a completed, paused or cancelled state and SHALL have a checkpoint; queued/running parents are rejected with an explicit error.
- `cutSeconds` SHALL be within the parent's committed duration and SHALL be snapped to an even 25 fps frame (0.08 s grid, rounded down); the aligned value is stored and echoed in the child.
- When `seed` is omitted, the child SHALL receive a seed different from the parent's; an explicit non-negative seed is accepted as given.
- The child SHALL inherit the parent's caption, lyrics, plan, condition, model, DiT steps, sampler, shift and loudness target.
- The response SHALL be `201` with the created child job, and the parent's audio, tokens and checkpoint SHALL remain unchanged.

#### Scenario: Valid retake creates a queued child
- **WHEN** the user posts a valid `cutSeconds` for a completed job with a checkpoint
- **THEN** a new child job is created in `queued` state with `retakeOf` set to the parent id, `cutSeconds` aligned to the 0.08 s grid, and a new default seed

#### Scenario: Cut outside committed audio is rejected
- **WHEN** `cutSeconds` is negative or beyond the parent's committed duration
- **THEN** the server responds 400 with an error and no job is created

#### Scenario: Parent without checkpoint is rejected
- **WHEN** a retake is requested for a job whose checkpoint was cleaned or never existed
- **THEN** the server responds 400 naming the missing checkpoint and no job is created

#### Scenario: Running parent is rejected
- **WHEN** a retake is requested while the parent job is queued or running
- **THEN** the server responds 400 telling the user to wait for or cancel the job first

### Requirement: Child preserves the prefix and regenerates the suffix
A retake child SHALL contain the parent's audio up to the cut unchanged, then regenerated audio from the cut onward using the parent's plan and token prefix.

- Samples before the cut SHALL equal the parent's committed samples.
- Regeneration SHALL resume from the parent's saved music-token cursor at the cut frame with the parent's condition and plan, and SHALL continue with the child seed.
- Audio immediately after the cut MAY crossfade from the parent's previous audio over at most one 256-frame (10.24 s) context window before the new render owns the signal.
- The child SHALL stream progressively like any new job (first window, then hop windows) and finalize into a mastered `song.wav`.

#### Scenario: Prefix audio is byte-identical
- **WHEN** a retake child reaches the cut in its output
- **THEN** samples before the cut match the parent's committed audio for that range and a transition occurs from the cut onward

#### Scenario: Child streams and finalizes
- **WHEN** the retake child runs
- **THEN** it commits windows progressively, ends `complete`, and produces both `song.wav` and its own checkpoint

### Requirement: Child jobs are self-contained
A retake child SHALL own all audio, token and latent state needed to play, re-render and be retaken again.

- Deleting or cleaning the parent SHALL NOT affect the child's playback, exports or retake ability.
- A retake child SHALL itself be retakable, forming a lineage chain recorded through `retakeOf`.

#### Scenario: Deleting the parent leaves the child intact
- **WHEN** the user deletes the parent job after a retake child completed
- **THEN** the child remains playable, exportable and retakable

#### Scenario: Chained retake
- **WHEN** a retake is requested on a completed retake child
- **THEN** a grandchild job is created with `retakeOf` pointing at the child and preserves the child's prefix up to the new cut

### Requirement: Retake provenance and UI controls
The UI SHALL let the user pick a cut position and start a retake, and SHALL show retake lineage.

- The waveform SHALL allow placing a cut marker inside committed audio; the Retake action SHALL be enabled only when the job is finished and has a checkpoint, and otherwise explain why it is disabled.
- The child detail view SHALL display "retake of <parent> at <seconds>s"; the parent detail view SHALL list its retake children.
- Executed provenance SHALL record `retakeOf`, `cutSeconds`, aligned frame, seed and streaming mode.

#### Scenario: Cut marker drives retake request
- **WHEN** the user sets the cut marker at 42.3 s on a completed song and clicks Retake
- **THEN** the client posts `cutSeconds: 42.3` and selects the newly created child job

#### Scenario: Retake disabled without checkpoint
- **WHEN** a job has no checkpoint
- **THEN** the Retake action is disabled and shows that the checkpoint was cleaned

### Requirement: Experimental score retake and given-score generation
Score-based editing SHALL be available only when the server's experimental score-edit flag is enabled, because the king-* checkpoints were fine-tuned in no-ABC mode.

- With the flag enabled, a retake request SHALL accept `abcPrefix` for a job that was generated with an ABC score; the prefix MUST be a complete-bar prefix of that stored score (ending at a bar boundary) or the request is rejected before any job is created; the child reuses the parent's plan and regenerates score and audio from that prefix.
- With the flag enabled, generate requests SHALL accept `score` (ABC notation) plus `scoreSemitones` (−12..12) and `scoreOctaves` (−2..2); the score MUST contain a `K:` header and at least one complete bar, and transpositions are applied before storing the score with the job.
- With the flag disabled, score-edit fields SHALL be rejected with an explicit error and the UI SHALL hide or disable those controls.
- Jobs produced through score editing SHALL be marked experimental in provenance.

#### Scenario: Flag disabled rejects score edits
- **WHEN** a request carries `abcPrefix` or `score` while the experimental flag is off
- **THEN** the server responds 400 explaining that score editing is experimental and disabled

#### Scenario: Incomplete bar prefix is rejected
- **WHEN** `abcPrefix` ends mid-bar on an ABC-enabled job
- **THEN** the server responds 400 naming the bar-boundary requirement and creates no job

#### Scenario: Given score generates a song
- **WHEN** the flag is on and a request provides a valid score with transposition
- **THEN** the stored score is transposed and the job plans and generates with it, marked experimental
