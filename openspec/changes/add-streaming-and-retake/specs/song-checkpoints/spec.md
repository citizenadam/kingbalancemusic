## ADDED Requirements

### Requirement: Each generation writes a self-contained per-song checkpoint
The bridge SHALL save a per-song checkpoint at `runs/jobs/<id>/checkpoint.npz` containing everything needed to play, resume and retake the song.

- Metadata SHALL include condition, plan text/source, caption, lyrics, seeds, sampling, sampler/steps/shift/loudness settings, window geometry, streaming mode and committed sample count.
- Arrays SHALL include the song latent frames (128 channels, float32), pending boundary PCM (at most one overlap window), and the music-token cursor / LM token ids needed to resume from any even frame.
- The checkpoint SHALL be written atomically (temporary file then rename) and SHALL exist for both streamed and whole-song jobs after completion, and be refreshed periodically while streaming and on cancel/failure after at least one window.
- Restoring a checkpoint SHALL validate array shapes and permit rejection of a corrupt file without affecting audio playback.

#### Scenario: Completed streamed job has checkpoint
- **WHEN** a streamed job reaches `complete`
- **THEN** `checkpoint.npz` exists in the job directory and loads with the full latent, token cursor and committed length

#### Scenario: Whole-song job also has checkpoint
- **WHEN** a non-streaming job reaches `complete`
- **THEN** `checkpoint.npz` exists with the whole-song latent and token cursor so the job is retakable

#### Scenario: Corrupt checkpoint is reported
- **WHEN** a checkpoint file is truncated or has wrong array shapes and a retake is requested
- **THEN** the server rejects the retake with a checkpoint-invalid error while existing audio remains playable

### Requirement: Configurable checkpoint cadence
Checkpoint saves during streaming SHALL follow a configurable cadence with a safe default.

- Generate requests and job JSON SHALL carry `checkpointIntervalSeconds`; the default SHALL be 30 seconds and SHALL NOT be below 1 second.
- Any positive value (including below 1 second, e.g. 0.25 s) SHALL be accepted when explicitly requested; invalid (zero, negative, non-finite or above 3600 s) values SHALL be rejected with an explicit error.
- The stream bridge SHALL write the rolling checkpoint at most once per interval (plus always at completion, cancel or failure), replacing the atomically-written file rather than accumulating snapshots.
- The UI Advanced section SHALL expose presets (5 s, 30 s default) and a custom value; choosing a sub-second value SHALL warn that frequent saves cost disk/I/O and is not recommended as a default.

#### Scenario: Default cadence is 30 seconds
- **WHEN** a generate request omits `checkpointIntervalSeconds`
- **THEN** the job stores 30 seconds and periodic checkpoint writes happen no more often than every 30 s of generation

#### Scenario: Explicit sub-second cadence is allowed
- **WHEN** a request sets `checkpointIntervalSeconds` to 0.5
- **THEN** the job accepts the value and checkpoint writes follow that interval while generation runs

#### Scenario: Invalid cadence is rejected
- **WHEN** a request sets `checkpointIntervalSeconds` to 0, -1 or 5000
- **THEN** the server responds 400 with an explicit range error and no job is created

### Requirement: Checkpoint and job sizes are reported per song
Job API records SHALL expose checkpoint and folder sizes for every job.

- Job JSON SHALL add `hasCheckpoint`, `checkpointBytes` and `dirBytes`; values are derived from the filesystem when jobs load, when artifacts refresh, and after jobs end or are cleaned.
- Jobs without a checkpoint SHALL report `hasCheckpoint: false` and `checkpointBytes: 0`.
- The library table and detail inspector SHALL show the checkpoint size (or "none") and the job folder size in human-readable units.

#### Scenario: Sizes shown for completed job
- **WHEN** jobs are listed
- **THEN** each job row/detail shows its folder size and checkpoint size, matching the on-disk files

#### Scenario: Legacy job without checkpoint
- **WHEN** an existing job predating checkpoints is loaded
- **THEN** it reports `hasCheckpoint: false`, `checkpointBytes: 0` and remains playable, exportable and deletable

### Requirement: Clean checkpoint with confirmation
The system SHALL allow removing only a song's checkpoint after explicit confirmation.

- `DELETE /api/jobs/{id}/checkpoint` SHALL delete `checkpoint.npz` for non-running, non-queued jobs, keep audio, exports, cached tokens, plan and manifest, and return `{freedBytes}`.
- After cleaning, the job SHALL report `hasCheckpoint: false` and `checkpointBytes: 0` and retake SHALL be refused for it.
- The UI SHALL require explicit confirmation showing the bytes to be freed before calling the endpoint; dismissing makes no request.

#### Scenario: Clean removes only the checkpoint
- **WHEN** the user confirms Clean checkpoint on a completed song
- **THEN** the checkpoint file is deleted, reported sizes update, the song still plays and exports, and retake is disabled

#### Scenario: Clean rejected while running
- **WHEN** Clean checkpoint is requested for a queued or running job
- **THEN** the server responds 400 and no files are touched

### Requirement: Delete song with confirmation and size
Deleting a song SHALL remove the entire job folder including its checkpoint and SHALL show the size being freed before confirmation.

- `DELETE /api/jobs/{id}` SHALL reject queued/running jobs, remove the job directory and return `{freedBytes}`.
- The UI SHALL present a confirmation showing total bytes that will be deleted before performing the request.
- Deleting a parent job SHALL NOT delete or break retake children.

#### Scenario: Delete reports freed bytes
- **WHEN** the user confirms deletion of a completed song
- **THEN** the job directory and checkpoint are removed and the response reports the freed byte count

#### Scenario: Parent deletion keeps children
- **WHEN** a parent with completed retake children is deleted
- **THEN** the children remain in the library and remain playable

### Requirement: Bulk checkpoint clean
The system SHALL allow cleaning checkpoints across all finished songs at once with confirmation.

- `POST /api/checkpoints/clean` SHALL remove checkpoints for jobs that have one and are not queued/running, returning `{count, freedBytes}`.
- The UI SHALL ask for confirmation showing the total bytes to be freed before calling the endpoint and SHALL refresh disk statistics afterwards.

#### Scenario: Bulk clean skips active jobs
- **WHEN** bulk clean runs while a job is streaming
- **THEN** the active job's checkpoint is untouched, finished jobs' checkpoints are removed, and the response reports count and freed bytes
