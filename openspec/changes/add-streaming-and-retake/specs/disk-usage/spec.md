## ADDED Requirements

### Requirement: Disk usage endpoint
The server SHALL expose `GET /api/disk` with current disk usage statistics for managing storage.

- Response SHALL include the runs filesystem's total and free bytes, total bytes used under `runs/`, and a category breakdown: audio/exports, checkpoints, cached tokens & manifests, logs, presets/other.
- Response SHALL include each configured model's on-disk size, and the largest jobs (id, folder bytes, checkpoint bytes, state, hasAudio) sorted by size.
- Values SHALL be computed from the filesystem (missing directories count as zero); errors on the filesystem or a stat failure SHALL return a structured error rather than crashing the server.
- Results MAY be cached for at most 2 seconds; job completion, deletion and any clean operation SHALL invalidate the cache.

#### Scenario: Breakdown reflects on-disk files
- **WHEN** `GET /api/disk` is called after jobs with audio, checkpoints and logs exist
- **THEN** the returned category bytes equal the file sizes on disk and sum to the runs total

#### Scenario: Empty or missing directories count zero
- **WHEN** `runs/` is empty or a category directory does not exist
- **THEN** the endpoint returns 200 with zeros for those categories

#### Scenario: Mutation invalidates cached stats
- **WHEN** a song or checkpoint is deleted and `/api/disk` is called immediately after
- **THEN** the response reflects the reduced usage without waiting for the cache timeout

### Requirement: Top bar disk usage indicator and panel
The UI SHALL show disk usage at the top of the app alongside GPU state and open a detailed panel on click.

- The top bar SHALL include a disk indicator showing used/free space for the runs volume.
- Clicking it SHALL open a panel listing: filesystem total/free, runs breakdown by category, model weight sizes and the largest jobs.
- The panel SHALL support manual refresh and SHALL refresh automatically after any clean or delete action.

#### Scenario: Open disk panel
- **WHEN** the user clicks the disk indicator in the top bar
- **THEN** a panel opens showing the filesystem totals, category breakdown, model sizes and largest jobs

#### Scenario: Stats update after cleanup
- **WHEN** a cleanup or delete completes while the panel is open
- **THEN** the panel and top-bar indicator update to the new usage values

### Requirement: Manage storage from the disk panel
The disk panel SHALL expose the confirmed cleanup actions so disk usage can be managed from one place.

- The panel SHALL offer bulk checkpoint cleaning and per-job checkpoint clean / song delete.
- Each destructive action SHALL require explicit confirmation showing the bytes to be freed.
- Actions on running/queued jobs SHALL be unavailable or rejected with a clear message; errors SHALL be surfaced as a toast and not silently ignored.

#### Scenario: Bulk clean from panel
- **WHEN** the user clicks Clean checkpoints in the panel and confirms the displayed byte total
- **THEN** `POST /api/checkpoints/clean` runs, the freed bytes are reported, and the panel refreshes

#### Scenario: Active job cannot be cleaned from panel
- **WHEN** a job is running or queued
- **THEN** its clean and delete controls are disabled in the panel and any API attempt is rejected
