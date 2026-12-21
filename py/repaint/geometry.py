"""Frame geometry shared by repaint, splice and checkpoint validation.

One latent frame is 1/25 s: 1920 samples of 48 kHz stereo audio.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 48_000
FRAME_RATE = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
LATENT_CHANNELS = 128


def frame_of_sample(sample: int) -> int:
    """Latent frame that owns one sample."""
    if sample < 0:
        raise ValueError("sample must be non-negative")
    return int(sample) // SAMPLES_PER_FRAME


def snap_frame(seconds: float) -> int:
    """Nearest latent frame at or before ``seconds``."""
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError(f"invalid time {seconds!r}")
    return int(np.floor(float(seconds) * FRAME_RATE + 1e-9))


def snap_to_grid(
    frame: int, bpm: float, beats_per_bar: float, subdivision: str = "bar"
) -> int:
    """Nearest beat or bar boundary for a frame index.

    ``bpm`` is beats per minute and ``beats_per_bar`` the meter numerator.
    """
    if (
        not np.isfinite(bpm)
        or bpm <= 0
        or not np.isfinite(beats_per_bar)
        or beats_per_bar <= 0
    ):
        raise ValueError(f"invalid grid bpm={bpm!r} beats={beats_per_bar!r}")
    if subdivision not in ("beat", "bar"):
        raise ValueError("subdivision must be beat or bar")
    span_seconds = 60.0 / bpm * (beats_per_bar if subdivision == "bar" else 1.0)
    span_frames = span_seconds * FRAME_RATE
    return int(round(frame / span_frames) * span_frames)


def snap_even_frame(seconds: float) -> int:
    """Nearest even latent frame at or before ``seconds`` (legacy cut grid)."""
    frame = snap_frame(seconds)
    return frame - (frame % 2)


def validate_selection(
    start_frame: int, end_frame: int, total_frames: int
) -> tuple[int, int]:
    """Check a half-open frame selection against the song length."""
    if total_frames <= 0:
        raise ValueError("song has no latent frames")
    if not 0 <= start_frame < end_frame <= total_frames:
        raise ValueError(
            f"invalid repaint selection [{start_frame}, {end_frame}) for {total_frames} frames"
        )
    return int(start_frame), int(end_frame)


def validate_latents(latent: np.ndarray, name: str = "latent") -> np.ndarray:
    """Require float32 ``[T, 128]`` finite latents; never reshape silently."""
    array = np.asarray(latent)
    if array.ndim != 2 or array.shape[1] != LATENT_CHANNELS:
        raise ValueError(
            f"{name} must be [frames, {LATENT_CHANNELS}], got {array.shape}"
        )
    if array.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def validate_audio(pcm: np.ndarray, name: str = "audio") -> np.ndarray:
    """Require finite ``[samples, 2]`` audio."""
    array = np.asarray(pcm)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"{name} must be [samples, 2], got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def validate_checkpoint_geometry(
    latent: np.ndarray,
    wav_frames: int,
    committed_samples: int,
    sample_rate: int,
    channels: int,
) -> dict:
    """Exact checkpoint/WAV geometry checks for the feasibility gate."""
    validate_latents(latent)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"WAV sample rate {sample_rate} != {SAMPLE_RATE}")
    if channels != 2:
        raise ValueError(f"WAV channels {channels} != 2")
    expected = int(latent.shape[0]) * SAMPLES_PER_FRAME
    if int(wav_frames) != expected:
        raise ValueError(
            f"WAV frames {wav_frames} != latent frames {latent.shape[0]} * {SAMPLES_PER_FRAME}"
        )
    if int(committed_samples) != expected:
        raise ValueError(
            f"checkpoint committed samples {committed_samples} != {expected}"
        )
    return {
        "latent_frames": int(latent.shape[0]),
        "latent_channels": int(latent.shape[1]),
        "samples_per_frame": SAMPLES_PER_FRAME,
        "frame_rate": FRAME_RATE,
        "wav_frames": int(wav_frames),
        "committed_samples": int(committed_samples),
        "sample_rate": sample_rate,
        "channels": channels,
    }
