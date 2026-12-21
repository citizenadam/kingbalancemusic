"""WAV helpers for repaint: float32 read, exact 24-bit write."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import SAMPLE_RATE


def read_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Return ``(pcm float32 [samples, 2], sample_rate, frames)``."""
    import soundfile as sf

    info = sf.info(str(path))
    pcm, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(pcm, dtype=np.float32), int(rate), int(info.frames)


def write_wav24(path: Path, pcm: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    """Write 24-bit PCM; values already on the 24-bit grid round-trip exactly."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(pcm, dtype=np.float64), -1.0, 1.0)
    ints = np.rint(clipped * 8388608.0).astype(np.int32)
    sf.write(str(path), ints << 8, rate, format="WAV", subtype="PCM_24")
