"""Soft latent boundary masks for segment repaint.

The mask is 1.0 inside the selection and ramps linearly to 0.0 over a
configurable number of frames into the preserved context on each side,
mirroring the ACE-Step soft repaint mask.
"""

from __future__ import annotations

import numpy as np

DEFAULT_FEATHER_FRAMES = 10


def soft_mask(
    total_frames: int, start: int, end: int, feather: int = DEFAULT_FEATHER_FRAMES
) -> np.ndarray:
    """Float32 ``[total_frames]`` mask in ``[0, 1]``."""
    if total_frames <= 0:
        raise ValueError("total frames must be positive")
    if not 0 <= start < end <= total_frames:
        raise ValueError(
            f"invalid mask span [{start}, {end}) for {total_frames} frames"
        )
    if feather < 0:
        raise ValueError("feather frames must be non-negative")
    mask = np.zeros(total_frames, dtype=np.float32)
    mask[start:end] = 1.0
    if feather == 0:
        return mask
    left_start = max(0, start - feather)
    if start > left_start:
        ramp = np.linspace(0.0, 1.0, start - left_start + 2, dtype=np.float32)[1:-1]
        mask[left_start:start] = ramp
    right_end = min(total_frames, end + feather)
    if right_end > end:
        ramp = np.linspace(1.0, 0.0, right_end - end + 2, dtype=np.float32)[1:-1]
        mask[end:right_end] = ramp
    if not np.isfinite(mask).all() or mask.min() < 0.0 or mask.max() > 1.0:
        raise ValueError("mask left the [0, 1] range")
    return mask


def mask_bounds(mask: np.ndarray) -> tuple[int, int]:
    """First and one-past-last frames with a non-zero mask value."""
    active = np.flatnonzero(np.asarray(mask) > 0.0)
    if active.size == 0:
        raise ValueError("mask is empty")
    return int(active[0]), int(active[-1]) + 1
