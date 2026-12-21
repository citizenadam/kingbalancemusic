"""Repaint support shared by the feasibility gate and the studio bridge."""

from .geometry import (
    FRAME_RATE,
    LATENT_CHANNELS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    snap_even_frame,
    snap_frame,
    validate_audio,
    validate_checkpoint_geometry,
    validate_latents,
    validate_selection,
)
from .injection import inject, source_at_time
from .mask import DEFAULT_FEATHER_FRAMES, mask_bounds, soft_mask

__all__ = [
    "DEFAULT_FEATHER_FRAMES",
    "FRAME_RATE",
    "LATENT_CHANNELS",
    "SAMPLES_PER_FRAME",
    "SAMPLE_RATE",
    "inject",
    "mask_bounds",
    "snap_even_frame",
    "snap_frame",
    "soft_mask",
    "source_at_time",
    "validate_audio",
    "validate_checkpoint_geometry",
    "validate_latents",
    "validate_selection",
]
