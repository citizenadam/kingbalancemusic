"""Step-level source-latent injection for repaint diffusion.

At flow time ``t`` (1 = noise, 0 = clean) the preserved context follows
``z_src(t) = (1 - t) * z_src + t * noise`` and the running state is blended
with it through the soft mask: ``x <- m * x + (1 - m) * z_src(t)``.
"""

from __future__ import annotations

import numpy as np

from .geometry import validate_latents


def _check_time(t: float) -> float:
    value = float(t)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"flow time must be in [0, 1], got {t!r}")
    return value


def source_at_time(source: np.ndarray, noise: np.ndarray, t: float) -> np.ndarray:
    """Noised source ``(1 - t) * source + t * noise`` as a new array."""
    src = validate_latents(source, "source")
    eps = validate_latents(noise, "noise")
    if src.shape != eps.shape:
        raise ValueError(f"source {src.shape} and noise {eps.shape} shapes differ")
    time = _check_time(t)
    out = (1.0 - time) * src.astype(np.float64) + time * eps.astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError("noised source is non-finite")
    return out.astype(np.float32)


def inject(
    state: np.ndarray, source: np.ndarray, noise: np.ndarray, t: float, mask: np.ndarray
) -> np.ndarray:
    """Blend the running state with the noised source at time ``t``.

    Returns a new array; inputs are never modified.
    """
    current = validate_latents(state, "state")
    weight = np.asarray(mask, dtype=np.float32)
    if weight.shape != (current.shape[0],):
        raise ValueError(
            f"mask shape {weight.shape} does not match {current.shape[0]} frames"
        )
    if not np.isfinite(weight).all() or weight.min() < 0.0 or weight.max() > 1.0:
        raise ValueError("mask must be finite and inside [0, 1]")
    z_src = source_at_time(source, noise, t)
    if z_src.shape != current.shape:
        raise ValueError(f"source {z_src.shape} does not match state {current.shape}")
    out = weight[:, None] * current.astype(np.float64) + (
        1.0 - weight[:, None]
    ) * z_src.astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"injected state is non-finite at t={t}")
    return out.astype(np.float32)
