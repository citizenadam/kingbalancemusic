"""Waveform-level splice for segment repaint.

The generated span is gain-matched to the surrounding song, crossfaded with
equal-power ramps at both edges, and every sample outside the selection is
copied unchanged from the original waveform.
"""

from __future__ import annotations

import numpy as np

from .geometry import validate_audio

FADE_DEFAULT_TRANSIENT = 0.015
FADE_DEFAULT_SUSTAINED = 0.04
GAIN_WINDOW_SECONDS = 0.1
SILENCE_FLOOR = 1e-4
MAX_GAIN_DB = 6.0


def validate_decoded(
    decoded: np.ndarray,
    expected_samples: int,
    sample_rate: int = 48_000,
    channels: int = 2,
) -> np.ndarray:
    """Check decoded stereo audio length, channel count and finiteness."""
    array = np.asarray(decoded)
    if sample_rate != 48_000:
        raise ValueError(f"decoded sample rate {sample_rate} != 48000")
    if array.ndim != 2 or array.shape[1] != channels:
        raise ValueError(
            f"decoded audio must be [samples, {channels}], got {array.shape}"
        )
    if array.shape[0] != expected_samples:
        raise ValueError(
            f"decoded {array.shape[0]} samples != expected {expected_samples}"
        )
    if array.shape[0] == 0:
        raise ValueError("decoded audio is empty")
    if not np.isfinite(array).all():
        raise ValueError("decoded audio contains non-finite samples")
    return array


def nearest_zero_crossing(
    pcm: np.ndarray, edge: int, low: int, high: int, window: int = 480
) -> int:
    """Closest zero crossing of the mono mix to ``edge`` inside ``[low, high)``."""
    lo = max(int(low), int(edge) - int(window))
    hi = min(int(high), int(edge) + int(window))
    if hi <= lo:
        return int(edge)
    mono = np.abs(np.asarray(pcm[lo:hi]).mean(axis=1))
    candidates = np.flatnonzero(mono <= mono.min() + 1e-12)
    return lo + int(candidates[np.argmin(np.abs(candidates + lo - int(edge)))])


def estimate_scale(decoded: np.ndarray, original: np.ndarray, keep: np.ndarray) -> dict:
    """Least-squares decoder-to-WAV scale on a preserved region."""
    dec = np.asarray(decoded)[keep].astype(np.float64).reshape(-1)
    orig = np.asarray(original)[keep].astype(np.float64).reshape(-1)
    denom = float(np.dot(dec, dec))
    if denom <= 0:
        raise ValueError("decoded preserved region is silent; cannot estimate scale")
    scale = float(np.dot(dec, orig) / denom)
    residual = orig - scale * dec
    return {
        "leastSquares": scale,
        "residualRms": float(np.sqrt(np.mean(residual * residual))),
        "originalRms": float(np.sqrt(np.mean(orig * orig))),
    }


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _window(pcm: np.ndarray, start: int, length: int) -> np.ndarray:
    lo = max(0, int(start))
    hi = min(len(pcm), int(start) + int(length))
    if hi <= lo:
        return np.empty((0, pcm.shape[1]), dtype=pcm.dtype)
    return pcm[lo:hi]


def gain_curve(
    length: int, start: int, end: int, left: float, right: float
) -> np.ndarray:
    """Log-linear gain from ``left`` at ``start`` to ``right`` at ``end``."""
    curve = np.ones(length, dtype=np.float64)
    span = max(1, end - start)
    u = np.clip((np.arange(start, end) - start) / span, 0.0, 1.0)
    curve[start:end] = np.exp((1.0 - u) * np.log(left) + u * np.log(right))
    return curve


def match_gain(
    original: np.ndarray,
    generated: np.ndarray,
    a: int,
    b: int,
    fade: int,
    window: int = int(GAIN_WINDOW_SECONDS * 48_000),
    silence_floor: float = SILENCE_FLOOR,
    max_gain_db: float = MAX_GAIN_DB,
) -> dict:
    """Measure and limit left/right seam gain ratios for the generated span."""
    validate_audio(original)
    validate_audio(generated)
    if len(original) != len(generated):
        raise ValueError("original and generated lengths differ")
    if not 0 <= a < b <= len(original):
        raise ValueError("invalid splice span")
    limit = 10.0 ** (max_gain_db / 20.0)

    def ratio(orig_span: np.ndarray, gen_span: np.ndarray) -> tuple[float, float, str]:
        rms_o = _rms(orig_span)
        rms_g = _rms(gen_span)
        if rms_o <= silence_floor or rms_g <= silence_floor:
            return 1.0, 0.0, f"skipped (rms orig={rms_o:.6f} gen={rms_g:.6f})"
        raw = rms_o / rms_g
        applied = float(np.clip(raw, 1.0 / limit, limit))
        return applied, 20.0 * np.log10(raw), ""

    left_orig = _window(original, a - window, window)
    left_gen = _window(generated, a + fade, window)
    right_orig = _window(original, b, window)
    right_gen = _window(generated, b - fade - window, window)
    left, left_db, left_note = ratio(left_orig, left_gen)
    right, right_db, right_note = ratio(right_orig, right_gen)
    return {
        "leftGain": left,
        "rightGain": right,
        "leftRawDb": float(left_db),
        "rightRawDb": float(right_db),
        "leftAppliedDb": float(20.0 * np.log10(left)),
        "rightAppliedDb": float(20.0 * np.log10(right)),
        "leftNote": left_note,
        "rightNote": right_note,
    }


def equal_power_splice(
    original: np.ndarray,
    generated: np.ndarray,
    a: int,
    b: int,
    fade_seconds: float,
    gain: dict | None = None,
) -> np.ndarray:
    """Splice generated ``[a, b)`` into original with equal-power edges.

    Samples outside ``[a, b)`` are copied unchanged from ``original``.
    """
    original = validate_audio(original)
    generated = validate_audio(generated)
    if len(original) != len(generated):
        raise ValueError("original and generated lengths differ")
    if not 0 <= a < b <= len(original):
        raise ValueError("invalid splice span")
    fade = round(float(fade_seconds) * 48_000)
    if fade < 0:
        raise ValueError("crossfade must be non-negative")
    fade = min(fade, (b - a) // 2)

    applied = gain or {"leftGain": 1.0, "rightGain": 1.0}
    curve = gain_curve(
        len(original), a, b, float(applied["leftGain"]), float(applied["rightGain"])
    )
    out = original.copy()
    scaled = generated.astype(np.float64) * curve[:, None]

    if fade == 0:
        out[a:b] = scaled[a:b].astype(np.float32)
    else:
        left_n = np.arange(a, a + fade)
        u = (left_n - a) / fade
        w = np.sin(np.pi * u / 2.0)[:, None]
        out[left_n] = (w * scaled[left_n] + (1.0 - w) * original[left_n]).astype(
            np.float32
        )

        mid_lo = a + fade
        mid_hi = b - fade
        if mid_hi > mid_lo:
            out[mid_lo:mid_hi] = scaled[mid_lo:mid_hi].astype(np.float32)

        right_n = np.arange(b - fade, b)
        u = (right_n - (b - fade)) / fade
        w = np.cos(np.pi * u / 2.0)[:, None]
        out[right_n] = (w * scaled[right_n] + (1.0 - w) * original[right_n]).astype(
            np.float32
        )

    outside = np.ones(len(original), dtype=bool)
    outside[a:b] = False
    if not np.array_equal(out[outside], original[outside]):
        raise AssertionError("splice changed samples outside the selection")
    if not np.isfinite(out).all():
        raise ValueError("spliced output is non-finite")
    return out


def seam_metrics(original: np.ndarray, spliced: np.ndarray, a: int, b: int) -> dict:
    """RMS delta (dB) and peak adjacent-sample discontinuity at both edges."""

    def edge(index: int, before: np.ndarray, after: np.ndarray) -> dict:
        rms_before = _rms(before)
        rms_after = _rms(after)
        delta_db = (
            float(20.0 * np.log10(rms_after / rms_before))
            if rms_before > SILENCE_FLOOR and rms_after > SILENCE_FLOOR
            else None
        )
        jump = (
            float(np.max(np.abs(spliced[index] - spliced[index - 1])))
            if 0 < index < len(spliced)
            else 0.0
        )
        local = np.abs(
            np.diff(
                spliced[max(0, index - 2400) : min(len(spliced), index + 2400)], axis=0
            )
        )
        baseline = float(np.percentile(local, 99.9)) if local.size else 0.0
        return {
            "index": int(index),
            "seconds": index / 48_000.0,
            "rmsDeltaDb": delta_db,
            "peakJump": jump,
            "localBaselineP999": baseline,
            "jumpRatio": (jump / baseline) if baseline > 0 else None,
        }

    window = int(GAIN_WINDOW_SECONDS * 48_000)
    return {
        "atA": edge(
            a,
            spliced[max(0, a - window) : a],
            spliced[a : a + window] if a < len(spliced) else spliced[:0],
        ),
        "atB": edge(b, spliced[b : b + window], spliced[max(0, b - window) : b]),
        "outsideMaxAbsDiff": float(
            np.max(
                np.abs(
                    np.concatenate([spliced[:a], spliced[b:]]).astype(np.float64)
                    - np.concatenate([original[:a], original[b:]]).astype(np.float64)
                )
            )
        )
        if b > a
        else 0.0,
    }
