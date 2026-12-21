"""Repaint diffusion loops on the Flash DiT.

The control loop mirrors ``AceMusicFlashDiT.generate`` for text-to-music.
The repaint loop keeps the original song as ``source``, masks the selection
and injects the noised source into the preserved context after every step.
"""

from __future__ import annotations

import numpy as np

from .geometry import validate_latents
from .injection import inject

SUPPORTED_GATE_SAMPLERS = ("euler", "midpoint", "ab3")


def _pad_rows(array: np.ndarray, rows: int, name: str) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if len(array) > rows:
        raise ValueError(
            f"{name} has {len(array)} rows, more than the padded window {rows}"
        )
    if len(array) == rows:
        return array
    if len(array) == 0:
        raise ValueError(f"{name} is empty")
    tail = np.repeat(array[-1:], rows - len(array), axis=0)
    return np.concatenate([array, tail], axis=0)


def _prepare(dit, condition, codes, source, chunk_mask, frames: int):
    import torch

    device = dit.device
    padded = frames + (frames % 2)
    src = torch.as_tensor(
        _pad_rows(source, padded, "source"), dtype=torch.float32, device=device
    )
    code = torch.as_tensor(
        _pad_rows(codes, padded, "codes"), dtype=torch.long, device=device
    )
    mask = torch.as_tensor(
        np.asarray(chunk_mask, dtype=np.int64)[:padded], device=device
    )
    (prompt, lyric), _hits = dit._conditions(condition)
    window = dit.model.prepare_window(src, mask, code, prompt, lyric)
    return src, code, mask, prompt, lyric, window


def _euler_times(steps: int, shift: float):
    from acemusic.backend.pytorch.dit_sampling import euler_times

    return euler_times(steps, shift)


def integrate(
    velocity,
    initial,
    steps: int,
    shift: float,
    sampler: str = "euler",
    after_step=None,
    cancel=None,
):
    """Integrate the flow ODE on the running state, with an optional per-step hook.

    ``velocity(state, t)`` returns the model velocity. ``after_step(state, t_next, index)``
    may return a new state after each solver step (used for repaint injection).
    """
    import torch

    if sampler not in SUPPORTED_GATE_SAMPLERS:
        raise ValueError(
            f"unsupported gate sampler {sampler!r}; use one of {SUPPORTED_GATE_SAMPLERS}"
        )
    from acemusic.solver import ab_weights

    times = _euler_times(steps, shift)
    state = initial
    history: list = []
    for index in range(len(times) - 1):
        if cancel is not None and cancel():
            raise InterruptedError("repaint cancelled")
        t = float(times[index])
        t_next = float(times[index + 1])
        h = t - t_next
        time = torch.tensor([t], device=state.device)
        if sampler == "euler":
            next_state = state - h * velocity(state, time)
        elif sampler == "midpoint":
            k1 = velocity(state, time)
            mid = state - (h / 2.0) * k1
            time_mid = torch.tensor([t - h / 2.0], device=state.device)
            k2 = velocity(mid, time_mid)
            next_state = state - h * k2
        else:
            k1 = velocity(state, time)
            history = [(t, k1), *history[:2]]
            if index == 0:
                mid = state - (h / 2.0) * k1
                time_mid = torch.tensor([t - h / 2.0], device=state.device)
                increment = velocity(mid, time_mid)
            else:
                weights = ab_weights([node for node, _ in history], t, t_next)
                increment = sum(
                    w * v for w, (_, v) in zip(weights, history, strict=True)
                )
            next_state = state - h * increment
        if not torch.isfinite(next_state).all():
            raise ValueError(
                f"diffusion produced non-finite latents at step {index} (t={t:.4f})"
            )
        state = (
            after_step(next_state, t_next, index)
            if after_step is not None
            else next_state
        )
        if not torch.isfinite(state).all():
            raise ValueError(
                f"diffusion hook produced non-finite latents at step {index} (t_next={t_next:.4f})"
            )
    return state


def sample_control(
    dit, condition, codes, noise, steps: int, sampler: str = "euler", cancel=None
) -> np.ndarray:
    """Text-to-music diffusion with silence source, matching ``generate``."""
    import torch

    if sampler not in SUPPORTED_GATE_SAMPLERS:
        raise ValueError(
            f"unsupported gate sampler {sampler!r}; use one of {SUPPORTED_GATE_SAMPLERS}"
        )
    frames = len(codes)
    padded = frames + (frames % 2)
    silence = dit.silence.repeat(int(np.ceil(padded / len(dit.silence))), 1)[:padded]
    silence_np = silence.detach().float().cpu().numpy()
    chunk_mask = (np.arange(padded) < frames).astype(np.int64)
    src, code, mask, prompt, lyric, window = _prepare(
        dit, condition, codes, silence_np, chunk_mask, frames
    )
    from acemusic.backend.pytorch.dit_noise import seeded_noise  # noqa: F401  (documented seed path)

    eps = _pad_rows(validate_latents(noise, "noise"), padded, "noise")
    initial = torch.as_tensor(eps.copy(), dtype=torch.float32, device=dit.device)

    def velocity(state, time):
        return dit.forward(
            state, src, mask, code, time, prompt, lyric, prepared=window
        ).float()

    xt = integrate(
        velocity, initial, steps, float(dit.settings["shift"]), sampler, cancel=cancel
    )
    return xt[:frames].detach().float().cpu().numpy().astype(np.float32, copy=False)


def sample_repaint(
    dit,
    condition,
    codes,
    source,
    soft_mask,
    noise,
    steps: int,
    sampler: str = "euler",
    hard_mask: np.ndarray | None = None,
    cancel=None,
) -> dict:
    """Repaint the masked span while preserving the rest of the song."""
    import torch

    if sampler not in SUPPORTED_GATE_SAMPLERS:
        raise ValueError(
            f"unsupported gate sampler {sampler!r}; use one of {SUPPORTED_GATE_SAMPLERS}"
        )
    src_np = validate_latents(source, "source")
    frames = src_np.shape[0]
    if len(codes) != frames:
        raise ValueError(f"codes {len(codes)} do not match source frames {frames}")
    weight = np.asarray(soft_mask, dtype=np.float32)
    if weight.shape != (frames,):
        raise ValueError("soft mask does not match source frames")
    padded = frames + (frames % 2)
    weight_p = np.concatenate([weight, np.zeros(padded - frames, dtype=np.float32)])
    if hard_mask is None:
        hard = weight > 0.0
    else:
        hard = np.asarray(hard_mask, dtype=bool)
        if hard.shape != (frames,):
            raise ValueError("hard mask does not match source frames")
    chunk_mask = np.concatenate(
        [hard.astype(np.int64), np.zeros(padded - frames, dtype=np.int64)]
    )
    src, code, mask, prompt, lyric, window = _prepare(
        dit, condition, codes, src_np, chunk_mask, frames
    )
    eps = _pad_rows(validate_latents(noise, "noise"), padded, "noise")
    src_full = _pad_rows(src_np, padded, "source")
    initial = torch.as_tensor(eps.copy(), dtype=torch.float32, device=dit.device)

    def velocity(state, time):
        return dit.forward(
            state, src, mask, code, time, prompt, lyric, prepared=window
        ).float()

    def after_step(state, t_next, _index):
        injected = inject(
            state.detach().float().cpu().numpy(),
            src_full,
            eps,
            t_next,
            weight_p,
        )
        return torch.as_tensor(injected, dtype=torch.float32, device=dit.device)

    xt = integrate(
        velocity,
        initial,
        steps,
        float(dit.settings["shift"]),
        sampler,
        after_step,
        cancel=cancel,
    )
    final = xt[:frames].detach().float().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(final).all():
        raise ValueError("repaint produced non-finite latents")
    return {"latent": final, "nfe": steps, "sampler": sampler, "steps": steps}


def latent_metrics(
    reference: np.ndarray, candidate: np.ndarray, mask: np.ndarray | None = None
) -> dict:
    """MSE and cosine similarity, optionally restricted to a frame mask."""
    ref = validate_latents(reference, "reference").astype(np.float64)
    cand = validate_latents(candidate, "candidate").astype(np.float64)
    if ref.shape != cand.shape:
        raise ValueError("latent shapes differ")
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)
        if keep.shape != (ref.shape[0],):
            raise ValueError("metric mask does not match frames")
        ref = ref[keep]
        cand = cand[keep]
    if ref.size == 0:
        raise ValueError("metric mask selected no frames")
    diff = ref - cand
    mse = float(np.mean(diff * diff))
    denom = float(np.linalg.norm(ref) * np.linalg.norm(cand))
    cosine = float(np.sum(ref * cand) / denom) if denom > 0 else None
    return {"mse": mse, "cosine": cosine, "frames": int(ref.shape[0])}
