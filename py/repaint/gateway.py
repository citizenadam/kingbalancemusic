#!/usr/bin/env python3
"""Phase 1 feasibility gate for in-place segment repaint.

Loads one finished studio song (WAV + checkpoint), validates exact geometry,
then compares a same-seed control diffusion with a source/mask repaint on a
transient and a sustained region. Writes a JSON report with latent, splice and
seam metrics before any UI wiring.

Usage:
    .venv/bin/python py/repaint/gateway.py --job-dir runs/jobs/<id>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "py") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "py"))

from repaint.audio_io import read_wav, write_wav24
from repaint.geometry import (
    FRAME_RATE,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    validate_checkpoint_geometry,
    validate_selection,
)
from repaint.mask import DEFAULT_FEATHER_FRAMES, soft_mask
from repaint.sampling import latent_metrics, sample_control, sample_repaint
from repaint.splice import equal_power_splice, estimate_scale, match_gain, seam_metrics

CROSSFADES = (0.0, 0.015, 0.05)
OUTSIDE_MSE_MAX = 1e-6
OUTSIDE_COSINE_MIN = 0.99999
RESPONSE_REL_MSE_MIN = 1e-3
RESPONSE_COSINE_MAX = 0.9995
SEAM_RMS_DB_MAX = 2.0
SEAM_JUMP_RATIO_MAX = 1.5
SEAM_JUMP_ABS_MAX = 0.02


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Flash repaint feasibility gate")
    p.add_argument("--job-dir", type=Path, help="finished studio job directory")
    p.add_argument(
        "--checkpoint", type=Path, help="checkpoint.npz (overrides --job-dir)"
    )
    p.add_argument("--wav", type=Path, help="song WAV (overrides --job-dir)")
    p.add_argument(
        "--model-dir", type=Path, default=REPO_ROOT / "models" / "king-balance-preview"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--sampler", default="euler", choices=("euler", "midpoint"))
    p.add_argument("--feather-frames", type=int, default=DEFAULT_FEATHER_FRAMES)
    p.add_argument("--region-seconds", type=float, default=3.0)
    p.add_argument(
        "--transient-start",
        type=float,
        help="override transient region start (seconds)",
    )
    p.add_argument(
        "--sustained-start",
        type=float,
        help="override sustained region start (seconds)",
    )
    p.add_argument("--crossfades", default=",".join(str(v) for v in CROSSFADES))
    p.add_argument(
        "--report",
        type=Path,
        help="JSON report path (default: <job-dir>/repaint_gate.json)",
    )
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/opencode/repaint-gate"))
    p.add_argument(
        "--no-decode",
        action="store_true",
        help="latent metrics only (no decoder/splice)",
    )
    p.add_argument(
        "--recheck", type=Path, help="recompute the decision of an existing report"
    )
    return p.parse_args(argv)


def frame_features(pcm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = len(pcm) // SAMPLES_PER_FRAME
    if frames < 2:
        raise ValueError("song is too short for context selection")
    mono = (
        pcm[: frames * SAMPLES_PER_FRAME]
        .reshape(frames, SAMPLES_PER_FRAME, 2)
        .mean(axis=2)
    )
    rms = np.sqrt(np.mean(np.square(mono, dtype=np.float64), axis=1)).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(mono, axis=1)).astype(np.float32)
    flux = np.zeros(frames, dtype=np.float32)
    flux[1:] = np.maximum(0.0, np.diff(spectrum, axis=0)).sum(axis=1)
    return rms, flux


def select_regions(
    rms: np.ndarray,
    flux: np.ndarray,
    length_frames: int,
    transient_start: float | None = None,
    sustained_start: float | None = None,
) -> dict:
    total = len(rms)
    if length_frames < 2 or length_frames >= total:
        raise ValueError(
            f"region of {length_frames} frames does not fit {total} frames"
        )
    margin = min(FRAME_RATE, (total - length_frames) // 2)
    lo = margin
    hi = total - length_frames - margin + 1
    if hi <= lo:
        lo, hi = 0, total - length_frames + 1
    sums = np.convolve(flux.astype(np.float64), np.ones(length_frames), mode="valid")
    energy = np.convolve(rms.astype(np.float64), np.ones(length_frames), mode="valid")
    if transient_start is not None:
        a = int(np.floor(transient_start * FRAME_RATE))
        if not lo <= a < hi:
            raise ValueError(
                f"transient start {transient_start}s is outside the selectable range"
            )
        transient = a
    else:
        transient = int(np.argmax(sums[lo:hi]) + lo)
    if sustained_start is not None:
        b = int(np.floor(sustained_start * FRAME_RATE))
        if not lo <= b < hi:
            raise ValueError(
                f"sustained start {sustained_start}s is outside the selectable range"
            )
        sustained = b
    else:
        median_energy = np.median(energy[lo:hi])
        valid = (
            np.flatnonzero(energy[lo:hi] >= 0.5 * median_energy)
            if median_energy > 0
            else np.arange(hi - lo)
        )
        if valid.size == 0:
            valid = np.arange(hi - lo)
        sustained = int(valid[np.argmin(sums[lo:hi][valid])] + lo)
    return {
        "transient": {
            "startFrame": transient,
            "endFrame": transient + length_frames,
            "fluxScore": float(sums[transient]),
        },
        "sustained": {
            "startFrame": sustained,
            "endFrame": sustained + length_frames,
            "fluxScore": float(sums[sustained]),
        },
        "lengthFrames": int(length_frames),
        "selectableRange": [int(lo), int(hi)],
    }


def geometry_report(
    latent: np.ndarray, pcm: np.ndarray, rate: int, committed: int
) -> dict:
    return validate_checkpoint_geometry(latent, len(pcm), committed, rate, pcm.shape[1])


def resolve_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    checkpoint = args.checkpoint
    wav = args.wav
    if args.job_dir is not None:
        job = args.job_dir.resolve()
        if checkpoint is None:
            candidates = [job / "checkpoint.npz", job / "output" / "checkpoint.npz"]
            checkpoint = next((p for p in candidates if p.is_file()), candidates[0])
        if wav is None:
            candidates = [job / "output" / "001" / "song.wav", job / "001" / "song.wav"]
            wav = next((p for p in candidates if p.is_file()), candidates[0])
    if checkpoint is None or wav is None:
        raise SystemExit("provide --job-dir or both --checkpoint and --wav")
    if not checkpoint.is_file():
        raise SystemExit(f"missing checkpoint: {checkpoint}")
    if not wav.is_file():
        raise SystemExit(f"missing WAV: {wav}")
    return checkpoint, wav


def run(args: argparse.Namespace) -> dict:
    import torch
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.backend.pytorch.dit_noise import seeded_noise
    from studio_generate import load_checkpoint

    checkpoint_path, wav_path = resolve_inputs(args)
    checkpoint = load_checkpoint(checkpoint_path)
    latent = checkpoint["latent"]
    meta = checkpoint["metadata"]
    pcm, rate, frames = read_wav(wav_path)
    geometry = geometry_report(latent, pcm, rate, int(meta.get("committed_samples", 0)))

    condition = dict(meta.get("condition") or {})
    if not condition:
        condition = {
            "caption": str(meta.get("caption") or ""),
            "lyrics": str(meta.get("lyrics") or ""),
            "duration_seconds": frames / SAMPLE_RATE,
        }
    tokens = [int(t) for t in checkpoint["music_tokens"]]
    if len(tokens) != latent.shape[0]:
        raise SystemExit(
            f"music tokens {len(tokens)} != latent frames {latent.shape[0]} (gate requires exact)"
        )

    rms, flux = frame_features(pcm)
    length_frames = max(2, round(args.region_seconds * FRAME_RATE))
    selections = select_regions(
        rms, flux, length_frames, args.transient_start, args.sustained_start
    )

    print(f"[gate] checkpoint={checkpoint_path}", flush=True)
    print(f"[gate] wav={wav_path} frames={frames} latent={latent.shape}", flush=True)
    print(f"[gate] geometry={json.dumps(geometry)}", flush=True)
    print(f"[gate] selections={json.dumps(selections)}", flush=True)

    device = torch.device(args.device)
    dit = AceMusicFlashDiT(args.model_dir.resolve() / "dit", device)
    decoder = None
    if not args.no_decode:
        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

        decoder = AceMusicFlashAudioDecoder(
            args.model_dir.resolve() / "decoder", device
        )

    noise = seeded_noise(latent.shape[0], args.seed).float().cpu().numpy()
    if noise.shape != latent.shape:
        raise SystemExit(f"seeded noise shape {noise.shape} != latent {latent.shape}")

    crossfades = [float(v) for v in str(args.crossfades).split(",") if v.strip()]
    report: dict = {
        "jobDir": str(args.job_dir.resolve()) if args.job_dir else None,
        "checkpoint": str(checkpoint_path.resolve()),
        "wav": str(wav_path.resolve()),
        "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "steps": args.steps,
        "sampler": args.sampler,
        "featherFrames": args.feather_frames,
        "conditionKeys": sorted(condition.keys()),
        "geometry": geometry,
        "selections": selections,
        "runs": {},
        "checks": {},
        "informational": {},
        "reasons": [],
    }

    saved_scale = None
    if meta.get("pcm_scale") is not None and meta.get("wav_gain") is not None:
        saved_scale = float(meta["pcm_scale"]) * float(meta["wav_gain"])

    for name in ("transient", "sustained"):
        start = int(selections[name]["startFrame"])
        end = int(selections[name]["endFrame"])
        validate_selection(start, end, latent.shape[0])
        print(
            f"[gate] {name}: [{start}, {end}) frames = {start / FRAME_RATE:.2f}-{end / FRAME_RATE:.2f}s",
            flush=True,
        )
        hard = np.zeros(latent.shape[0], dtype=bool)
        hard[start:end] = True
        soft = soft_mask(latent.shape[0], start, end, args.feather_frames)
        outside = soft == 0.0
        run_started = time.perf_counter()
        control = sample_control(
            dit, condition, tokens, noise, args.steps, args.sampler
        )
        repaint = sample_repaint(
            dit,
            condition,
            tokens,
            latent,
            soft,
            noise,
            args.steps,
            args.sampler,
            hard_mask=hard,
        )
        entry: dict = {
            "selection": {
                "startFrame": start,
                "endFrame": end,
                "startSeconds": start / FRAME_RATE,
                "endSeconds": end / FRAME_RATE,
            },
            "latentOutside": latent_metrics(latent, repaint["latent"], outside),
            "responseInside": latent_metrics(control, repaint["latent"], hard),
            "controlVsSourceInside": latent_metrics(latent, control, hard),
            "nfe": repaint["nfe"],
            "seconds": round(time.perf_counter() - run_started, 2),
        }
        key = f"{name}"
        report["checks"][f"{key}.outsideAdherence"] = (
            entry["latentOutside"]["mse"] <= OUTSIDE_MSE_MAX
            and (entry["latentOutside"]["cosine"] or 0.0) >= OUTSIDE_COSINE_MIN
        )
        entry["responseRelMse"] = float(
            np.sum(
                (repaint["latent"].astype(np.float64) - control.astype(np.float64)) ** 2
            )
            / (np.sum(control.astype(np.float64) ** 2) + 1e-12)
        )
        report["checks"][f"{key}.conditioningResponse"] = entry[
            "responseRelMse"
        ] >= RESPONSE_REL_MSE_MIN or (
            entry["responseInside"]["cosine"] is not None
            and entry["responseInside"]["cosine"] <= RESPONSE_COSINE_MAX
        )

        if decoder is not None:
            with torch.no_grad():
                decoded = (
                    decoder.decode(torch.as_tensor(repaint["latent"], device=device))
                    .float()
                    .cpu()
                    .numpy()
                )
            if decoded.shape != (frames, 2):
                raise SystemExit(
                    f"decoder returned {decoded.shape}, expected {(frames, 2)}"
                )
            if not np.isfinite(decoded).all():
                raise SystemExit("decoder returned non-finite samples")
            keep = np.zeros(frames, dtype=bool)
            keep[: max(0, start * SAMPLES_PER_FRAME - SAMPLES_PER_FRAME)] = True
            keep[min(frames, end * SAMPLES_PER_FRAME + SAMPLES_PER_FRAME) :] = True
            scale = estimate_scale(decoded, pcm, keep)
            scale["savedScale"] = saved_scale
            entry["scale"] = scale
            generated = (decoded.astype(np.float64) * scale["leastSquares"]).astype(
                np.float32
            )
            a = start * SAMPLES_PER_FRAME
            b = end * SAMPLES_PER_FRAME
            entry["splices"] = {}
            args.out_dir.mkdir(parents=True, exist_ok=True)
            for fade_seconds in crossfades:
                fade = round(fade_seconds * SAMPLE_RATE)
                gain = match_gain(pcm, generated, a, b, fade)
                spliced = equal_power_splice(pcm, generated, a, b, fade_seconds, gain)
                metrics = seam_metrics(pcm, spliced, a, b)
                clip_lo = max(0, a - 5 * SAMPLE_RATE)
                clip_hi = min(frames, b + 5 * SAMPLE_RATE)
                clip_path = (
                    args.out_dir
                    / f"{checkpoint_path.parent.name}-{name}-fade{fade_seconds:.3f}.wav"
                )
                write_wav24(clip_path, spliced[clip_lo:clip_hi])
                readback, _, _ = read_wav(clip_path)
                original_clip = pcm[clip_lo:clip_hi]
                local_outside = np.ones(len(readback), dtype=bool)
                local_outside[max(0, a - clip_lo) : max(0, b - clip_lo)] = False
                metrics.update(
                    {
                        "fadeSeconds": fade_seconds,
                        "gain": gain,
                        "clipPath": str(clip_path),
                        "readbackOutsideMaxAbsDiff": float(
                            np.max(
                                np.abs(
                                    readback[local_outside].astype(np.float64)
                                    - original_clip[local_outside]
                                )
                            )
                        )
                        if local_outside.any()
                        else 0.0,
                    }
                )
                entry["splices"][f"{fade_seconds:.3f}"] = metrics
                is_final = fade_seconds == crossfades[-1]
                report["checks"][f"{key}.spliceExact.{fade_seconds:.3f}"] = (
                    metrics["outsideMaxAbsDiff"] == 0.0
                )
                rms_ok = all(
                    metrics[edge]["rmsDeltaDb"] is None
                    or abs(metrics[edge]["rmsDeltaDb"]) <= SEAM_RMS_DB_MAX
                    for edge in ("atA", "atB")
                )
                jump_ok = all(
                    metrics[edge]["jumpRatio"] is None
                    or metrics[edge]["jumpRatio"] <= SEAM_JUMP_RATIO_MAX
                    or metrics[edge]["peakJump"] <= SEAM_JUMP_ABS_MAX
                    for edge in ("atA", "atB")
                )
                bucket = (
                    report["checks"] if fade_seconds > 0.0 else report["informational"]
                )
                bucket[f"{key}.seamRms.{fade_seconds:.3f}"] = rms_ok
                bucket[f"{key}.seamJump.{fade_seconds:.3f}"] = jump_ok
                if is_final:
                    entry["listeningClip"] = str(clip_path)
        report["runs"][name] = entry

    return decide(report)


def decide(report: dict) -> dict:
    """Recompute the gate decision; a 0 ms hard cut is diagnostic, not a gate."""
    report.setdefault("informational", {})
    for key in [
        k for k in report["checks"] if k.endswith((".seamRms.0.000", ".seamJump.0.000"))
    ]:
        report["informational"][key] = report["checks"].pop(key)
    objective = all(report["checks"].values())
    report["decision"] = {
        "status": "PASS" if objective else "FAIL",
        "flashWiringAllowed": False,
        "listeningReview": "pending",
        "note": (
            "Objective metrics passed. Flash wiring stays disabled until the transient and sustained clips are listened to and accepted."
            if objective
            else "Objective metrics failed. Halt Flash wiring; implement the ACE-Step 1.5 Repaint fallback."
        ),
        "thresholds": {
            "outsideMseMax": OUTSIDE_MSE_MAX,
            "outsideCosineMin": OUTSIDE_COSINE_MIN,
            "responseRelMseMin": RESPONSE_REL_MSE_MIN,
            "seamRmsDbMax": SEAM_RMS_DB_MAX,
            "seamJumpRatioMax": SEAM_JUMP_RATIO_MAX,
        },
    }
    report["reasons"] = [name for name, ok in report["checks"].items() if not ok]
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.recheck is not None:
        report = json.loads(args.recheck.read_text(encoding="utf-8"))
        report = decide(report)
        args.recheck.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "status": report["decision"]["status"],
                    "report": str(args.recheck),
                    "reasons": report["reasons"],
                },
                indent=2,
            )
        )
        return 0 if report["decision"]["status"] == "PASS" else 1
    report = run(args)
    report_path = args.report
    if report_path is None and args.job_dir is not None:
        report_path = args.job_dir.resolve() / "repaint_gate.json"
    report_path = report_path or (args.out_dir / "repaint_gate.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    decision = report["decision"]
    print(
        json.dumps(
            {
                "status": decision["status"],
                "report": str(report_path),
                "reasons": report["reasons"],
            },
            indent=2,
        )
    )
    return 0 if decision["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
