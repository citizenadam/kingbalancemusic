#!/usr/bin/env python3
"""Studio generation bridge around the king-balance-preview batched LM and Flash DiT.

Adds strict parameter validation, plan-only generation, render from an edited plan,
full LM sampling recipes, separate DiT seed, shift override, loudness target, runtime
flags, and an extended manifest recording executed parameters.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import os
import re
import signal
import sys
import threading
import time
import wave
from pathlib import Path

SAMPLE_RATE = 48_000
MAX_COMBINED_CHARS = 3950
VALID_SAMPLERS = ("euler", "ab3", "midpoint")
FRAME_RATE = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE
STREAM_GAIN = 0.45
CHECKPOINT_SCHEMA = 1
DEFAULT_CHECKPOINT_INTERVAL = 5.0
_CANCELLED = threading.Event()


def _request_cancel(_signum, _frame):
    _CANCELLED.set()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--caption", default="")
    p.add_argument("--lyrics", default="")
    p.add_argument("--lm-seed", type=int, default=42)
    p.add_argument("--dit-seed", type=int, default=None)
    p.add_argument("--devices", default="cuda:0")
    p.add_argument("--dit-steps", type=int, default=15)
    p.add_argument("--dit-sampler", default="ab3")
    p.add_argument("--dit-shift", type=float, default=None)
    p.add_argument("--max-duration", type=float, default=340.0)
    p.add_argument("--max-music-tokens", type=int, default=8500)
    p.add_argument("--context", type=int, default=10240)
    p.add_argument("--max-abc-tokens", type=int, default=8192)
    p.add_argument("--use-plan", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-abc", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--sampling-json", default=None)
    p.add_argument("--music-temperature", type=float, default=None)
    p.add_argument("--loudness-target", type=float, default=-16.0)
    p.add_argument("--precision", default="")
    p.add_argument("--attention", default="")
    p.add_argument("--kernel-flags", default="")
    p.add_argument("--offload-mode", default="")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--plan-out", type=Path, default=None)
    p.add_argument("--plan-input", type=Path, default=None)
    p.add_argument("--stream", action="store_true")
    p.add_argument("--checkpoint-interval", type=float, default=DEFAULT_CHECKPOINT_INTERVAL)
    p.add_argument("--retake-from", type=Path, default=None)
    p.add_argument("--cut-seconds", type=float, default=None)
    p.add_argument("--abc-prefix-file", type=Path, default=None)
    p.add_argument("--score-input", type=Path, default=None)
    p.add_argument("--repaint-edit", action="store_true")
    p.add_argument("--repaint-from", type=Path, default=None)
    p.add_argument("--snap-to-beat", action="store_true")
    p.add_argument("--start-seconds", type=float, default=None)
    p.add_argument("--end-seconds", type=float, default=None)
    p.add_argument("--repaint-latent-crossfade-frames", type=int, default=10)
    p.add_argument("--repaint-wav-crossfade", type=float, default=None)
    p.add_argument("--zero-crossing-snap", action="store_true")
    p.add_argument("--regenerate-tokens", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--edit-id", default=None)
    return p.parse_args()


def validate_sampling(raw: str | None) -> dict:
    from acemusic.options import SAMPLING_DEFAULTS, SAMPLING_RANGES

    out = copy.deepcopy(SAMPLING_DEFAULTS)
    if raw:
        data = json.loads(raw)
        for stage in ("plan", "abc", "music"):
            for key, value in (data.get(stage) or {}).items():
                if key not in SAMPLING_RANGES:
                    raise ValueError(f"unknown sampling field: {stage}.{key}")
                low, high = SAMPLING_RANGES[key]
                v = float(value)
                if not low <= v <= high:
                    raise ValueError(f"sampling {stage}.{key} must be between {low} and {high}")
                if isinstance(out[stage][key], int):
                    if not v.is_integer():
                        raise ValueError(f"sampling {stage}.{key} must be a whole number")
                    v = int(v)
                out[stage][key] = v
    return out


def clean_caption(text: str) -> str:
    return re.sub(r"[\r\n\u2028\u2029]+", " ", str(text or "")).strip()[:512]


def clean_lyrics(text: str) -> str:
    s = str(text or "")
    if "\\n" in s and "\n" not in s:
        s = s.replace("\\n", "\n")
    return s.replace("\u2028", "\n").replace("\u2029", "\n").strip()


def prepare_prompt(caption: str, lyrics: str) -> tuple[str, str, bool]:
    cap = clean_caption(caption)
    lyr = clean_lyrics(lyrics)
    inst = (not lyr) or lyr.lower() in ("[instrumental]", "instrumental")
    if inst:
        return cap, "[Instrumental]", True
    if len(cap) + len(lyr) > MAX_COMBINED_CHARS:
        avail = max(64, MAX_COMBINED_CHARS - len(cap) - 16)
        kept, cur = [], 0
        for line in lyr.splitlines():
            add = len(line) + (1 if kept else 0)
            if cur + add > avail:
                break
            kept.append(line)
            cur += add
        lyr = "\n".join(kept).strip() or lyr[:avail].strip()
    return cap, lyr, False


def valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() == SAMPLE_RATE
    except Exception:
        return False


def job_checkpoint_path(output_dir: Path) -> Path:
    out = output_dir.resolve()
    if out.name == "output":
        return out.parent / "checkpoint.npz"
    return out / "checkpoint.npz"


def save_checkpoint(path: Path, metadata: dict, latent, pending_pcm, music_ids, music_tokens) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata)
    meta["schema"] = CHECKPOINT_SCHEMA
    tmp = path.with_name(path.stem + f".tmp.{os.getpid()}.npz")
    np.savez(
        tmp,
        metadata=np.array(json.dumps(meta, ensure_ascii=False)),
        latent=np.asarray(latent, dtype=np.float32),
        pending_pcm=np.asarray(pending_pcm, dtype=np.float32),
        music_ids=np.asarray(music_ids, dtype=np.int32),
        music_tokens=np.asarray(music_tokens, dtype=np.int32),
    )
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> dict:
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    try:
        with np.load(path, allow_pickle=False) as data:
            required = ("metadata", "latent", "pending_pcm", "music_ids", "music_tokens")
            missing = [k for k in required if k not in data.files]
            if missing:
                raise ValueError(f"checkpoint missing arrays {missing}")
            metadata = json.loads(str(data["metadata"].item()))
            latent = np.asarray(data["latent"], dtype=np.float32)
            pending = np.asarray(data["pending_pcm"], dtype=np.float32)
            music_ids = [int(x) for x in np.asarray(data["music_ids"]).reshape(-1)]
            music_tokens = [int(x) for x in np.asarray(data["music_tokens"]).reshape(-1)]
    except Exception as exc:
        raise ValueError(f"invalid checkpoint {path}: {exc}") from exc
    if not isinstance(metadata, dict) or metadata.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"invalid checkpoint metadata schema in {path}")
    if latent.ndim != 2 or latent.shape[1] != 128:
        raise ValueError(f"invalid checkpoint latent shape {latent.shape}")
    if pending.ndim != 2 or pending.shape[1] != 2:
        raise ValueError(f"invalid checkpoint pending PCM shape {pending.shape}")
    committed = int(metadata.get("committed_samples", 0))
    if not 0 <= committed <= latent.shape[0] * SAMPLES_PER_FRAME:
        raise ValueError("checkpoint committed samples exceed saved latent")
    if not np.isfinite(latent).all() or not np.isfinite(pending).all():
        raise ValueError("checkpoint contains non-finite values")
    if len(music_tokens) > latent.shape[0]:
        raise ValueError("checkpoint has more music tokens than latent frames")
    metadata = dict(metadata)
    metadata["committed_samples"] = committed
    return {
        "metadata": metadata,
        "latent": latent,
        "pending_pcm": pending,
        "music_ids": music_ids,
        "music_tokens": music_tokens,
    }


def load_parent_pcm(parent_dir: Path, end_samples: int):
    import numpy as np

    song_candidates = [
        parent_dir / "output" / "001" / "song.wav",
        parent_dir / "001" / "song.wav",
    ]
    raw_candidates = [
        parent_dir / "output" / "001" / "stream.f32",
        parent_dir / "001" / "stream.f32",
    ]
    song = next((p for p in song_candidates if p.is_file()), song_candidates[0])
    raw = next((p for p in raw_candidates if p.is_file()), raw_candidates[0])
    if song.is_file():
        import soundfile as sf

        with sf.SoundFile(str(song)) as handle:
            if handle.samplerate != SAMPLE_RATE or handle.channels != 2:
                raise ValueError("parent audio format mismatch")
            if len(handle) < end_samples:
                raise ValueError("parent audio is shorter than the requested prefix")
            handle.seek(0)
            audio = handle.read(end_samples, dtype="float32", always_2d=True)
        return np.ascontiguousarray(audio, dtype=np.float32)
    if raw.is_file():
        count = raw.stat().st_size // 8
        if count < end_samples:
            raise ValueError("parent committed stream is shorter than the requested prefix")
        mapping = np.memmap(raw, dtype="<f4", mode="r", shape=(count, 2))
        return np.array(mapping[:end_samples], dtype=np.float32)
    raise ValueError(f"parent has no audio in {parent_dir}")


def write_wav_exact(pcm, destination: Path) -> float:
    import numpy as np

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    with wave.open(str(tmp), "wb") as output:
        output.setparams((2, 3, SAMPLE_RATE, 0, "NONE", "not compressed"))
        for start in range(0, len(pcm), SAMPLE_RATE * 4):
            chunk = np.clip(np.asarray(pcm[start : start + SAMPLE_RATE * 4], dtype=np.float32), -1.0, 1.0)
            ints = np.rint(chunk * 8388608.0).clip(-8388608, 8388607).astype("<i4")
            output.writeframesraw(ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    os.replace(tmp, destination)
    return 1.0


class LMWorker:
    def __init__(self, model_dir: Path, devices: list[str], context: int):
        from acemusic.lm import contract
        from acemusic.lm.stages import completed_abc_prefix
        from transformers import AutoTokenizer

        script_dir = model_dir / "inference"
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))
        from batched_nanovllm import MultiGPUBatchedNanoVLLMPool

        self.contract = contract
        self.completed_abc_prefix = completed_abc_prefix
        lm_dir = model_dir / "lm"
        tokenizer = AutoTokenizer.from_pretrained(lm_dir, extra_special_tokens={})
        first, last = contract.validate_music_tokenizer(tokenizer)
        think_id = int(tokenizer.convert_tokens_to_ids("</think>"))
        text_limit = int(tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        stops = contract.stop_token_ids(tokenizer)
        cot_stops = contract.cot_stop_token_ids(tokenizer)
        abc_gt_ids = {int(tid) for tok, tid in tokenizer.get_vocab().items() if ">" in tok}
        self.pool = MultiGPUBatchedNanoVLLMPool(
            lm_dir,
            tokenizer,
            devices=[devices[0]],
            batch_size=1,
            context=context,
            first_music_id=first,
            last_music_id=last,
            think_id=think_id,
            text_limit=text_limit,
            stops=stops,
            cot_stops=cot_stops,
            abc_gt_ids=abc_gt_ids,
        )
        self.worker = self.pool.workers[0]
        self.tokenizer = tokenizer

    def close(self) -> None:
        import torch

        self.pool = None
        gc.collect()
        torch.cuda.empty_cache()

    def _chat(self, caption: str, lyrics: str, use_abc: bool) -> tuple[str, str]:
        users = self.contract.prepare_user_prompt(caption, lyrics)
        chat = self.contract.build_chat_prompt(users + f"\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}")
        return users, chat

    def sample_plan(
        self,
        caption: str,
        lyrics: str,
        seed: int,
        max_duration: float,
        sampling: dict,
        use_plan: bool,
    ) -> tuple[str, dict, dict]:
        import torch

        contract = self.contract
        worker = self.worker
        _, chat = self._chat(caption, lyrics, False)
        if not use_plan:
            dur = float(max_duration)
            condition = {
                "caption": caption,
                "lyrics": lyrics,
                "duration_seconds": dur,
                "bpm": None,
                "timesignature": None,
                "keyscale": None,
                "vocal_language": None,
                "caption_source": "user_input",
            }
            return "<think>\n\n</think>", condition, {"duration": dur}

        plan_prefix = worker._encode(chat)
        with worker.lock, torch.cuda.device(worker.device):
            raw = worker._sample_stage_batch(
                [plan_prefix], [[]], stage="plan", recipe=sampling["plan"], limits=[1024], seeds=[seed]
            )[0]
            attempt = 0
            while True:
                ids, _, stop = raw
                if stop == worker.think_id and (not ids or ids[-1] != worker.think_id):
                    ids.append(worker.think_id)
                try:
                    text, complete = contract.extract_cot(worker._decode(ids))
                    if not complete:
                        raise ValueError("Plan did not close </think>")
                    meta = contract.parse_cot_metadata(text)
                    _, dur = contract.automatic_code_generation_budget(meta, units_per_second=1)
                    dur = min(float(dur), max_duration)
                    if dur != contract.inferred_duration_seconds(meta, units_per_second=1):
                        text = contract.replace_cot_duration(text, dur, units_per_second=1)
                        meta = contract.parse_cot_metadata(text)
                    break
                except (ValueError, TypeError):
                    attempt += 1
                    if attempt >= 5:
                        dur = min(180.0, max_duration)
                        text = f"<think>\ncaption: {caption}\nduration: {int(dur)}\n</think>"
                        meta = {"caption": caption, "duration": dur}
                        dur = float(int(dur))
                        break
                    raw = worker._sample_stage_batch(
                        [plan_prefix],
                        [[]],
                        stage="plan",
                        recipe=sampling["plan"],
                        limits=[1024],
                        seeds=[contract.cot_retry_seed(seed, attempt)],
                    )[0]
        condition = {
            "caption": meta.get("caption") or caption,
            "lyrics": lyrics,
            "duration_seconds": float(dur),
            "bpm": meta.get("bpm"),
            "timesignature": meta.get("timesignature"),
            "keyscale": meta.get("keyscale"),
            "vocal_language": meta.get("language"),
            "caption_source": "cot" if meta.get("caption") else "user_input",
        }
        return text, condition, meta

    def sample_tokens(
        self,
        caption: str,
        lyrics: str,
        seed: int,
        plan_text: str,
        plan_source: str,
        condition: dict,
        max_duration: float,
        max_music_tokens: int,
        max_abc_tokens: int,
        use_plan: bool,
        use_abc: bool,
        sampling: dict,
        forced_score: str | None = None,
    ) -> tuple[list[int], dict, str]:
        import torch

        contract = self.contract
        worker = self.worker
        _, chat = self._chat(caption, lyrics, use_abc)
        abc_score = ""
        if forced_score:
            use_abc = True
            abc_score = forced_score
        if use_abc and not forced_score:
            with worker.lock, torch.cuda.device(worker.device):
                abc_prefix = worker._encode(chat + plan_text + "\n<abc>\n")
                abc_ids, _, abc_stop = worker._sample_stage_batch(
                    [abc_prefix],
                    [[]],
                    stage="abc",
                    recipe=sampling["abc"],
                    limits=[max_abc_tokens],
                    seeds=[seed],
                )[0]
                score = worker._decode(abc_ids)
            if abc_stop == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
                score = score[: score.index("</abc>") + len("</abc>")]
            if abc_stop != "</abc>" or not score.endswith("</abc>"):
                complete = self.completed_abc_prefix(score)
                if complete:
                    score = complete + "\n</abc>"
                else:
                    print("[ACE-Warn] ABC score incomplete; continuing without ABC score", flush=True)
                    use_abc = False
                    score = ""
                    _, chat = self._chat(caption, lyrics, False)
            abc_score = score

        if use_abc:
            prefix_text = chat + plan_text + "\n<abc>\n" + abc_score + "\n\n"
        else:
            prefix_text = chat + plan_text + "\n\n"
        budget_dur = max_duration
        music_limit = min(contract.code_generation_budget(budget_dur), max_music_tokens)
        with worker.lock, torch.cuda.device(worker.device):
            music_ids, _, _ = worker._sample_stage_batch(
                [worker._encode(prefix_text)],
                [[]],
                stage="music",
                recipe=sampling["music"],
                limits=[music_limit],
                seeds=[seed + 1],
            )[0]
            tokens = contract.raw_music_tokens_from_ids(
                music_ids,
                music_token_id_offset=worker.first_music_id,
                music_token_id_max=worker.last_music_id,
            )
        if not tokens:
            raise RuntimeError("language model emitted zero music tokens")
        if not use_plan:
            condition["duration_seconds"] = max(1.0, len(tokens) / 25.0)
        self.last_abc = abc_score
        self.last_music_ids = list(music_ids)
        return tokens, condition, plan_source


def truncate_music_ids(ids: list[int], frame: int, offset: int, maximum: int) -> list[int]:
    """Prefix of raw music ids holding exactly ``frame`` music tokens."""
    if frame <= 0:
        return []
    if offset <= 0 or maximum <= 0:
        return list(ids[:frame])
    count = 0
    for position, token in enumerate(ids, 1):
        if offset <= int(token) <= maximum:
            count += 1
        if count == frame:
            return list(ids[:position])
    raise ValueError("requested frame exceeds the saved music-token prefix")


def stream_music_stage(worker, prefix_ids, initial_ids, recipe, limit, seed, on_token, cancelled=None):
    """Single-sequence music sampling with a callback per sampled token (B=1)."""
    import torch
    import torch.nn.functional as F

    module = sys.modules[type(worker).__module__]
    try:
        import triton
    except Exception:
        triton = module.triton
    ids = list(initial_ids)
    full_prefix = list(prefix_ids) + ids
    remaining = max(0, min(limit - len(ids), worker.context - len(full_prefix) - 8))
    if remaining <= 0:
        return ids, "length", None
    head_weight = worker._head_music
    row_of = worker.music_row_of
    window = int(recipe.get("window", 0) or 0)
    penalty = float(recipe.get("penalty", 1.0))
    use_penalty = window > 0 and penalty != 1.0
    ring = None
    ring_at = 0
    if use_penalty:
        ring = torch.full((1, window), -1, dtype=torch.int64, device=worker.device)
        factor_table = worker._get_factor_table(penalty, window)
        w_pow = triton.next_power_of_2(window)
        hist = ids[-window:]
        if hist:
            mapped = [row_of.get(int(t), -1) if row_of is not None else int(t) for t in hist]
            ring[0, : len(mapped)] = torch.tensor(mapped, dtype=torch.int64, device=worker.device)
            ring_at = len(mapped) % window
    temperature = max(float(recipe["temperature"]), 1e-5)
    top_k = int(recipe.get("top_k", 0) or 0)
    top_p = float(recipe.get("top_p", 1.0) or 1.0)
    generator = torch.Generator(device=worker.device).manual_seed(int(seed))
    reason = "length"
    stop = None
    hidden = worker._prefill_batch([full_prefix])
    for step_idx in range(remaining):
        if cancelled is not None and cancelled():
            raise InterruptedError
        logits = F.linear(hidden, head_weight).float()
        if use_penalty:
            module._batched_penalty_kernel[(1, w_pow)](
                logits, ring, factor_table, logits.stride(0), ring.stride(0), window, W=w_pow, num_warps=1
            )
        logits.div_(temperature)
        if 0 < top_k < logits.shape[-1]:
            top_vals, top_idx = torch.topk(logits, top_k, dim=-1, sorted=True)
            probs = torch.softmax(top_vals, dim=-1)
            if top_p < 1.0:
                cdf = torch.cumsum(probs, dim=-1) - probs
                keep = cdf < top_p
                keep[:, 0] = True
                probs = probs * keep
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            picked_local = torch.multinomial(probs, 1, generator=generator)
            picked_rows = top_idx.gather(-1, picked_local).squeeze(-1)
        else:
            probs = torch.softmax(logits, dim=-1)
            if top_p < 1.0:
                s_probs, s_idx = torch.sort(probs, dim=-1, descending=True)
                cdf = torch.cumsum(s_probs, dim=-1) - s_probs
                keep = cdf < top_p
                keep[:, 0] = True
                s_probs = s_probs * keep
                s_probs = s_probs / s_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                picked_local = torch.multinomial(s_probs, 1, generator=generator)
                picked_rows = s_idx.gather(-1, picked_local).squeeze(-1)
            else:
                picked_rows = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        row_id = int(picked_rows.tolist()[0])
        token = int(worker.music_ids[row_id])
        ids.append(token)
        if use_penalty:
            ring[0, ring_at] = row_id
            ring_at = (ring_at + 1) % window
        on_token(token)
        if token in worker.stops:
            reason = "stop"
            stop = token
            break
        if step_idx + 1 >= remaining:
            break
        hidden = worker._decode_step([token])
    return ids, reason, stop


def apply_plan_edits(plan_input: dict) -> tuple[str, dict, str]:
    from acemusic.lm import contract

    user_caption = clean_caption(plan_input.get("caption") or "")
    lyrics = clean_lyrics(plan_input.get("lyrics") or "")
    if not lyrics or lyrics.lower() in ("[instrumental]", "instrumental"):
        lyrics = "[Instrumental]"
    planned_caption = str(plan_input.get("planned_caption") or user_caption).strip()
    bpm = plan_input.get("bpm")
    keyscale = str(plan_input.get("keyscale") or "").strip()
    timesignature = str(plan_input.get("timesignature") or "").strip()
    language = str(plan_input.get("vocal_language") or "").strip()
    duration = float(plan_input.get("duration_seconds") or 0)
    if not math.isfinite(duration) or not 1 <= duration <= 600:
        raise ValueError("plan duration_seconds must be between 1 and 600")
    changed = set(plan_input.get("changed_fields") or [])
    plan_text = str(plan_input.get("plan_text") or "").strip()
    if not plan_text:
        lines = ["<think>"]
        if bpm not in (None, ""):
            lines.append(f"bpm: {bpm}")
        if planned_caption:
            lines.append(f"caption: {planned_caption}")
        lines.append(f"duration: {format(duration, '.15g')}")
        if keyscale:
            lines.append(f"keyscale: {keyscale}")
        if language:
            lines.append(f"language: {language}")
        if timesignature:
            lines.append(f"timesignature: {timesignature}")
        lines.append("</think>")
        plan_text = "\n".join(lines)
    else:
        if "bpm" in changed and bpm not in (None, ""):
            plan_text = contract.replace_cot_field(plan_text, "bpm", format(float(bpm), ".15g"))
        if "keyscale" in changed and keyscale:
            plan_text = contract.replace_cot_field(plan_text, "keyscale", keyscale)
        if "timesignature" in changed and timesignature:
            plan_text = contract.replace_cot_field(plan_text, "timesignature", timesignature)
        if "vocal_language" in changed and language:
            plan_text = contract.replace_cot_field(plan_text, "language", language)
        if "planned_caption" in changed and planned_caption:
            plan_text = contract.replace_cot_caption(plan_text, planned_caption)
        if "duration" in changed:
            plan_text = contract.replace_cot_duration(plan_text, duration, units_per_second=1)
    contract.parse_cot_metadata(plan_text)
    source = str(plan_input.get("caption_source") or "cot")
    if changed and source == "cot":
        source = "edited"
    condition = {
        "caption": planned_caption,
        "lyrics": lyrics,
        "duration_seconds": duration,
        "bpm": bpm if bpm not in ("",) else None,
        "timesignature": timesignature or None,
        "keyscale": keyscale or None,
        "vocal_language": language or None,
        "caption_source": source,
    }
    return plan_text, condition, source


def render_dit(
    args: argparse.Namespace,
    condition: dict,
    tokens: list[int],
    dit_seed: int,
    steps: int,
    sampler: str,
) -> tuple[dict, float, "np.ndarray"]:
    import numpy as np
    import torch
    import soundfile as sf
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic import audio_output

    model_dir = args.model_dir.resolve()
    dev = torch.device(args.devices.split(",")[0])
    t0 = time.perf_counter()
    with torch.cuda.device(dev):
        dit = AceMusicFlashDiT(model_dir / "dit", dev)
        dec = AceMusicFlashAudioDecoder(model_dir / "decoder", dev)
    if args.dit_shift is not None:
        if not 0.05 <= args.dit_shift <= 10.0:
            raise ValueError("dit shift must be between 0.05 and 10")
        dit.settings["shift"] = float(args.dit_shift)
    print(
        f"[ACE-FastInfer] Initialized 1 DiT+AudioDecoder workers on ['{args.devices.split(',')[0]}'] "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    t_render = time.perf_counter()
    with torch.cuda.device(dev):
        torch.cuda.reset_peak_memory_stats(dev)
        ref_empty = torch.zeros((0, 128), dtype=torch.float32, device=dev)
        latents, info = dit.generate(
            tokens,
            condition,
            ref_empty,
            seed=dit_seed,
            steps=steps,
            scale=1.0,
            sampler=sampler,
            full_context=True,
        )
        latents_np = latents.detach().float().cpu().numpy().astype(np.float32, copy=False)
        pcm = dec.decode(latents).float().clamp(-1.0, 1.0).cpu().numpy()
        gpu_peak_mb = int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024))
    gpu_sec = time.perf_counter() - t_render
    if not np.isfinite(pcm).all() or pcm.shape[0] == 0:
        raise ValueError("non-finite or empty PCM from decoder")
    song_dir = args.output_dir.resolve() / "001"
    song_dir.mkdir(parents=True, exist_ok=True)
    wav_path = song_dir / "song.wav"
    if not -40.0 <= args.loudness_target <= -5.0:
        raise ValueError("loudness target must be between -40 and -5 LUFS")
    audio_output.TARGET_LUFS = float(args.loudness_target)
    gain = 1.0
    try:
        gain = float(audio_output.write_wav(pcm, wav_path))
    except Exception:
        tmp = wav_path.with_name(f"song.tmp.{os.getpid()}.wav")
        sf.write(str(tmp), np.clip(pcm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        os.replace(tmp, wav_path)
        gain = 1.0
    if not valid_wav(wav_path):
        raise RuntimeError(f"rendered WAV failed validation: {wav_path}")
    dur = round(float(pcm.shape[0]) / float(SAMPLE_RATE), 3)
    lufs_pre = round(args.loudness_target - 20.0 * math.log10(gain), 3) if gain > 0 else None
    print(
        f"[ACE-FastInfer-S2] 1/1 idx=001 dur={dur:.1f}s gpu={gpu_sec:.1f}s eta=0.0m",
        flush=True,
    )
    return {
        "condition": condition,
        "duration_seconds": dur,
        "gpu_seconds": round(gpu_sec, 3),
        "gpu_mem_peak_mb": gpu_peak_mb,
        "wav_gain": round(gain, 6),
        "lufs_pre_master": lufs_pre,
        "shift": info.get("shift"),
        "steps": info.get("steps"),
        "nfe": info.get("nfe"),
        "sampler": info.get("sampler"),
        "cfg_scale": info.get("cfg_scale"),
        "gdn_backend": info.get("gdn_backend") or "",
        "conv_backend": info.get("conv_backend") or "",
        "wav_path": str(wav_path),
    }, gpu_sec, latents_np


def parse_score_input(path: Path | None) -> str | None:
    if path is None:
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    score = str(raw.get("score") or "").strip()
    semitones = int(raw.get("semitones") or 0)
    octaves = int(raw.get("octaves") or 0)
    if not -12 <= semitones <= 12 or not -2 <= octaves <= 2:
        raise ValueError("score transposition out of range")
    from acemusic.cover.transpose import shift_vocal, transpose
    from acemusic.lm.stages import completed_abc_prefix

    score = transpose(score, semitones)
    score = shift_vocal(score, octaves)
    complete = completed_abc_prefix(score + "\n")
    if not complete:
        raise ValueError("score needs a K: header and at least one complete bar")
    return complete


class StreamSession:
    """Windowed DiT/decoder publish loop with checkpointing and provisional PCM."""

    def __init__(
        self,
        args: argparse.Namespace,
        condition: dict,
        plan_text: str,
        plan_source: str,
        *,
        sampling: dict,
        abc_score: str = "",
        user_caption: str = "",
        lyrics: str = "",
        music_id_offset: int = 0,
        music_id_max: int = 0,
        parent: dict | None = None,
        parent_dir: Path | None = None,
        retake_kind: str = "",
        abc_prefix: str = "",
    ):
        import numpy as np
        import torch
        from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
        from acemusic.backend.pytorch.dit import AceMusicFlashDiT
        from acemusic.backend.pytorch.dit_noise import seeded_noise
        from acemusic.timeline import CONTEXT, SAMPLES_PER_FRAME, Timeline

        self.args = args
        self.condition = condition
        self.plan_text = plan_text
        self.plan_source = plan_source
        self.sampling = sampling
        self.abc_score = abc_score
        self.user_caption = user_caption
        self.lyrics = lyrics
        self.music_id_offset = int(music_id_offset)
        self.music_id_max = int(music_id_max)
        self.parent = parent
        self.parent_dir = parent_dir.resolve() if parent_dir is not None else None
        self.retake_kind = retake_kind
        self.abc_prefix = abc_prefix
        self.model_dir = args.model_dir.resolve()
        self.dev = torch.device(args.devices.split(",")[0])
        self.song_dir = args.output_dir.resolve() / "001"
        self.song_dir.mkdir(parents=True, exist_ok=True)
        self.stream_path = self.song_dir / "stream.f32"
        self.wav_path = self.song_dir / "song.wav"
        self.checkpoint_path = job_checkpoint_path(args.output_dir)
        self.dit_seed = int(args.lm_seed if args.dit_seed is None else args.dit_seed)
        self.timeline = Timeline(16, fixed_window=True)
        self._context_frames = CONTEXT
        self._spf = SAMPLES_PER_FRAME
        self.music_ids: list[int] = []
        self.tokens: list[int] = []
        self.prefix_pcm = None
        self.cut_frame = 0
        self.prefix_preserved = False
        self.pcm_scale = STREAM_GAIN
        self.saved_pcm_scale = None
        self.last_gain = None
        if parent is not None and retake_kind == "audio":
            self._init_fork(parent)
        self.stream_file = open(self.stream_path, "wb")
        self.written_samples = 0
        if self.prefix_pcm is not None:
            self._write_raw(self.prefix_pcm)
        if args.dit_shift is not None and not 0.05 <= args.dit_shift <= 10.0:
            raise ValueError("dit shift must be between 0.05 and 10")
        t0 = time.perf_counter()
        with torch.cuda.device(self.dev):
            self.dit = AceMusicFlashDiT(self.model_dir / "dit", self.dev)
            self.dec = AceMusicFlashAudioDecoder(self.model_dir / "decoder", self.dev)
        if args.dit_shift is not None:
            self.dit.settings["shift"] = float(args.dit_shift)
        print(
            f"[ACE-FastInfer] Initialized 1 DiT+AudioDecoder workers on ['{args.devices.split(',')[0]}'] "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        try:
            self.dit.prepare_condition(condition)
        except Exception:
            pass
        max_noise_frames = max(int(args.max_music_tokens), 768)
        self.abs_noise = seeded_noise(max_noise_frames, self.dit_seed)
        self.windows = 0
        self.first_audio_seconds = 0.0
        self.window_log: list[dict] = []
        self.last_peak_mb = int(torch.cuda.max_memory_allocated(self.dev) // (1024 * 1024))
        self.last_checkpoint = time.monotonic()
        self.checkpoint_interval = float(args.checkpoint_interval)
        self.started = time.perf_counter()

    def _truncate_ids(self, ids: list[int], frame: int) -> list[int]:
        return truncate_music_ids(ids, frame, self.music_id_offset, self.music_id_max)


    def _init_fork(self, parent: dict) -> None:
        meta = parent["metadata"]
        self.pcm_scale = float(meta.get("pcm_scale", STREAM_GAIN) or STREAM_GAIN)
        frame = int(float(self.args.cut_seconds) * FRAME_RATE)
        if frame % 2:
            frame -= 1
        if frame < 0:
            raise ValueError("cut must be non-negative")
        if self.parent_dir is None:
            raise ValueError("retake requires a parent job directory")
        latent = parent["latent"]
        committed = int(meta.get("committed_samples", 0))
        prefix_samples = frame * self._spf
        if frame > latent.shape[0] or prefix_samples > committed:
            raise ValueError("cut lies outside the parent's committed audio")
        self.timeline.latent = latent[:frame].astype("float32", copy=True)
        self.timeline.committed = prefix_samples
        tail_end = min(committed, prefix_samples + self._context_frames * self._spf)
        old_pcm = load_parent_pcm(self.parent_dir, max(prefix_samples, tail_end))
        self.timeline.pending = old_pcm[prefix_samples:tail_end].astype("float32", copy=True)
        self.timeline.retake = True
        self.prefix_pcm = load_parent_pcm(self.parent_dir, prefix_samples) if prefix_samples else None
        self.prefix_preserved = True
        self.cut_frame = frame
        raw = parent["music_tokens"]
        self.tokens = [int(x) for x in raw[: min(frame, len(raw))]]
        self.music_ids = self._truncate_ids(parent["music_ids"], len(self.tokens))
        if len(self.tokens) < frame:
            raise ValueError("cut exceeds the parent's saved music tokens")

    def _write_raw(self, pcm) -> None:
        import numpy as np

        if not len(pcm):
            return
        self.stream_file.write(np.ascontiguousarray(pcm, dtype="<f4").tobytes())
        self.stream_file.flush()
        self.written_samples += len(pcm)

    def render_ready(self, closed: bool) -> None:
        import torch

        while not _CANCELLED.is_set():
            window = self.timeline.next_window(len(self.tokens), closed)
            if window is None:
                break
            self._render_window(window, torch)
            if closed and window.final:
                break
        if _CANCELLED.is_set():
            raise InterruptedError

    def _render_window(self, window, torch) -> None:
        import numpy as np

        tokens_window = self.tokens[window.start : window.end]
        if len(tokens_window) != window.end - window.start:
            raise ValueError("music tokens do not cover the streaming window")
        reference = self.timeline.reference(window)
        noise = self.abs_noise[window.start : window.end].to(self.dev)
        t0 = time.perf_counter()
        with torch.cuda.device(self.dev):
            latent, info = self.dit.generate(
                tokens_window,
                self.condition,
                torch.as_tensor(reference, dtype=torch.float32, device=self.dev),
                redo=window.redo,
                steps=self.args.dit_steps,
                scale=1.0,
                sampler=self.args.dit_sampler,
                full_context=False,
                noise=noise,
            )
        dit_seconds = time.perf_counter() - t0
        self.nfe = int(info.get("nfe") or 0)
        latent_np = latent.detach().float().cpu().numpy().astype(np.float32, copy=False)
        pcm_start = int(self.timeline.committed - window.start * self._spf)
        t0 = time.perf_counter()
        with torch.cuda.device(self.dev), torch.inference_mode():
            pcm_t = self.dec.decode(latent, start_sample=pcm_start)
        pcm = pcm_t.float().clamp(-1.0, 1.0).cpu().numpy().astype(np.float32, copy=False)
        pcm = np.clip(pcm * np.float32(self.pcm_scale), -1.0, 1.0).astype(np.float32, copy=False)
        decoder_seconds = time.perf_counter() - t0
        offset, packet = self.timeline.accept(window, latent_np, pcm, pcm_start=pcm_start, codec_tail=0)
        if offset != self.written_samples:
            raise ValueError("timeline packets do not align with the committed stream")
        self._write_raw(packet)
        self.windows += 1
        if self.written_samples and self.first_audio_seconds == 0.0:
            self.first_audio_seconds = time.perf_counter() - self.started
        peak_mb = int(torch.cuda.max_memory_allocated(self.dev) // (1024 * 1024))
        self.last_peak_mb = peak_mb
        entry = {
            "window_start": int(window.start),
            "window_end": int(window.end),
            "locked": int(window.locked),
            "redo": int(window.redo),
            "final": bool(window.final),
            "committed_samples": int(self.written_samples),
            "dit_seconds": round(dit_seconds, 3),
            "decoder_seconds": round(decoder_seconds, 3),
            "peak_mb": peak_mb,
        }
        self.window_log.append(entry)
        print("[ACE-Stream] " + json.dumps(entry), flush=True)
        self._maybe_checkpoint()

    def _maybe_checkpoint(self) -> None:
        now = time.monotonic()
        if now - self.last_checkpoint >= self.checkpoint_interval:
            self.save_checkpoint()
            self.last_checkpoint = now

    def checkpoint_metadata(self) -> dict:
        return {
            "condition": self.condition,
            "caption": self.condition.get("caption") or self.user_caption,
            "user_caption": self.user_caption,
            "lyrics": self.lyrics,
            "plan_text": self.plan_text,
            "plan_source": self.plan_source,
            "abc": self.abc_score,
            "use_abc": bool(self.abc_score),
            "sampling": self.sampling,
            "lm_seed": int(self.args.lm_seed),
            "dit_seed": int(self.dit_seed),
            "steps": int(self.args.dit_steps),
            "sampler": self.args.dit_sampler,
            "dit_shift": self.args.dit_shift,
            "loudness_target": float(self.args.loudness_target),
            "context": int(self.args.context),
            "max_duration": float(self.args.max_duration),
            "max_music_tokens": int(self.args.max_music_tokens),
            "max_abc_tokens": int(self.args.max_abc_tokens),
            "use_plan": bool(self.args.use_plan),
            "model_path": str(self.model_dir),
            "streaming": True,
            "checkpoint_interval_seconds": float(self.checkpoint_interval),
            "pcm_scale": float(
                self.saved_pcm_scale if self.saved_pcm_scale is not None else self.pcm_scale
            ),
            "wav_gain": self.last_gain,
            "committed_samples": int(self.timeline.committed),
            "latent_frames": int(len(self.timeline.latent)),
            "music_id_offset": int(self.music_id_offset),
            "music_id_max": int(self.music_id_max),
            "retake_kind": self.retake_kind,
            "cut_frame": int(self.cut_frame),
            "prefix_preserved": bool(self.prefix_preserved),
            "parent_id": self.parent_dir.name if self.parent_dir is not None else "",
            "windows": int(self.windows),
        }

    def save_checkpoint(self) -> None:
        if len(self.timeline.latent) == 0:
            return
        save_checkpoint(
            self.checkpoint_path,
            self.checkpoint_metadata(),
            self.timeline.latent,
            self.timeline.pending,
            self.music_ids,
            self.tokens,
        )

    def finish_stream(self) -> None:
        import numpy as np

        begin, pending = self.timeline.finish()
        if begin != self.written_samples:
            raise ValueError("timeline finish offset disagrees with committed stream")
        if len(pending):
            self._write_raw(np.clip(pending.astype(np.float32), -1.0, 1.0))

    def finalize_partial(self, boundary_samples: int) -> dict:
        """Finalize committed audio up to the confirmed save point; discard later PCM."""
        import numpy as np

        if self.stream_file is not None:
            self.stream_file.flush()
        max_frames = int(self.written_samples // SAMPLES_PER_FRAME)
        frames = max(0, min(int(boundary_samples) // SAMPLES_PER_FRAME, max_frames))
        if frames <= 0:
            return {"frames": 0}
        boundary = frames * SAMPLES_PER_FRAME
        raw = np.fromfile(self.stream_path, dtype="<f4")
        if raw.size < boundary * 2:
            raise ValueError("save point exceeds committed stream")
        pcm = raw[: boundary * 2].reshape(-1, 2).astype(np.float32, copy=False)
        if not np.isfinite(pcm).all():
            raise ValueError("non-finite PCM in save point")
        if self.prefix_preserved:
            gain = write_wav_exact(pcm, self.wav_path)
            lufs_pre = None
        else:
            from acemusic import audio_output

            target = float(self.args.loudness_target)
            if not -40.0 <= target <= -5.0:
                raise ValueError("loudness target must be between -40 and -5 LUFS")
            audio_output.TARGET_LUFS = target
            unscaled = pcm / np.float32(max(self.pcm_scale, 1e-6))
            gain = float(audio_output.write_wav(unscaled, self.wav_path))
            lufs_pre = round(target - 20.0 * math.log10(gain), 3) if gain > 0 else None
        if not valid_wav(self.wav_path):
            raise RuntimeError(f"partial WAV failed validation: {self.wav_path}")
        self.last_gain = float(gain)
        self.saved_pcm_scale = self.pcm_scale if self.prefix_preserved else self.pcm_scale * float(gain)
        latent = self.timeline.latent[:frames].astype(np.float32, copy=True)
        tokens = list(self.tokens[:frames])
        music_ids = self._truncate_ids(self.music_ids, frames)
        self.tokens = tokens
        self.music_ids = music_ids
        self.timeline.latent = latent
        self.timeline.committed = boundary
        self.timeline.pending = np.empty((0, 2), np.float32)
        self.written_samples = boundary
        if self.stream_file is not None:
            self.stream_file.close()
            self.stream_file = None
        self.stream_path.unlink(missing_ok=True)
        meta = self.checkpoint_metadata()
        meta["committed_samples"] = boundary
        meta["latent_frames"] = frames
        meta["cancelled_save"] = True
        save_checkpoint(
            self.checkpoint_path,
            meta,
            latent,
            np.empty((0, 2), np.float32),
            music_ids,
            tokens,
        )
        rec = {
            "prompt_id": "001",
            "seed": int(self.args.lm_seed),
            "condition": self.condition,
            "music_tokens": tokens,
            "music_ids": music_ids,
            "abc": self.abc_score,
            "music_id_offset": self.music_id_offset,
            "music_id_max": self.music_id_max,
            "plan_text": self.plan_text,
            "plan_source": self.plan_source,
            "sampling": self.sampling,
            "cancelled_save": True,
        }
        cache_path = self.song_dir / "stage1_tokens.json"
        tmp = cache_path.with_name(cache_path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache_path)
        duration = float(boundary) / float(SAMPLE_RATE)
        meta_out = {
            "cancelled_save": True,
            "duration_seconds": duration,
            "wav_gain": round(float(gain), 6),
            "lufs_pre_master": lufs_pre,
            "music_tokens": len(tokens),
            "condition": self.condition,
        }
        meta_path = self.song_dir / "meta.json"
        meta_path.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[ACE-Stream] save-point finalized at {duration:.2f}s ({frames} frames); later audio discarded",
            flush=True,
        )
        return {"frames": frames, "duration_seconds": duration, "wav_gain": gain}

    def finalize(self) -> dict:
        import numpy as np

        self.stream_file.close()
        pcm = np.fromfile(self.stream_path, dtype="<f4")
        if pcm.size % 2:
            raise ValueError("committed stream has an odd sample count")
        pcm = pcm.reshape(-1, 2)
        if len(pcm) != self.written_samples:
            raise ValueError("committed stream length disagrees with timeline")
        if not np.isfinite(pcm).all() or len(pcm) == 0:
            raise ValueError("non-finite or empty PCM from streaming decoder")
        audio_output_target = float(self.args.loudness_target)
        if not -40.0 <= audio_output_target <= -5.0:
            raise ValueError("loudness target must be between -40 and -5 LUFS")
        if self.prefix_preserved:
            gain = write_wav_exact(pcm, self.wav_path)
            lufs_pre = None
        else:
            from acemusic import audio_output

            audio_output.TARGET_LUFS = audio_output_target
            gain = 1.0
            try:
                gain = float(audio_output.write_wav(pcm, self.wav_path))
            except Exception:
                import soundfile as sf

                tmp = self.wav_path.with_name(f"song.tmp.{os.getpid()}.wav")
                sf.write(str(tmp), np.clip(pcm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
                os.replace(tmp, self.wav_path)
                gain = 1.0
            lufs_pre = round(audio_output_target - 20.0 * math.log10(gain), 3) if gain > 0 else None
        if not valid_wav(self.wav_path):
            raise RuntimeError(f"rendered WAV failed validation: {self.wav_path}")
        self.last_gain = float(gain)
        self.saved_pcm_scale = self.pcm_scale if self.prefix_preserved else self.pcm_scale * float(gain)
        self.stream_path.unlink(missing_ok=True)
        self.save_checkpoint()
        dur = round(float(len(pcm)) / float(SAMPLE_RATE), 3)
        return {
            "condition": self.condition,
            "duration_seconds": dur,
            "gpu_seconds": round(sum(w["dit_seconds"] + w["decoder_seconds"] for w in self.window_log), 3),
            "gpu_mem_peak_mb": int(self.last_peak_mb),
            "wav_gain": round(gain, 6),
            "lufs_pre_master": lufs_pre,
            "shift": self.dit.settings.get("shift"),
            "steps": int(self.args.dit_steps),
            "nfe": int(getattr(self, "nfe", 0) or 0),
            "sampler": self.args.dit_sampler,
            "cfg_scale": 1.0,
            "gdn_backend": getattr(self.dit, "gdn_backend", "") or "",
            "conv_backend": getattr(self.dit, "conv_backend", "") or "",
            "wav_path": str(self.wav_path),
            "streaming": True,
            "windows": int(self.windows),
            "window_log": self.window_log,
            "first_audio_seconds": round(float(self.first_audio_seconds), 3),
        }


def _generate_abc_score(lm, caption, lyrics, plan_text, seed, use_abc, max_abc_tokens, sampling, forced_score):
    if forced_score:
        return forced_score, True
    if not use_abc:
        return "", False
    import torch

    _, chat = lm._chat(caption, lyrics, True)
    worker = lm.worker
    with worker.lock, torch.cuda.device(worker.device):
        abc_prefix = worker._encode(chat + plan_text + "\n<abc>\n")
        abc_ids, _, abc_stop = worker._sample_stage_batch(
            [abc_prefix], [[]], stage="abc", recipe=sampling["abc"], limits=[max_abc_tokens], seeds=[seed]
        )[0]
        score = worker._decode(abc_ids)
    if abc_stop == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
        score = score[: score.index("</abc>") + len("</abc>")]
    if abc_stop != "</abc>" or not score.endswith("</abc>"):
        complete = lm.completed_abc_prefix(score)
        if complete:
            score = complete + "\n</abc>"
        else:
            print("[ACE-Warn] ABC score incomplete; continuing without ABC score", flush=True)
            return "", False
    return score, True


def run_stream_mode(args, model_dir, output_dir, song_dir, sampling, caption, lyrics):
    import numpy as np
    import torch

    model_dir = model_dir.resolve()
    try:
        torch.cuda.reset_peak_memory_stats(args.devices.split(",")[0].strip())
    except Exception:
        pass
    started = time.perf_counter()
    music_condition = None
    plan_text = ""
    plan_source = "user_input"
    abc_score = ""
    forced_score = None
    parent = None
    parent_dir = None
    retake_kind = ""
    abc_prefix = ""
    user_caption = caption
    lm_seed = int(args.lm_seed)
    dit_seed = int(args.lm_seed if args.dit_seed is None else args.dit_seed)
    args.dit_seed = dit_seed

    if args.retake_from is not None:
        parent_dir = args.retake_from.resolve()
        candidates = [parent_dir / "checkpoint.npz", parent_dir / "output" / "checkpoint.npz"]
        cp = next((p for p in candidates if p.is_file()), None)
        if cp is None:
            raise FileNotFoundError(f"parent has no checkpoint: {parent_dir}")
        parent = load_checkpoint(cp)
        meta = parent["metadata"]
        retake_kind = "score" if args.abc_prefix_file is not None else "audio"
        if retake_kind == "audio" and (args.cut_seconds is None):
            raise ValueError("retake requires --cut-seconds")
        music_condition = dict(meta.get("condition") or {})
        plan_text = str(meta.get("plan_text") or "")
        plan_source = str(meta.get("plan_source") or "cot")
        caption = str(meta.get("user_caption") or meta.get("caption") or caption)
        lyrics = str(meta.get("lyrics") or lyrics)
        user_caption = caption
        abc_score = str(meta.get("abc") or "")
        if meta.get("sampling"):
            sampling = meta["sampling"]
        if retake_kind == "score":
            abc_prefix = args.abc_prefix_file.read_text(encoding="utf-8").strip()
            if not abc_score.startswith(abc_prefix):
                raise ValueError("score prefix is not a prefix of the parent's stored score")

    lm = LMWorker(model_dir, [d.strip() for d in args.devices.split(",") if d.strip()], args.context)
    lm_phase = 0.0
    session = None
    try:
        if parent is None:
            if args.plan_input is not None:
                plan_input = json.loads(args.plan_input.read_text(encoding="utf-8"))
                plan_text, music_condition, plan_source = apply_plan_edits(plan_input)
            else:
                plan_text, music_condition, _meta = lm.sample_plan(
                    caption, lyrics, lm_seed, args.max_duration, sampling, args.use_plan
                )
                plan_source = music_condition["caption_source"]
            forced_score = parse_score_input(args.score_input)
            t0 = time.perf_counter()
            abc_score, use_abc = _generate_abc_score(
                lm, caption, lyrics, plan_text, lm_seed, args.use_abc, args.max_abc_tokens, sampling, forced_score
            )
            lm_phase += time.perf_counter() - t0
            music_limit = min(lm.contract.code_generation_budget(args.max_duration), args.max_music_tokens)
            initial_ids: list[int] = []
            initial_tokens: list[int] = []
            id_offset, id_max = int(lm.worker.first_music_id), int(lm.worker.last_music_id)
        elif retake_kind == "score":
            t0 = time.perf_counter()
            _, chat = lm._chat(caption, lyrics, True)
            worker = lm.worker
            with worker.lock, torch.cuda.device(worker.device):
                prefix = worker._encode(chat + plan_text + "\n<abc>\n" + abc_prefix)
                abc_ids, _, abc_stop = worker._sample_stage_batch(
                    [prefix], [[]], stage="abc", recipe=sampling["abc"], limits=[args.max_abc_tokens], seeds=[lm_seed]
                )[0]
                continuation = worker._decode(abc_ids)
            score = abc_prefix + continuation
            if abc_stop == "</abc>" and "</abc>" in score and not score.endswith("</abc>"):
                score = score[: score.index("</abc>") + len("</abc>")]
            if abc_stop != "</abc>" or not score.endswith("</abc>"):
                complete = lm.completed_abc_prefix(score)
                score = complete + "\n</abc>" if complete else abc_prefix + "\n</abc>"
            abc_score = score
            lm_phase += time.perf_counter() - t0
            music_limit = min(lm.contract.code_generation_budget(args.max_duration), args.max_music_tokens)
            initial_ids = []
            initial_tokens = []
            id_offset, id_max = int(worker.first_music_id), int(worker.last_music_id)
        else:
            music_limit = min(lm.contract.code_generation_budget(args.max_duration), args.max_music_tokens)
            meta = parent["metadata"]
            id_offset = int(meta.get("music_id_offset") or lm.worker.first_music_id)
            id_max = int(meta.get("music_id_max") or lm.worker.last_music_id)
            initial_ids = []
            initial_tokens = []

        session = StreamSession(
            args,
            music_condition,
            plan_text,
            plan_source,
            sampling=sampling,
            abc_score=abc_score,
            user_caption=user_caption,
            lyrics=lyrics,
            music_id_offset=id_offset,
            music_id_max=id_max,
            parent=parent,
            parent_dir=parent_dir,
            retake_kind=retake_kind,
            abc_prefix=abc_prefix,
        )
        session.started = started
        if parent is not None and retake_kind == "audio":
            initial_ids = list(session.music_ids)
            lm_seed = int(args.lm_seed)
        use_abc = bool(abc_score)
        print(
            f"[ACE-FastInfer] lm={model_dir / 'lm'} | prompts=1 (stream=True) | devices={args.devices} "
            f"B=1 ctx={args.context} max_dur={args.max_duration}s dit_steps={args.dit_steps} "
            f"sampler={args.dit_sampler} checkpoint_interval={args.checkpoint_interval}s",
            flush=True,
        )
        _, chat = lm._chat(user_caption, lyrics, use_abc)
        prefix_text = (chat + plan_text + "\n<abc>\n" + abc_score + "\n\n") if use_abc else (chat + plan_text + "\n\n")
        prefix_ids = lm.worker._encode(prefix_text)
        raw_first, raw_last = int(lm.worker.first_music_id), int(lm.worker.last_music_id)

        def on_token(vocab_id: int) -> None:
            session.music_ids.append(int(vocab_id))
            if raw_first <= vocab_id <= raw_last:
                session.tokens.append(int(vocab_id - raw_first))
                session.render_ready(closed=False)
            if _CANCELLED.is_set():
                raise InterruptedError

        t_lm = time.perf_counter()
        with torch.inference_mode(), lm.worker.lock, torch.cuda.device(lm.worker.device):
            stream_music_stage(
                lm.worker,
                prefix_ids,
                list(initial_ids),
                sampling["music"],
                music_limit,
                lm_seed + 1,
                on_token,
                cancelled=_CANCELLED.is_set,
            )
        session.render_ready(closed=True)
        session.finish_stream()
        lm_phase += time.perf_counter() - t_lm
        total_lm_phase = lm_phase
        print(
            f"[ACE-FastInfer] Stream LM complete: 1 songs in {total_lm_phase:.1f}s "
            f"(mean_tok={len(session.tokens)})",
            flush=True,
        )
        if not music_condition.get("duration_seconds"):
            music_condition["duration_seconds"] = max(1.0, len(session.tokens) / 25.0)
        if not args.use_plan:
            music_condition["duration_seconds"] = max(1.0, len(session.tokens) / 25.0)
        tokens = session.tokens
        rendered = session.finalize()
        session.stream_file = None
        lm.close()
        lm = None
        dit_phase = rendered["gpu_seconds"]
        total = time.perf_counter() - started
        detail = rendered.pop("condition")
        rendered["prompt_id"] = "001"
        rendered["seed"] = dit_seed
        rendered["lm_seed"] = lm_seed
        rendered["music_tokens"] = len(tokens)
        rendered["condition"] = detail
        print(
            f"[ACE-FastInfer] Stage 2 DiT+Dec complete: 1 WAVs in {dit_phase:.1f}s "
            f"(mean_dur={rendered['duration_seconds']:.1f}s) | total={total:.1f}s",
            flush=True,
        )
        print(
            f"[ACE-FastInfer-S2] 1/1 idx=001 dur={rendered['duration_seconds']:.1f}s "
            f"gpu={dit_phase:.1f}s eta=0.0m",
            flush=True,
        )
        cache_path = song_dir / "stage1_tokens.json"
        rec = {
            "prompt_id": "001",
            "seed": lm_seed,
            "condition": music_condition,
            "music_tokens": tokens,
            "music_ids": session.music_ids,
            "abc": abc_score,
            "plan_text": plan_text,
            "plan_source": plan_source,
            "sampling": sampling,
        }
        tmp = cache_path.with_name(cache_path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache_path)
        runtime = {
            "decoderDtype": "fp32" if os.environ.get("ACEMUSIC_DECODER_HALF") == "0" else "fp16",
            "compileMode": os.environ.get("ACEMUSIC_COMPILE", "auto"),
            "encoderBits": int(os.environ.get("ACEMUSIC_ENCODER_BITS", "4") or 4),
            "lowVram": os.environ.get("ACEMUSIC_LOW_VRAM") == "1",
            "precision": args.precision or "",
            "attention": args.attention or "",
            "kernelFlags": args.kernel_flags or "",
            "offloadMode": args.offload_mode or "",
            "causalConv1d": importlib.util.find_spec("causal_conv1d") is not None,
        }
        executed = {
            "model_path": str(model_dir),
            "lm_seed": lm_seed,
            "dit_seed": dit_seed,
            "sampler": args.dit_sampler,
            "steps": args.dit_steps,
            "max_duration_s": args.max_duration,
            "actual_duration_s": rendered["duration_seconds"],
            "plan_source": plan_source,
            "tokens": len(tokens),
            "timings_ms": {
                "total_ms": round(total * 1000.0, 1),
                "lm_ms": round(total_lm_phase * 1000.0, 1),
                "dit_ms": round(dit_phase * 1000.0, 1),
                "dit_gpu_ms": round(rendered["gpu_seconds"] * 1000.0, 1),
            },
            "gain": rendered["wav_gain"],
            "lufs": rendered.get("lufs_pre_master"),
            "loudness_target_lufs": args.loudness_target,
            "gpu_mem_peak_mb": rendered.get("gpu_mem_peak_mb", 0),
            "warnings": [],
            "caption": detail["caption"],
            "lyrics": detail["lyrics"],
            "planned_caption": detail["caption"],
            "bpm": detail.get("bpm"),
            "keyscale": detail.get("keyscale") or "",
            "timesignature": str(detail.get("timesignature") or ""),
            "vocal_language": detail.get("vocal_language") or "",
            "planned_duration_s": detail["duration_seconds"],
            "guidance": 1.0,
            "shift": rendered.get("shift"),
            "context": args.context,
            "max_music_tokens": args.max_music_tokens,
            "use_plan": args.use_plan,
            "use_abc": use_abc,
            "max_abc_tokens": args.max_abc_tokens,
            "sampling": {
                stage: {
                    "temperature": recipe["temperature"],
                    "topK": recipe["top_k"],
                    "topP": recipe["top_p"],
                    "penalty": recipe["penalty"],
                    "window": recipe["window"],
                }
                for stage, recipe in sampling.items()
            },
            "runtime": runtime,
            "cached_tokens": False,
            "gdn_backend": rendered.get("gdn_backend") or "",
            "conv_backend": rendered.get("conv_backend") or "",
            "nfe": rendered.get("nfe"),
            "streaming": True,
            "checkpoint_interval_seconds": args.checkpoint_interval,
            "retake_kind": retake_kind,
            "retake_of": parent_dir.name if parent_dir is not None else "",
            "cut_seconds": round(float(session.cut_frame) / FRAME_RATE, 4),
            "cut_frame": int(session.cut_frame),
            "seed": dit_seed,
        }
        manifest = {
            "schema_version": 2,
            "lm_dir": str(model_dir / "lm"),
            "count_generated": 1,
            "use_plan": args.use_plan,
            "use_abc": use_abc,
            "max_duration": args.max_duration,
            "max_music_tokens": args.max_music_tokens,
            "dit_steps": args.dit_steps,
            "dit_sampler": args.dit_sampler,
            "lm_seconds": round(total_lm_phase, 3),
            "dit_seconds": round(dit_phase, 3),
            "total_seconds": round(total, 3),
            "mean_duration_seconds": rendered["duration_seconds"],
            "streaming": True,
            "windows": rendered.get("windows", 0),
            "window_geometry": {
                "frame_rate": FRAME_RATE,
                "samples_per_frame": SAMPLES_PER_FRAME,
                "first_window_frames": 768,
                "hop_frames": 512,
                "overlap_frames": 256,
                "redo_frames": 16,
            },
            "window_log": rendered.get("window_log", []),
            "first_audio_seconds": rendered.get("first_audio_seconds"),
            "checkpoint_interval_seconds": args.checkpoint_interval,
            "checkpoint_path": str(session.checkpoint_path),
            "retake_of": parent_dir.name if parent_dir is not None else "",
            "cut_seconds": round(float(session.cut_frame) / FRAME_RATE, 4),
            "cut_frame": int(session.cut_frame),
            "retake_kind": retake_kind,
            "executed": executed,
            "items": [rendered],
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "generation_manifest.json"
        tmp_m = manifest_path.with_name(manifest_path.name + f".tmp.{os.getpid()}")
        tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_m, manifest_path)
        meta_path = song_dir / "meta.json"
        meta_path.write_text(json.dumps(rendered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except BaseException:
        partial_saved = False
        if session is not None and _CANCELLED.is_set():
            save_file = output_dir / "cancel_at.txt"
            if save_file.is_file():
                try:
                    boundary = int(save_file.read_text(encoding="utf-8").strip())
                    result = session.finalize_partial(boundary)
                    partial_saved = result.get("frames", 0) > 0
                except Exception as exc:
                    print(f"[ACE-Error] save-point finalize failed: {exc}", file=sys.stderr, flush=True)
        if session is not None and not partial_saved:
            try:
                if session.stream_file is not None:
                    session.stream_file.flush()
                    session.stream_file.close()
            except Exception:
                pass
            try:
                session.save_checkpoint()
            except Exception:
                pass
        raise
    finally:
        if lm is not None:
            try:
                lm.close()
            except Exception:
                pass


def _parent_edit_paths(parent_dir: Path) -> tuple[Path, Path, Path | None]:
    checkpoint = next(
        (p for p in (parent_dir / "checkpoint.npz", parent_dir / "output" / "checkpoint.npz") if p.is_file()),
        None,
    )
    wav = next(
        (
            p
            for p in (parent_dir / "output" / "001" / "song.wav", parent_dir / "001" / "song.wav")
            if p.is_file()
        ),
        None,
    )
    tokens = next(
        (
            p
            for p in (
                parent_dir / "output" / "001" / "stage1_tokens.json",
                parent_dir / "001" / "stage1_tokens.json",
            )
            if p.is_file()
        ),
        None,
    )
    if checkpoint is None:
        raise FileNotFoundError(f"parent has no checkpoint: {parent_dir}")
    if wav is None:
        raise FileNotFoundError(f"parent has no song WAV: {parent_dir}")
    return checkpoint, wav, tokens


def reconcile_pending_edit(job_dir: Path) -> dict | None:
    """Restore the undo backup if a previous edit swap was interrupted."""
    journal = job_dir / "edit.pending.json"
    if not journal.is_file():
        return None
    data = json.loads(journal.read_text(encoding="utf-8"))
    backup = Path(data["backup"])
    for name, target in (("checkpoint.npz", Path(data["checkpoint"])), ("song.wav", Path(data["wav"]))):
        source = backup / name
        if source.is_file():
            tmp = target.with_name(target.name + f".restore.{os.getpid()}")
            tmp.write_bytes(source.read_bytes())
            os.replace(tmp, target)
    for key in ("wavTmp", "checkpointTmp"):
        Path(data[key]).unlink(missing_ok=True)
    journal.unlink(missing_ok=True)
    return data


def run_repaint_edit(args, model_dir: Path, output_dir: Path, song_dir: Path, sampling: dict, caption: str, lyrics: str):
    """In-place A-B repaint on an existing song with atomic swap and undo backup."""
    import shutil

    import numpy as np
    import torch
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.backend.pytorch.dit import AceMusicFlashDiT
    from acemusic.backend.pytorch.dit_noise import seeded_noise
    from repaint.audio_io import read_wav, write_wav24
    from repaint.geometry import (
        SAMPLES_PER_FRAME,
        snap_frame,
        snap_to_grid,
        validate_checkpoint_geometry,
        validate_selection,
    )
    from repaint.mask import soft_mask
    from repaint.sampling import sample_repaint
    from repaint.splice import (
        equal_power_splice,
        estimate_scale,
        match_gain,
        nearest_zero_crossing,
        seam_metrics,
        validate_decoded,
    )

    parent_dir = args.repaint_from.resolve()
    if (parent_dir / "edit.pending.json").is_file():
        raise RuntimeError("a pending edit journal exists; reconcile it before a new edit")
    checkpoint_path, wav_path, tokens_path = _parent_edit_paths(parent_dir)
    parent = load_checkpoint(checkpoint_path)
    meta = dict(parent["metadata"])
    latent = parent["latent"]
    tokens = [int(x) for x in parent["music_tokens"]]
    music_ids = [int(x) for x in parent["music_ids"]]
    pcm, rate, wav_frames = read_wav(wav_path)
    geometry = validate_checkpoint_geometry(
        latent, wav_frames, int(meta.get("committed_samples", 0)), rate, pcm.shape[1]
    )
    total_frames = int(latent.shape[0])
    if len(tokens) != total_frames:
        raise ValueError(f"saved music tokens {len(tokens)} != latent frames {total_frames}")
    condition = dict(meta.get("condition") or {})
    if not condition:
        raise ValueError("checkpoint has no stored condition")
    start_frame = snap_frame(float(args.start_seconds))
    end_frame = snap_frame(float(args.end_seconds))
    snap_note = ""
    if args.snap_to_beat:
        bpm = float(condition.get("bpm") or 0.0)
        meter = str(condition.get("timesignature") or "4").split("/")[0]
        beats = float(meter or 4)
        if bpm <= 0:
            raise ValueError("beat snapping needs a plan BPM in the checkpoint")
        start_frame = snap_to_grid(start_frame, bpm, beats, "bar")
        end_frame = snap_to_grid(end_frame, bpm, beats, "bar")
        snap_note = f" (bar-snapped at {bpm:.1f} BPM {beats:g}/4)"
    validate_selection(start_frame, end_frame, total_frames)
    span = end_frame - start_frame
    edit_id = args.edit_id or time.strftime("%Y%m%d-%H%M%S")
    seed = int(args.dit_seed if args.dit_seed is not None else args.lm_seed)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    dev = torch.device(devices[0])
    started = time.perf_counter()
    regenerated = False
    new_span_tokens: list[int] = []
    if args.regenerate_tokens:
        lm = LMWorker(model_dir, devices, args.context)
        try:
            user_caption = str(meta.get("user_caption") or meta.get("caption") or caption)
            parent_lyrics = str(meta.get("lyrics") or lyrics)
            plan_text = str(meta.get("plan_text") or "")
            abc_score = str(meta.get("abc") or "")
            recipe = dict(meta.get("sampling") or sampling)
            offset = int(meta.get("music_id_offset") or lm.worker.first_music_id)
            maximum = int(meta.get("music_id_max") or lm.worker.last_music_id)
            ids_at_start = truncate_music_ids(music_ids, start_frame, offset, maximum)
            _, chat = lm._chat(user_caption, parent_lyrics, bool(abc_score))
            prefix_text = (
                chat + plan_text + "\n<abc>\n" + abc_score + "\n\n"
                if abc_score
                else chat + plan_text + "\n\n"
            )
            prefix_ids = lm.worker._encode(prefix_text)
            generated: list[int] = []

            def on_token(vocab_id: int) -> None:
                generated.append(int(vocab_id))

            limit = len(ids_at_start) + span
            with torch.inference_mode(), lm.worker.lock, torch.cuda.device(lm.worker.device):
                _, reason, _stop = stream_music_stage(
                    lm.worker,
                    prefix_ids,
                    ids_at_start,
                    recipe["music"],
                    limit,
                    int(args.lm_seed) + 1,
                    on_token,
                    cancelled=_CANCELLED.is_set,
                )
            if len(generated) < span:
                raise RuntimeError(f"LM regeneration stopped early ({reason}, {len(generated)}/{span} tokens)")
            new_ids = generated[:span]
            first_music = int(lm.worker.first_music_id)
            last_music = int(lm.worker.last_music_id)
            if not all(first_music <= t <= last_music for t in new_ids):
                raise ValueError("LM regeneration produced a non-music token")
            new_span_tokens = [t - first_music for t in new_ids]
            ids_after = music_ids[len(truncate_music_ids(music_ids, end_frame, offset, maximum)):]
            music_ids = ids_at_start + new_ids + ids_after
            tokens = tokens[:start_frame] + new_span_tokens + tokens[end_frame:]
            if len(tokens) != total_frames:
                raise ValueError("token splice changed the song length")
            regenerated = True
            print(f"[ACE-Edit] regenerated {span} music tokens for the selection", flush=True)
        finally:
            lm.close()

    print(
        f"[ACE-Edit] job={parent_dir.name} selection={start_frame}-{end_frame} frames "
        f"({start_frame / 25.0:.2f}-{end_frame / 25.0:.2f}s) feather={args.repaint_latent_crossfade_frames} "
        f"fade={args.repaint_wav_crossfade if args.repaint_wav_crossfade is not None else 'auto'}s "
        f"steps={args.dit_steps} sampler={args.dit_sampler}{snap_note}",
        flush=True,
    )
    with torch.cuda.device(dev):
        dit = AceMusicFlashDiT(model_dir / "dit", dev)
        decoder = AceMusicFlashAudioDecoder(model_dir / "decoder", dev)
    if args.dit_shift is not None:
        dit.settings["shift"] = float(args.dit_shift)
    try:
        hard = np.zeros(total_frames, dtype=bool)
        hard[start_frame:end_frame] = True
        soft = soft_mask(total_frames, start_frame, end_frame, args.repaint_latent_crossfade_frames)
        noise = seeded_noise(total_frames, seed).float().cpu().numpy()
        with torch.cuda.device(dev):
            torch.cuda.reset_peak_memory_stats(dev)
            result = sample_repaint(
                dit,
                condition,
                tokens,
                latent,
                soft,
                noise,
                args.dit_steps,
                args.dit_sampler,
                hard_mask=hard,
                cancel=_CANCELLED.is_set,
            )
            if _CANCELLED.is_set():
                raise InterruptedError("repaint cancelled")
            final_latent = result["latent"]
            with torch.no_grad():
                decoded = decoder.decode(torch.as_tensor(final_latent, device=dev)).float().cpu().numpy()
            peak_mb = int(torch.cuda.max_memory_allocated(dev) // (1024 * 1024))
        if decoded.shape != (wav_frames, 2):
            raise ValueError(f"decoder returned {decoded.shape}, expected {(wav_frames, 2)}")
        if not np.isfinite(decoded).all() or not np.isfinite(final_latent).all():
            raise ValueError("edit produced non-finite audio or latents")

        a_samples = start_frame * SAMPLES_PER_FRAME
        b_samples = end_frame * SAMPLES_PER_FRAME
        if args.zero_crossing_snap:
            snapped_a = nearest_zero_crossing(pcm, a_samples, a_samples, b_samples)
            snapped_b = nearest_zero_crossing(pcm, b_samples, snapped_a + 1, b_samples)
            print(
                f"[ACE-Edit] zero-crossing snap A {a_samples}->{snapped_a} B {b_samples}->{snapped_b}",
                flush=True,
            )
            a_samples, b_samples = snapped_a, snapped_b
        keep = np.ones(wav_frames, dtype=bool)
        keep[max(0, a_samples - SAMPLES_PER_FRAME) : min(wav_frames, b_samples + SAMPLES_PER_FRAME)] = False
        scale = estimate_scale(decoded, pcm, keep)
        generated = (decoded.astype(np.float64) * scale["leastSquares"]).astype(np.float32)
        fade_seconds = args.repaint_wav_crossfade
        if fade_seconds is None:
            region = pcm[a_samples:b_samples]
            onset = np.abs(np.diff(region, axis=0)).max(axis=1) if len(region) > 1 else np.zeros(1)
            transient = float(np.percentile(onset, 99)) > 5.0 * max(float(np.median(onset)), 1e-6)
            fade_seconds = 0.015 if transient else 0.04
            print(
                f"[ACE-Edit] context fade {fade_seconds:.3f}s ({'transient' if transient else 'sustained'} selection)",
                flush=True,
            )
        fade_samples = round(float(fade_seconds) * SAMPLE_RATE)
        warnings: list[str] = []
        if fade_samples > 0:
            adjacent = np.abs(np.diff(pcm, axis=0)).max(axis=1).astype(np.float64)
            for edge in (a_samples, b_samples):
                local = float(adjacent[max(0, edge - fade_samples) : min(len(adjacent), edge + fade_samples)].max())
                wider = adjacent[max(0, edge - SAMPLE_RATE // 2) : min(len(adjacent), edge + SAMPLE_RATE // 2)]
                baseline = float(np.median(wider)) if wider.size else 0.0
                if baseline > 0 and local > 5.0 * baseline and fade_seconds > 0.03:
                    warnings.append(
                        f"long crossfade ({fade_seconds:.3f}s) over a sharp transient at {edge / SAMPLE_RATE:.2f}s"
                    )
        for warning in warnings:
            print(f"[ACE-Warn] {warning}", flush=True)
        gain = match_gain(pcm, generated, a_samples, b_samples, fade_samples)
        spliced = equal_power_splice(
            pcm, generated, a_samples, b_samples, float(fade_seconds), gain
        )
        seam = seam_metrics(pcm, spliced, a_samples, b_samples)
        if len(spliced) != wav_frames or not np.isfinite(spliced).all():
            raise ValueError("spliced edit is invalid")

        undo_dir = parent_dir / "undo" / edit_id
        if undo_dir.exists():
            raise FileExistsError(f"undo backup already exists: {undo_dir}")
        undo_dir.mkdir(parents=True)
        shutil.copy2(wav_path, undo_dir / "song.wav")
        shutil.copy2(checkpoint_path, undo_dir / "checkpoint.npz")
        record = {
            "editId": edit_id,
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "engine": "flash-native-repaint",
            "startSeconds": start_frame / 25.0,
            "endSeconds": end_frame / 25.0,
            "startFrame": start_frame,
            "endFrame": end_frame,
            "featherFrames": int(args.repaint_latent_crossfade_frames),
            "wavCrossfadeSeconds": float(fade_seconds),
            "zeroCrossingSnap": bool(args.zero_crossing_snap),
            "seed": seed,
            "steps": int(args.dit_steps),
            "sampler": args.dit_sampler,
            "regeneratedTokens": regenerated,
            "newTokens": len(new_span_tokens),
            "scale": scale,
            "gain": gain,
            "seam": seam,
            "warnings": warnings,
            "gpuMemPeakMb": peak_mb,
            "seconds": round(time.perf_counter() - started, 2),
            "geometry": geometry,
        }
        (undo_dir / "edit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

        meta_out = dict(meta)
        meta_out.update(
            {
                "committed_samples": total_frames * SAMPLES_PER_FRAME,
                "latent_frames": total_frames,
                "pcm_scale": float(scale["leastSquares"]),
                "wav_gain": 1.0,
                "repaint_edits": list(meta.get("repaint_edits") or []) + [
                    {k: record[k] for k in ("editId", "createdAt", "startFrame", "endFrame", "featherFrames", "wavCrossfadeSeconds", "engine", "regeneratedTokens")}
                ],
            }
        )
        meta_out.pop("cancelled_save", None)
        tmp_wav = parent_dir / f"song.edit.{os.getpid()}.wav"
        tmp_cp = parent_dir / f"checkpoint.edit.{os.getpid()}.npz"
        write_wav24(tmp_wav, spliced)
        save_checkpoint(tmp_cp, meta_out, final_latent, np.empty((0, 2), np.float32), music_ids, tokens)

        back_wav, back_rate, back_frames = read_wav(tmp_wav)
        if back_rate != rate or back_frames != wav_frames:
            tmp_wav.unlink(missing_ok=True)
            tmp_cp.unlink(missing_ok=True)
            raise ValueError("edited WAV changed length or rate")
        outside = np.ones(wav_frames, dtype=bool)
        outside[a_samples:b_samples] = False
        if not np.array_equal(back_wav[outside], pcm[outside]):
            tmp_wav.unlink(missing_ok=True)
            tmp_cp.unlink(missing_ok=True)
            raise ValueError("edited WAV changed samples outside the selection")
        check = load_checkpoint(tmp_cp)
        if check["latent"].shape != (total_frames, 128):
            tmp_wav.unlink(missing_ok=True)
            tmp_cp.unlink(missing_ok=True)
            raise ValueError("edited checkpoint has the wrong latent shape")

        journal = parent_dir / "edit.pending.json"
        journal.write_text(
            json.dumps(
                {
                    "editId": edit_id,
                    "backup": str(undo_dir),
                    "wav": str(wav_path),
                    "checkpoint": str(checkpoint_path),
                    "wavTmp": str(tmp_wav),
                    "checkpointTmp": str(tmp_cp),
                    "createdAt": record["createdAt"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        for path in (tmp_wav, tmp_cp, journal):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        os.replace(tmp_cp, checkpoint_path)
        os.replace(tmp_wav, wav_path)
        journal.unlink(missing_ok=True)

        history_path = parent_dir / "edits.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
        history.append({**record, "undone": False})
        history_tmp = history_path.with_name(history_path.name + f".tmp.{os.getpid()}")
        history_tmp.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        os.replace(history_tmp, history_path)

        if tokens_path is not None:
            cached = json.loads(tokens_path.read_text(encoding="utf-8"))
            cached["music_tokens"] = tokens
            cached["music_ids"] = music_ids
            cached["repaint_edits"] = list(cached.get("repaint_edits") or []) + [edit_id]
            tokens_tmp = tokens_path.with_name(tokens_path.name + f".tmp.{os.getpid()}")
            tokens_tmp.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
            os.replace(tokens_tmp, tokens_path)

        print("[ACE-Edit] " + json.dumps(record), flush=True)
        print(f"[ACE-Edit] committed edit {edit_id} on {parent_dir.name}", flush=True)
        return record
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    sampling = validate_sampling(args.sampling_json)
    if args.music_temperature is not None:
        # The Temp control overrides only the music stage; the other stages and any
        # explicitly given sampling recipe fields keep their values.
        if not 0.05 <= args.music_temperature <= 2.0:
            raise ValueError("music temperature must be between 0.05 and 2.0")
        sampling["music"]["temperature"] = float(args.music_temperature)
    if args.dit_sampler not in VALID_SAMPLERS:
        raise ValueError(f"unsupported sampler {args.dit_sampler!r}; expected {VALID_SAMPLERS}")
    if not 1 <= args.dit_steps <= 100:
        raise ValueError("dit_steps must be between 1 and 100")
    if args.dit_sampler == "ab3" and args.dit_steps < 2:
        raise ValueError("ab3 requires at least 2 steps")
    if not 5.0 <= args.max_duration <= 340.0:
        raise ValueError("max_duration must be between 5 and 340")
    if not 1024 <= args.context <= 16384:
        raise ValueError("context must be between 1024 and 16384")
    if args.lm_seed < 0 or (args.dit_seed is not None and args.dit_seed < 0):
        raise ValueError("seeds must be non-negative")
    if not math.isfinite(args.checkpoint_interval) or not 0 < args.checkpoint_interval <= 3600:
        raise ValueError("checkpoint_interval must be positive and at most 3600 seconds")
    if args.retake_from is not None:
        if not args.stream:
            args.stream = True
        if args.cut_seconds is not None and (not math.isfinite(args.cut_seconds) or args.cut_seconds < 0):
            raise ValueError("cut_seconds must be non-negative")
    model_dir = args.model_dir.resolve()
    lm_dir = model_dir / "lm"
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    for req, label in ((lm_dir, "lm"), (model_dir / "dit", "dit"), (model_dir / "decoder", "decoder")):
        if not (req / "config.json").is_file():
            raise FileNotFoundError(f"missing {label}/config.json in {model_dir}")
    dit_seed = args.lm_seed if args.dit_seed is None else int(args.dit_seed)
    caption, lyrics, _ = prepare_prompt(args.caption, args.lyrics)
    if args.repaint_from is None and not caption:
        raise ValueError("caption is required")
    t0 = time.perf_counter()
    song_dir = output_dir / "001"
    song_dir.mkdir(parents=True, exist_ok=True)

    if args.repaint_edit and args.repaint_from is None:
        raise ValueError("--repaint-edit requires --repaint-from")
    if args.repaint_from is not None:
        try:
            signal.signal(signal.SIGTERM, _request_cancel)
            signal.signal(signal.SIGINT, _request_cancel)
        except Exception:
            pass
        if args.start_seconds is None or args.end_seconds is None:
            raise ValueError("repaint edit requires --start-seconds and --end-seconds")
        if not (math.isfinite(args.start_seconds) and math.isfinite(args.end_seconds)):
            raise ValueError("repaint selection must be finite")
        if args.end_seconds <= args.start_seconds:
            raise ValueError("repaint end must be after start")
        if args.repaint_wav_crossfade is not None and not 0.0 <= args.repaint_wav_crossfade <= 0.5:
            raise ValueError("repaint wav crossfade must be between 0 and 0.5 seconds")
        if not 0 <= args.repaint_latent_crossfade_frames <= 100:
            raise ValueError("repaint latent crossfade frames must be between 0 and 100")
        run_repaint_edit(args, model_dir, output_dir, song_dir, sampling, caption, lyrics)
        return

    if args.stream and not args.plan_only:
        try:
            signal.signal(signal.SIGTERM, _request_cancel)
            signal.signal(signal.SIGINT, _request_cancel)
        except Exception:
            pass
        run_stream_mode(args, model_dir, output_dir, song_dir, sampling, caption, lyrics)
        return

    runtime = {
        "decoderDtype": "fp32" if os.environ.get("ACEMUSIC_DECODER_HALF") == "0" else "fp16",
        "compileMode": os.environ.get("ACEMUSIC_COMPILE", "auto"),
        "encoderBits": int(os.environ.get("ACEMUSIC_ENCODER_BITS", "4") or 4),
        "lowVram": os.environ.get("ACEMUSIC_LOW_VRAM") == "1",
        "precision": args.precision or "",
        "attention": args.attention or "",
        "kernelFlags": args.kernel_flags or "",
        "offloadMode": args.offload_mode or "",
        "causalConv1d": importlib.util.find_spec("causal_conv1d") is not None,
    }

    if args.plan_only:
        print(
            f"[ACE-FastInfer] lm={lm_dir} | prompts=1 (existing_wav=0, cached_s1=0, to_gen_s1=1) "
            f"| devices={devices} B=1 ctx={args.context} max_dur={args.max_duration}s plan_only=True",
            flush=True,
        )
        t_lm = time.perf_counter()
        lm = LMWorker(model_dir, devices, args.context)
        plan_text, condition, meta = lm.sample_plan(
            caption, lyrics, args.lm_seed, args.max_duration, sampling, True
        )
        lm.close()
        elapsed = time.perf_counter() - t_lm
        plan = {
            "plan_text": plan_text,
            "caption": condition["caption"],
            "planned_caption": condition["caption"],
            "bpm": condition.get("bpm"),
            "keyscale": condition.get("keyscale") or "",
            "timesignature": str(condition.get("timesignature") or ""),
            "vocal_language": condition.get("vocal_language") or "",
            "duration_seconds": condition["duration_seconds"],
            "caption_source": condition["caption_source"],
            "lyrics": lyrics,
            "user_caption": caption,
            "lm_seed": args.lm_seed,
            "meta": {k: (str(v) if v is not None else "") for k, v in meta.items()},
        }
        out_path = args.plan_out or (output_dir / "plan.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        print(f"[ACE-FastInfer] Plan complete: 1 plan in {elapsed:.1f}s", flush=True)
        return

    cache_path = song_dir / "stage1_tokens.json"
    cached = None
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if int(data.get("seed", -1)) == args.lm_seed and data.get("music_tokens"):
                cached = data
        except Exception:
            cached = None
    to_gen = 0 if cached is not None else 1
    print(
        f"[ACE-FastInfer] lm={lm_dir} | prompts=1 (existing_wav=0, cached_s1={0 if cached is None else 1}, "
        f"to_gen_s1={to_gen}) | devices={devices} B=1 ctx={args.context} max_dur={args.max_duration}s "
        f"dit_steps={args.dit_steps} sampler={args.dit_sampler} plan={args.use_plan} abc={args.use_abc}",
        flush=True,
    )

    lm_phase = 0.0
    plan_text = ""
    plan_source = "user_input"
    music_ids: list[int] = []
    abc_score = ""
    music_id_offset = 0
    music_id_max = 0
    if cached is not None:
        tokens = [int(x) for x in cached["music_tokens"]]
        condition = cached["condition"]
        plan_text = cached.get("plan_text") or ""
        plan_source = cached.get("plan_source") or ("cot" if condition.get("caption_source") == "cot" else condition.get("caption_source") or "user_input")
        music_ids = [int(x) for x in cached.get("music_ids") or []]
        abc_score = str(cached.get("abc") or "")
        music_id_offset = int(cached.get("music_id_offset") or 0)
        music_id_max = int(cached.get("music_id_max") or 0)
        print("[ACE-FastInfer] Cached LM tokens loaded (cached_s1=1)", flush=True)
    else:
        t_lm = time.perf_counter()
        lm = LMWorker(model_dir, devices, args.context)
        if args.plan_input is not None:
            plan_input = json.loads(args.plan_input.read_text(encoding="utf-8"))
            plan_text, condition, plan_source = apply_plan_edits(plan_input)
        else:
            plan_text, condition, _meta = lm.sample_plan(
                caption, lyrics, args.lm_seed, args.max_duration, sampling, args.use_plan
            )
            plan_source = condition["caption_source"]
        forced_score = parse_score_input(args.score_input)
        music_id_offset = int(lm.worker.first_music_id)
        music_id_max = int(lm.worker.last_music_id)
        tokens, condition, plan_source = lm.sample_tokens(
            caption,
            lyrics,
            args.lm_seed,
            plan_text,
            plan_source,
            condition,
            args.max_duration,
            args.max_music_tokens,
            args.max_abc_tokens,
            args.use_plan,
            args.use_abc,
            sampling,
            forced_score=forced_score,
        )
        music_ids = list(getattr(lm, "last_music_ids", []) or [])
        abc_score = str(getattr(lm, "last_abc", "") or "")
        lm.close()
        lm_phase = time.perf_counter() - t_lm
        rec = {
            "prompt_id": "001",
            "seed": args.lm_seed,
            "condition": condition,
            "music_tokens": tokens,
            "music_ids": music_ids,
            "abc": abc_score,
            "music_id_offset": music_id_offset,
            "music_id_max": music_id_max,
            "plan_text": plan_text,
            "plan_source": plan_source,
            "sampling": sampling,
        }
        tmp = cache_path.with_name(cache_path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache_path)
        print(
            f"[ACE-FastInfer] Stage 1 LM complete: 1 songs in {lm_phase:.1f}s "
            f"(mean_tok={len(tokens)})",
            flush=True,
        )

    t_dit = time.perf_counter()
    rendered, _gpu_sec, latents_np = render_dit(args, condition, tokens, dit_seed, args.dit_steps, args.dit_sampler)
    dit_phase = time.perf_counter() - t_dit
    total = time.perf_counter() - t0
    import numpy as _np

    effective_use_abc = bool(args.use_abc or abc_score)
    committed_frames = int(latents_np.shape[0])
    checkpoint_meta = {
        "condition": condition,
        "caption": condition.get("caption") or caption,
        "user_caption": caption,
        "lyrics": lyrics,
        "plan_text": plan_text,
        "plan_source": plan_source,
        "abc": abc_score,
        "use_abc": effective_use_abc,
        "sampling": sampling,
        "lm_seed": int(args.lm_seed),
        "dit_seed": int(dit_seed),
        "steps": int(args.dit_steps),
        "sampler": args.dit_sampler,
        "dit_shift": args.dit_shift,
        "loudness_target": float(args.loudness_target),
        "context": int(args.context),
        "max_duration": float(args.max_duration),
        "max_music_tokens": int(args.max_music_tokens),
        "max_abc_tokens": int(args.max_abc_tokens),
        "use_plan": bool(args.use_plan),
        "model_path": str(model_dir),
        "streaming": False,
        "checkpoint_interval_seconds": float(args.checkpoint_interval),
        "pcm_scale": float(rendered["wav_gain"]),
        "wav_gain": float(rendered["wav_gain"]),
        "committed_samples": int(committed_frames * SAMPLES_PER_FRAME),
        "latent_frames": committed_frames,
        "music_id_offset": int(music_id_offset),
        "music_id_max": int(music_id_max),
        "retake_kind": "",
        "cut_frame": 0,
        "prefix_preserved": False,
        "windows": 1,
    }
    save_checkpoint(
        job_checkpoint_path(output_dir),
        checkpoint_meta,
        latents_np,
        _np.empty((0, 2), dtype=_np.float32),
        music_ids,
        tokens,
    )
    detail = rendered.pop("condition")
    rendered["prompt_id"] = "001"
    rendered["seed"] = dit_seed
    rendered["lm_seed"] = args.lm_seed
    rendered["music_tokens"] = len(tokens)
    rendered["condition"] = detail
    print(
        f"[ACE-FastInfer] Stage 2 DiT+Dec complete: 1 WAVs in {dit_phase:.1f}s "
        f"(mean_dur={rendered['duration_seconds']:.1f}s) | total={total:.1f}s",
        flush=True,
    )
    executed = {
        "model_path": str(model_dir),
        "lm_seed": args.lm_seed,
        "dit_seed": dit_seed,
        "sampler": args.dit_sampler,
        "steps": args.dit_steps,
        "max_duration_s": args.max_duration,
        "actual_duration_s": rendered["duration_seconds"],
        "plan_source": plan_source,
        "tokens": len(tokens),
        "timings_ms": {
            "total_ms": round(total * 1000.0, 1),
            "lm_ms": round(lm_phase * 1000.0, 1),
            "dit_ms": round(dit_phase * 1000.0, 1),
            "dit_gpu_ms": round(rendered["gpu_seconds"] * 1000.0, 1),
        },
        "gain": rendered["wav_gain"],
        "lufs": rendered.get("lufs_pre_master"),
        "loudness_target_lufs": args.loudness_target,
        "gpu_mem_peak_mb": rendered.get("gpu_mem_peak_mb", 0),
        "warnings": [],
        "caption": condition["caption"],
        "lyrics": condition["lyrics"],
        "planned_caption": condition["caption"],
        "bpm": condition.get("bpm"),
        "keyscale": condition.get("keyscale") or "",
        "timesignature": str(condition.get("timesignature") or ""),
        "vocal_language": condition.get("vocal_language") or "",
        "planned_duration_s": condition["duration_seconds"],
        "guidance": 1.0,
        "shift": rendered.get("shift"),
        "context": args.context,
        "max_music_tokens": args.max_music_tokens,
        "use_plan": args.use_plan,
        "use_abc": effective_use_abc,
        "max_abc_tokens": args.max_abc_tokens,
        "sampling": {
            stage: {
                "temperature": recipe["temperature"],
                "topK": recipe["top_k"],
                "topP": recipe["top_p"],
                "penalty": recipe["penalty"],
                "window": recipe["window"],
            }
            for stage, recipe in sampling.items()
        },
        "runtime": runtime,
        "cached_tokens": cached is not None,
        "gdn_backend": rendered.get("gdn_backend") or "",
        "conv_backend": rendered.get("conv_backend") or "",
        "nfe": rendered.get("nfe"),
    }
    manifest = {
        "schema_version": 2,
        "lm_dir": str(lm_dir),
        "count_generated": 1,
        "use_plan": args.use_plan,
        "use_abc": effective_use_abc,
        "max_duration": args.max_duration,
        "max_music_tokens": args.max_music_tokens,
        "dit_steps": args.dit_steps,
        "dit_sampler": args.dit_sampler,
        "lm_seconds": round(lm_phase, 3),
        "dit_seconds": round(dit_phase, 3),
        "total_seconds": round(total, 3),
        "mean_duration_seconds": rendered["duration_seconds"],
        "streaming": False,
        "checkpoint_interval_seconds": args.checkpoint_interval,
        "checkpoint_path": str(job_checkpoint_path(output_dir)),
        "executed": executed,
        "items": [rendered],
    }
    manifest_path = output_dir / "generation_manifest.json"
    tmp_m = manifest_path.with_name(manifest_path.name + f".tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    meta_path = song_dir / "meta.json"
    meta_path.write_text(json.dumps(rendered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ACE-Error] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
