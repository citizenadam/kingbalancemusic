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
import sys
import time
import wave
from pathlib import Path

SAMPLE_RATE = 48_000
MAX_COMBINED_CHARS = 3950
VALID_SAMPLERS = ("euler", "ab3", "midpoint")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--caption", required=True)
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
    ) -> tuple[list[int], dict, str]:
        import torch

        contract = self.contract
        worker = self.worker
        _, chat = self._chat(caption, lyrics, use_abc)
        abc_score = ""
        if use_abc:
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
        return tokens, condition, plan_source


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
) -> tuple[dict, float]:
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
    }, gpu_sec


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
    if not caption:
        raise ValueError("caption is required")
    t0 = time.perf_counter()
    song_dir = output_dir / "001"
    song_dir.mkdir(parents=True, exist_ok=True)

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
    if cached is not None:
        tokens = [int(x) for x in cached["music_tokens"]]
        condition = cached["condition"]
        plan_text = cached.get("plan_text") or ""
        plan_source = cached.get("plan_source") or ("cot" if condition.get("caption_source") == "cot" else condition.get("caption_source") or "user_input")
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
        )
        lm.close()
        lm_phase = time.perf_counter() - t_lm
        rec = {
            "prompt_id": "001",
            "seed": args.lm_seed,
            "condition": condition,
            "music_tokens": tokens,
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
    rendered, _gpu_sec = render_dit(args, condition, tokens, dit_seed, args.dit_steps, args.dit_sampler)
    dit_phase = time.perf_counter() - t_dit
    total = time.perf_counter() - t0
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
        "use_abc": args.use_abc,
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
        "use_abc": args.use_abc,
        "max_duration": args.max_duration,
        "max_music_tokens": args.max_music_tokens,
        "dit_steps": args.dit_steps,
        "dit_sampler": args.dit_sampler,
        "lm_seconds": round(lm_phase, 3),
        "dit_seconds": round(dit_phase, 3),
        "total_seconds": round(total, 3),
        "mean_duration_seconds": rendered["duration_seconds"],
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
