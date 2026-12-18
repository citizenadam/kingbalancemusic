#!/usr/bin/env python3
"""Report runtime capabilities and fallback diagnostics without importing torch."""
import importlib.util
import json
import sys
from pathlib import Path


def main() -> None:
    model = Path(sys.argv[1] if len(sys.argv) > 1 else "./models/king-balance-preview").resolve()
    cfg_path = model / "dit" / "config.json"
    sampler = {}
    if cfg_path.is_file():
        try:
            sampler = json.loads(cfg_path.read_text()).get("sampler", {}) or {}
        except Exception:
            sampler = {}
    flags = {
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        "flash_attn": importlib.util.find_spec("flash_attn") is not None,
        "triton": importlib.util.find_spec("triton") is not None,
    }
    diagnostics = []
    if not flags["causal_conv1d"]:
        diagnostics.append({
            "id": "cap:causal_conv1d",
            "level": "warning",
            "title": "causal_conv1d fallback active",
            "detail": "causal_conv1d is not installed; PyTorch falls back to the reference implementation for causal_conv1d and chunk_gated_delta_rule. Output is unaffected, speed is lower.",
        })
    if not flags["triton"]:
        diagnostics.append({
            "id": "cap:triton",
            "level": "warning",
            "title": "Triton unavailable",
            "detail": "TorchInductor and fused GDN kernels are disabled.",
        })
    out = {
        "causal_conv1d": flags["causal_conv1d"],
        "flash_attn": flags["flash_attn"],
        "triton": flags["triton"],
        "default_shift": float(sampler.get("shift", 1.0)),
        "default_cfg_scale": float(sampler.get("cfg_scale", 1.0)),
        "supported_samplers": ["euler", "ab3", "midpoint"],
        "guidance_supported": False,
        "negative_caption_supported": False,
        "reference_audio_supported": False,
        "diagnostics": diagnostics,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
