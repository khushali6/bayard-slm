"""Saving / loading a model directory: config.json + model.pt (+ tokenizer.json, calibration.json)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import ModelConfig
from .model import SLM


DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device(device: str = "auto", dtype: str | None = None) -> tuple[str, torch.dtype]:
    """GPU: bf16 where supported, else fp16. CPU: fp32 unless ``dtype`` says otherwise (bf16 halves the memory
    and is fast on CPUs with AMX / AVX-512 BF16)."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype and dtype != "auto":
        return device, DTYPES[dtype]
    if device.startswith("cuda"):
        major = torch.cuda.get_device_capability()[0]
        return device, torch.bfloat16 if major >= 8 else torch.float16
    return device, torch.float32


def save_model(model: SLM, out_dir: str | Path, dtype: torch.dtype = torch.float16, extra: dict | None = None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(model.cfg.to_json())
    sd = {k: v.detach().to("cpu", dtype) for k, v in model.state_dict().items() if k != "lm_head.weight" or not model.cfg.tie_embeddings}
    torch.save(sd, out / "model.pt")
    if extra:
        (out / "meta.json").write_text(json.dumps(extra, indent=2))


def load_model(model_dir: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> SLM:
    d = Path(model_dir)
    cfg = ModelConfig.from_dict(json.loads((d / "config.json").read_text()))
    with torch.device("meta"):
        model = SLM(cfg)
    sd = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
    model = model.to_empty(device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if m != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    if cfg.tie_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    return model.to(device=device, dtype=dtype).eval()


def load_calibration(model_dir: str | Path) -> dict:
    p = Path(model_dir) / "calibration.json"
    return json.loads(p.read_text()) if p.exists() else {}
