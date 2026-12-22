"""Turn the newest training checkpoint into an inference model dir.

    python -m slm.train.export --run runs/pretrain_1b --tokenizer artifacts/tokenizer.json --out artifacts/base
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch

from ..config import ModelConfig
from ..io import save_model
from ..model import SLM
from .trainer import latest_ckpt


def export(run: str, tokenizer: str, out: str, dtype: str = "float16"):
    from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

    run_p = Path(run)
    ck = latest_ckpt(run_p)
    assert ck is not None, f"no complete checkpoint in {run}"
    meta = json.loads((run_p / "run.json").read_text())
    cfg = ModelConfig.from_dict(meta["config"])
    with tempfile.TemporaryDirectory() as td:
        pt = Path(td) / "full.pt"
        dcp_to_torch_save(str(ck), str(pt))
        sd = torch.load(pt, map_location="cpu", weights_only=False)["model"]
    model = SLM(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not [m for m in missing if m != "lm_head.weight"] and not unexpected, (missing, unexpected)
    state = json.loads((ck / "trainer_state.json").read_text())
    save_model(model, out, dtype=getattr(torch, dtype),
               extra={"from_run": str(run_p), "checkpoint": ck.name, "step": state["step"],
                      "tokens": state["tokens"], "train_hours": state.get("hours")})
    shutil.copy(tokenizer, Path(out) / "tokenizer.json")
    cal = run_p / "calibration.json"
    if cal.exists():
        shutil.copy(cal, Path(out) / "calibration.json")
    print(f"[export] {ck} -> {out} ({cfg.n_params() / 1e6:.0f}M params, step {state['step']})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16")
    a = ap.parse_args(argv)
    export(a.run, a.tokenizer, a.out, a.dtype)


if __name__ == "__main__":
    main()
