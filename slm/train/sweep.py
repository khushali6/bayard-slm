"""Part 2 step 2: three small models for a short time, before the big run.

    python -m slm.train.sweep --data data/tokens --out runs/sweep --gpus 2

Runs (sequentially, each with DDP over --gpus):
  * s20m at three learning rates and two batch sizes  -> picks LR and batch size
  * s20m, s50m, s120m at the chosen LR for the same token budget -> loss vs compute
Then ``python -m slm.train.plots --sweep runs/sweep`` draws the plots and fits the power law.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PLAN = [
    # name, model, lr, micro_batch, grad_accum, tokens
    ("lr1e-3_bs32", "s20m", 1e-3, 8, 2, 6e7),
    ("lr3e-3_bs32", "s20m", 3e-3, 8, 2, 6e7),
    ("lr6e-4_bs32", "s20m", 6e-4, 8, 2, 6e7),
    ("lrbest_bs64", "s20m", None, 8, 4, 6e7),
    ("s50m", "s50m", None, 8, 2, 6e7),
    ("s120m", "s120m", None, 4, 4, 6e7),
]


def run(cmd: list[str]):
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def final_loss(run_dir: Path, last_n: int = 20) -> float:
    rows = [json.loads(line) for line in open(run_dir / "log.jsonl")]
    tr = [r["loss"] for r in rows if "loss" in r and "val_loss" not in r]
    va = [r["val_loss"] for r in rows if "val_loss" in r]
    return va[-1] if va else sum(tr[-last_n:]) / len(tr[-last_n:])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tokens")
    ap.add_argument("--out", default="runs/sweep")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every token budget (0.01 for a smoke test)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={a.gpus}"] if a.gpus > 1 else [sys.executable]
    best_lr = None
    for name, model, lr, mb, ga, tokens in PLAN:
        if lr is None:
            if best_lr is None:
                lrs = {n: final_loss(out / n) for n, *_ in PLAN[:3]}
                best = min(lrs, key=lrs.get)
                best_lr = [p[2] for p in PLAN if p[0] == best][0]
                (out / "lr_choice.json").write_text(json.dumps({"losses": lrs, "best_lr": best_lr}, indent=1))
                print(f"[sweep] best LR {best_lr} ({lrs})", flush=True)
            lr = best_lr
            if model != "s20m":
                lr = best_lr * (384 / {"s50m": 512, "s120m": 768}[model])  # lr ~ 1/width (muP-style transfer)
        rd = out / name
        if (rd / "log.jsonl").exists() and any("ckpt_" in p.name for p in rd.iterdir()):
            print(f"[sweep] {name} already done", flush=True)
            continue
        run(launcher + ["-m", "slm.train.trainer", "--model", model, "--data", a.data, "--out", str(rd),
                        "--lr", str(lr), "--micro-batch", str(mb), "--grad-accum", str(ga),
                        "--tokens", str(tokens * a.scale), "--seq-len", str(a.seq_len), "--dtype", a.dtype,
                        "--vocab-size", str(a.vocab_size), "--warmup", "100", "--eval-every", "200",
                        "--log-every", "10", "--save-every-min", "1000"])
    print("[sweep] done; now: python -m slm.train.plots --sweep", a.out)


if __name__ == "__main__":
    main()
