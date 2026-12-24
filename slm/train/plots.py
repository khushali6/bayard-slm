"""Plots from our own training logs (Part 2 "show us").

    python -m slm.train.plots --sweep runs/sweep --main runs/pretrain_1b --sft runs/sft_1b --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#2a6fdb", "#e8590c", "#2f9e44", "#9c36b5", "#c92a2a", "#868e96"]


def read(run: Path):
    rows = [json.loads(line) for line in open(run / "log.jsonl")]
    tr = [r for r in rows if "loss" in r and "val_loss" not in r]
    va = [r for r in rows if "val_loss" in r]
    meta = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    return tr, va, meta


def smooth(y, k=9):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def sweep_plots(sweep: Path, out: Path, budget_flops: float | None) -> dict:
    runs = sorted(p for p in sweep.iterdir() if (p / "log.jsonl").exists())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    finals = {}
    for i, r in enumerate(runs):
        tr, va, meta = read(r)
        if not tr:
            continue
        f = np.array([x["flops"] for x in tr])
        lo = smooth([x["loss"] for x in tr])
        label = f"{r.name} ({meta.get('n_params', 0) / 1e6:.0f}M, lr={meta.get('args', {}).get('lr', 0):.2g})"
        ax[0].plot(f, lo, color=COLORS[i % len(COLORS)], label=label, lw=1.4)
        finals[r.name] = {"flops": float(f[-1]), "loss": float(va[-1]["val_loss"] if va else lo[-1]),
                          "params": meta.get("n_params"), "lr": meta.get("args", {}).get("lr"),
                          "tokens_per_step": meta.get("tokens_per_step")}
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("training compute (FLOPs)")
    ax[0].set_ylabel("train loss (smoothed)")
    ax[0].set_title("Loss vs compute: three small models")
    ax[0].legend(fontsize=7)
    # power-law fit through the size runs' final points: L(C) = a * C^-b
    size_runs = [v for k, v in finals.items() if k.startswith("s") or k.startswith("lrbest")]
    fit = {}
    if len(size_runs) >= 2:
        C = np.array([v["flops"] for v in size_runs])
        L = np.array([v["loss"] for v in size_runs])
        b, loga = np.polyfit(np.log(C), np.log(L), 1)
        fit = {"a": float(np.exp(loga)), "b": float(-b)}
        cs = np.logspace(np.log10(C.min()), np.log10(max(C.max(), budget_flops or C.max())), 50)
        ax[1].plot(cs, fit["a"] * cs ** (-fit["b"]), "--", color="#868e96", label=f"fit L = {fit['a']:.2f}·C^-{fit['b']:.3f}")
        ax[1].scatter(C, L, color=COLORS[0], zorder=3, label="final loss of each size")
        if budget_flops:
            pred = fit["a"] * budget_flops ** (-fit["b"])
            fit["budget_flops"], fit["predicted_loss_at_budget"] = budget_flops, float(pred)
            ax[1].scatter([budget_flops], [pred], marker="*", s=160, color=COLORS[1], zorder=4,
                          label=f"1B run budget → predicted {pred:.2f}")
        ax[1].set_xscale("log")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("training compute (FLOPs)")
        ax[1].set_ylabel("final loss")
        ax[1].set_title("Compute-optimal frontier and extrapolation")
        ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "sweep_loss_vs_compute.png", dpi=150)
    plt.close(fig)
    lr_runs = {k: v for k, v in finals.items() if k.startswith("lr") and k.endswith("bs32")}
    if lr_runs:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        xs = sorted(lr_runs.values(), key=lambda v: v["lr"])
        ax.plot([v["lr"] for v in xs], [v["loss"] for v in xs], "o-", color=COLORS[0])
        ax.set_xscale("log")
        ax.set_xlabel("peak learning rate")
        ax.set_ylabel("final val loss")
        ax.set_title("LR sweep (s20m, same tokens)")
        fig.tight_layout()
        fig.savefig(out / "sweep_lr.png", dpi=150)
        plt.close(fig)
    summary = {"runs": finals, "fit": fit}
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def curve(run: Path, out: Path, name: str, title: str):
    tr, va, meta = read(run)
    fig, ax = plt.subplots(figsize=(7, 4))
    t = np.array([x["tokens"] for x in tr]) / 1e9
    ax.plot(t, smooth([x["loss"] for x in tr]), color=COLORS[0], label="train loss (smoothed)")
    if va:
        ax.plot([x["tokens"] / 1e9 for x in va], [x["val_loss"] for x in va], "o-", color=COLORS[1], ms=3,
                label="held-out loss")
    skipped = [x for x in tr if x.get("skipped")]
    if skipped:
        ax.scatter([x["tokens"] / 1e9 for x in skipped], [x["loss"] for x in skipped], marker="x", color="#c92a2a",
                   label=f"fp16 overflow, step skipped ({len(skipped)})")
    ax.set_xlabel("tokens seen (billions)")
    ax.set_ylabel("loss (nats/token)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    hrs = max((x.get("hours", 0) for x in tr), default=0)
    return {"final_train_loss": float(np.mean([x["loss"] for x in tr[-20:]])) if tr else None,
            "final_val_loss": va[-1]["val_loss"] if va else None, "final_val_ppl": va[-1].get("val_ppl") if va else None,
            "tokens": tr[-1]["tokens"] if tr else 0, "hours": hrs, "device": meta.get("device"), "world": meta.get("world")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=None)
    ap.add_argument("--main", default=None)
    ap.add_argument("--sft", default=None)
    ap.add_argument("--budget-flops", type=float, default=None)
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    if a.sweep:
        res["sweep"] = sweep_plots(Path(a.sweep), out, a.budget_flops)
    if a.main:
        res["pretrain"] = curve(Path(a.main), out, "pretrain_loss.png", "1B pre-training (from random weights)")
    if a.sft:
        res["sft"] = curve(Path(a.sft), out, "sft_loss.png", "Fine-tuning on Job A + Job B")
    (out / "training_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
