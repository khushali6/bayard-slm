"""Part 4 step 8: from what chat length is reading the KV cache from ROM faster than recomputing it?

    python -m slm crossover --model-dir artifacts/final --out docs/results/crossover.json

For each chat length L we time (median of --reps):
  * recompute: a prefill of L tokens from scratch on the serving device;
  * ROM read:  read + checksum-verify L/16 block files and copy them to the device, with the OS
               page cache dropped first (posix_fadvise DONTNEED after fsync) = a real disk read,
               and also warm (file already in the page cache).
The engine uses the crossover: chats shorter than it are recomputed instead of read.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

import torch

from ..config import get_config
from ..io import load_model, pick_device
from ..model import SLM, model_fingerprint
from .rom import RomHeader, RomStore

B = 16


def sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def measure(model, dev, dtype, lengths, reps=5) -> list[dict]:
    mid = model_fingerprint(model)
    c = model.cfg
    rows = []
    with tempfile.TemporaryDirectory() as td:
        rom = RomStore(td, mid)
        for L in lengths:
            toks = torch.randint(10, c.vocab_size, (L,), device=dev)
            model.forward_cached(toks[:16], 0, None, None)  # warm-up
            t_rec = []
            for _ in range(reps):
                sync(dev)
                t0 = time.perf_counter()
                _, k, v = model.forward_cached(toks, 0, None, None)
                sync(dev)
                t_rec.append(time.perf_counter() - t0)
            kv = torch.stack([k, v], 1).to(dtype)  # [L, 2, H, T, hd]
            nb = (L + B - 1) // B
            for i in range(nb):
                blk = torch.zeros((c.n_layers, 2, c.n_kv_heads, B, c.head_dim), dtype=dtype)
                part = kv[:, :, :, i * B:(i + 1) * B].cpu()
                blk[:, :, :, :part.shape[3]] = part
                rom.write_sync(RomHeader(mid, f"len{L}", i, [0] * part.shape[3], "x", str(dtype).split(".")[1],
                                         list(blk.shape)), blk)
            for i in range(nb):  # make sure data is on disk so DONTNEED really evicts it
                fd = os.open(rom.path(f"len{L}", i), os.O_RDONLY)
                os.fsync(fd)
                os.close(fd)
            res = {}
            for mode in ("cold", "warm"):
                ts = []
                for _ in range(reps):
                    sync(dev)
                    t0 = time.perf_counter()
                    for i in range(nb):
                        _, t = rom.read(f"len{L}", i, drop_page_cache=(mode == "cold"))
                        t.to(dev, non_blocking=True)
                    sync(dev)
                    ts.append(time.perf_counter() - t0)
                res[mode] = statistics.median(ts)
            rows.append({"tokens": L, "blocks": nb, "recompute_s": statistics.median(t_rec),
                         "rom_read_cold_s": res["cold"], "rom_read_warm_s": res["warm"],
                         "bytes": nb * blk.numel() * blk.element_size()})
            print(rows[-1], flush=True)
        rom.close()
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--random", default=None, help="use a random-weight preset instead (e.g. tiny, s120m, 1b)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lengths", default="16,32,64,128,256,512,1024,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="docs/results/crossover.json")
    a = ap.parse_args(argv)
    dev, dtype = pick_device(a.device)
    if a.model_dir:
        model = load_model(a.model_dir, dev, dtype)
    else:
        torch.manual_seed(0)
        model = SLM(get_config(a.random or "tiny")).to(dev, dtype).eval()
    rows = measure(model, dev, dtype, [int(x) for x in a.lengths.split(",")], a.reps)
    cross = next((r["tokens"] for r in rows if r["rom_read_cold_s"] < r["recompute_s"]), None)
    out = {"device": str(dev) if dev == "cpu" else torch.cuda.get_device_name(0), "dtype": str(dtype),
           "model": model.cfg.name, "params": model.cfg.n_params(), "rows": rows,
           "crossover_tokens_cold": cross,
           "crossover_tokens_warm": next((r["tokens"] for r in rows if r["rom_read_warm_s"] < r["recompute_s"]), None)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        x = [r["tokens"] for r in rows]
        ax.plot(x, [1000 * r["recompute_s"] for r in rows], "o-", label="recompute (prefill)", color="#2a6fdb")
        ax.plot(x, [1000 * r["rom_read_cold_s"] for r in rows], "s-", label="read from ROM (cold)", color="#e8590c")
        ax.plot(x, [1000 * r["rom_read_warm_s"] for r in rows], "^--", label="read from ROM (page cache)", color="#868e96")
        if cross:
            ax.axvline(cross, color="#2f9e44", ls=":", label=f"crossover ≈ {cross} tokens")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("chat length (tokens)")
        ax.set_ylabel("time to restore KV cache (ms)")
        ax.set_title(f"ROM vs recompute ({out['device']}, {model.cfg.name})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(Path(a.out).with_suffix(".png"), dpi=150)
    except Exception as e:
        print("plot skipped:", e)
    print(f"crossover (cold ROM): {cross} tokens")


if __name__ == "__main__":
    main()
