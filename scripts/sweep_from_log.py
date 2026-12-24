"""Rebuild the sweep run folders (log.jsonl + run.json) from the console log of `pipeline.sh sweep`.

The trainer prints every log record to stdout, so the console log alone is enough to redraw the plots:
    python scripts/sweep_from_log.py docs/results/sweep/sweep_kaggle.log /tmp/sweep_runs
    python -m slm.train.plots --sweep /tmp/sweep_runs --out docs/figures
"""
import json
import re
import sys
from pathlib import Path


def main(log_path: str, out_dir: str):
    out = Path(out_dir)
    cur, f = None, None
    for line in open(log_path, encoding="utf-8", errors="replace"):
        m = re.search(r"-m slm\.train\.trainer (.*)", line)
        if m:
            args = m.group(1).split()
            kv = {args[i][2:].replace("-", "_"): args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--")}
            cur = out / Path(kv["out"]).name
            cur.mkdir(parents=True, exist_ok=True)
            if f:
                f.close()
            f = open(cur / "log.jsonl", "w")
            meta = {"args": {"lr": float(kv["lr"]), "model": kv["model"], "micro_batch": int(kv["micro_batch"]),
                             "grad_accum": int(kv["grad_accum"])}}
            (cur / "run.json").write_text(json.dumps(meta, indent=1))
            continue
        m = re.match(r"\[start\] \S+: ([\d.]+)M params, (\d+) steps x (\d+) tokens", line)
        if m and cur:
            meta = json.loads((cur / "run.json").read_text())
            meta.update(n_params=int(float(m.group(1)) * 1e6), max_steps=int(m.group(2)), tokens_per_step=int(m.group(3)))
            (cur / "run.json").write_text(json.dumps(meta, indent=1))
        if line.startswith('{"step"') and f:
            f.write(line)
    if f:
        f.close()
    for d in sorted(out.iterdir()):
        print(d.name, sum(1 for _ in open(d / "log.jsonl")), "records")


if __name__ == "__main__":
    main(*sys.argv[1:3])
