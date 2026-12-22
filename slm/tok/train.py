"""Train our tokenizer on a sample of the cleaned data plus the domain text.

    python -m slm.tok.train --clean data/clean --jobs data/jobs/train.jsonl --out artifacts/tokenizer.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..chat import SYSTEM
from ..data.catalog import render_record
from ..infer.grammar import segments_text
from .tokenizer import train_tokenizer

QUOTA = {"fineweb-edu": 0.55, "wikipedia-en": 0.2, "indiccorp-v2-en": 0.08, "phinc": 0.05, "synthetic-travel": 0.07}


def texts(clean: Path, jobs: str | None, total_chars: float):
    for src, q in QUOTA.items():
        p = clean / f"{src}.jsonl"
        if not p.exists():
            continue
        n = 0
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                t = json.loads(line)["text"]
                yield t
                n += len(t)
                if n >= q * total_chars:
                    break
    yield SYSTEM
    if jobs:  # ~5%: customer messages, JSON targets, answers and rendered records
        n = 0
        for line in open(jobs, encoding="utf-8"):
            e = json.loads(line)
            if e["job"] == "A":
                parts = [e["message"], *e.get("history", []), segments_text(e["gold"])]
            else:
                parts = [e["question"], e["gold_answer"], "\n".join(render_record(r) for r in e["records"])]
            for t in parts:
                yield t
                n += len(t)
            if n >= 0.05 * total_chars:
                break


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--jobs", default="data/jobs/train.jsonl")
    ap.add_argument("--out", default="artifacts/tokenizer.json")
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--chars", type=float, default=4e8)
    a = ap.parse_args(argv)
    train_tokenizer(texts(Path(a.clean), a.jobs, a.chars), a.vocab_size, a.out)
    print(f"[tok] saved {a.out}")


if __name__ == "__main__":
    main()
