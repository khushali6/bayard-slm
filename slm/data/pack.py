"""Tokenize the cleaned text into flat uint16 files for pre-training.

    python -m slm.data.pack --clean data/clean --tokenizer artifacts/tokenizer.json --out data/tokens --total-tokens 8e8

Each document becomes <|bos|> text <|eos|>. 0.5% of documents of every source go to val.bin
(held-out text for perplexity), chosen by a hash of the text so the split is reproducible.
Small sources can be repeated (``upsample`` in sources.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..tok.tokenizer import Tok
from .sources import SOURCES


def is_val(text: str, frac: float) -> bool:
    h = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
    return (h % 10000) < frac * 10000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--out", default="data/tokens")
    ap.add_argument("--total-tokens", type=float, default=8e8)
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--batch", type=int, default=2000)
    a = ap.parse_args(argv)
    tok = Tok(a.tokenizer)
    assert tok.vocab_size < 65536
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ftr = open(out / "train.bin", "wb")
    fva = open(out / "val.bin", "wb")
    stats = {}
    for src in SOURCES:
        p = Path(a.clean) / f"{src['name']}.jsonl"
        if not p.exists():
            print(f"[pack] {src['name']}: no cleaned file, skipped")
            continue
        budget = a.total_tokens * src["share"]
        reps = src.get("upsample", 1)
        n_tr = n_va = n_docs = 0
        done = False
        for rep in range(reps):
            buf = []
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    buf.append(json.loads(line)["text"])
                    if len(buf) >= a.batch:
                        n_tr, n_va, n_docs, done = flush(tok, buf, ftr, fva, a, budget, n_tr, n_va, n_docs, rep)
                        buf = []
                        if done:
                            break
                if buf and not done:
                    n_tr, n_va, n_docs, done = flush(tok, buf, ftr, fva, a, budget, n_tr, n_va, n_docs, rep)
            if done:
                break
        stats[src["name"]] = {"train_tokens": n_tr, "val_tokens": n_va, "docs": n_docs, "repeats": reps}
        print(f"[pack] {src['name']}: {n_tr / 1e6:.1f}M train tokens, {n_va / 1e6:.2f}M val tokens", flush=True)
    ftr.close()
    fva.close()
    stats["total_train_tokens"] = sum(v["train_tokens"] for v in stats.values() if isinstance(v, dict))
    (out / "pack_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def flush(tok, texts, ftr, fva, a, budget, n_tr, n_va, n_docs, rep):
    enc = tok.encode_batch(texts)
    for t, ids in zip(texts, enc):
        arr = np.asarray([tok.bos] + ids + [tok.eos], dtype=np.uint16)
        if is_val(t, a.val_frac):
            if rep == 0:  # held-out docs are never repeated or trained on
                arr.tofile(fva)
                n_va += len(arr)
            continue
        arr.tofile(ftr)
        n_tr += len(arr)
        n_docs += 1
        if n_tr >= budget:
            return n_tr, n_va, n_docs, True
    return n_tr, n_va, n_docs, False


if __name__ == "__main__":
    main()
