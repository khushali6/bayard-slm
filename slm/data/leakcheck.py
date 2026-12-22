"""Leak check: nothing in the test set, and nothing close to it, may be in training data.

    python -m slm.data.leakcheck --jobs data/jobs --clean data/clean --out docs/leak_check.md

1. Job data: every train/dev example is compared with every test example on its customer text
   (Job A message, Job B question): exact match after normalisation, and near match = character
   4-gram Jaccard >= 0.8 (MinHash LSH candidates, then exact Jaccard). Matching train examples
   are REMOVED from train.jsonl (the unfiltered file is kept as train.unfiltered.jsonl).
2. Test package records: ids and titles must not appear in the training catalogue.
3. Pre-training text: any 8-word sequence from a test message/question/answer found in the
   cleaned pre-training corpus, and any synthetic pre-training line equal to a test message.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

K, N_PERM, BANDS, ROWS, THRESH = 4, 32, 8, 4, 0.8
_rng = np.random.default_rng(7)
_A = _rng.integers(1, 1 << 31, N_PERM, dtype=np.uint64)
_B = _rng.integers(0, 1 << 31, N_PERM, dtype=np.uint64)
_P = np.uint64((1 << 61) - 1)


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^\w₹ ]+", " ", t.lower()).split())


def grams(t: str) -> set[str]:
    t = f" {t} "
    return {t[i:i + K] for i in range(max(1, len(t) - K + 1))}


def sig(gs: set[str]) -> np.ndarray:
    h = np.fromiter((zlib.crc32(g.encode()) for g in gs), dtype=np.uint64, count=len(gs))
    with np.errstate(over="ignore"):
        return ((np.outer(h, _A) + _B) % _P).min(axis=0)


def key_text(e: dict) -> str:
    return norm(e["message"] if e["job"] == "A" else e["question"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="data/jobs")
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--out", default="docs/leak_check.md")
    ap.add_argument("--no-filter", action="store_true")
    a = ap.parse_args(argv)
    jd = Path(a.jobs)
    test = [json.loads(line) for line in open(jd / "test.jsonl", encoding="utf-8")]
    t_keys = [key_text(e) for e in test]
    t_exact = set(t_keys)
    t_grams = [grams(k) for k in t_keys]
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for i, g in enumerate(t_grams):
        s = sig(g)
        for b in range(BANDS):
            buckets.setdefault((b, s[b * ROWS:(b + 1) * ROWS].tobytes()), []).append(i)

    def leaks(text: str) -> tuple[str | None, float]:
        k = norm(text)
        if k in t_exact:
            return "exact", 1.0
        g = grams(k)
        s = sig(g)
        cands = {i for b in range(BANDS) for i in buckets.get((b, s[b * ROWS:(b + 1) * ROWS].tobytes()), [])}
        best = max((len(g & t_grams[i]) / len(g | t_grams[i]) for i in cands), default=0.0)
        return ("near", best) if best >= THRESH else (None, best)

    report = ["# Leak check", "", f"Test set: {len(test)} examples ({sum(e['job'] == 'A' for e in test)} Job A, "
              f"{sum(e['job'] == 'B' for e in test)} Job B). Near match = character 4-gram Jaccard >= {THRESH}.", ""]
    for split in ("train", "dev"):
        p = jd / f"{split}.jsonl"
        src = jd / f"{split}.unfiltered.jsonl"
        if not src.exists():
            shutil.copy(p, src)
        rows = [json.loads(line) for line in open(src, encoding="utf-8")]
        kept, n_exact, n_near, examples = [], 0, 0, []
        for e in rows:
            kind, sc = leaks(e["message"] if e["job"] == "A" else e["question"])
            if kind == "exact":
                n_exact += 1
            elif kind == "near":
                n_near += 1
            if kind:
                if len(examples) < 5:
                    examples.append(f"`{(e.get('message') or e.get('question'))[:80]}` ({kind}, {sc:.2f})")
                continue
            kept.append(e)
        if not a.no_filter:
            with open(p, "w", encoding="utf-8") as f:
                for e in kept:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        report += [f"## {split}.jsonl vs test", "",
                   f"- {len(rows)} examples checked: {n_exact} exact and {n_near} near matches of a test example "
                   f"-> **removed**; {len(kept)} kept.",
                   "- e.g. " + "; ".join(examples) if examples else "- none found", ""]
    cat_tr = json.load(open(jd / "catalog_train.json", encoding="utf-8"))
    cat_te = json.load(open(jd / "catalog_test.json", encoding="utf-8"))
    ids = {r["id"] for r in cat_tr} & {r["id"] for r in cat_te}
    titles = {r["title"].lower() for r in cat_tr} & {r["title"].lower() for r in cat_te}
    report += ["## Package records", "", f"- test package ids also in the training catalogue: {len(ids)}",
               f"- test package titles also in the training catalogue: {len(titles)}", ""]
    # pre-training corpus
    ngr: set[str] = set()  # exact strings, not 32-bit hashes: a crc32 set gives false matches at corpus scale
    for e in test:
        for t in ([e["message"]] if e["job"] == "A" else [e["question"], e["gold_answer"]]):
            w = norm(t).split()
            ngr.update(" ".join(w[i:i + 8]) for i in range(len(w) - 7))
    hits, line_hits, scanned, dropped = Counter(), 0, 0, 0
    seen_grams: Counter = Counter()
    cd = Path(a.clean)
    for f in sorted(cd.glob("*.jsonl")) if cd.exists() else []:
        ours = f.stem == "synthetic-travel"  # our own text: overlapping documents are removed, not just counted
        keep_lines = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                t = json.loads(line)["text"]
                scanned += 1
                w = norm(t).split()
                found = {g for i in range(len(w) - 7) if (g := " ".join(w[i:i + 8])) in ngr}
                if found:
                    hits[f.stem] += 1
                    seen_grams.update(found)
                if ours:
                    line_hits += sum(1 for ln in t.split("\n") if norm(ln) in t_exact)
                    if found:
                        dropped += 1
                    else:
                        keep_lines.append(line)
        if ours and dropped and not a.no_filter:
            f.write_text("".join(keep_lines), encoding="utf-8")
    report += ["## Pre-training corpus", "", f"- documents scanned: {scanned:,}",
               f"- documents containing an 8-word sequence from a test example: {sum(hits.values())}"
               + (" (" + ", ".join(f"{k}: {v}" for k, v in hits.most_common()) + ")" if hits else ""),
               f"- synthetic pre-training lines equal to a test message: {line_hits}",
               f"- synthetic-travel documents sharing an 8-word sequence with test: {dropped} -> "
               + ("**removed** before tokenizer training and packing" if not a.no_filter else "not removed (--no-filter)")]
    if seen_grams:
        report += ["- most frequent shared 8-word sequences (template phrases, not test answers, if they are generic):"]
        report += [f"  - `{g}` ({n} docs)" for g, n in seen_grams.most_common(8)]
    report.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
