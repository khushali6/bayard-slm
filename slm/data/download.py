"""Stream the public pre-training sources into data/raw/<source>.jsonl.

    python -m slm.data.download --out data/raw --total-tokens 8e8

Streams (no full download), stops each source at its share of the budget
(~4 characters per token for English). Optional sources that fail are skipped
and logged, never silently replaced.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .sources import SOURCES

CHARS_PER_TOKEN = 4.2


def text_of(row: dict, field: str | None) -> str:
    if field and field in row:
        return row[field] or ""
    # unknown schema (e.g. parallel corpora): join every string column
    return "\n".join(str(v) for v in row.values() if isinstance(v, str) and v.strip())


def stream_source(src: dict, char_budget: float, out_path: Path) -> dict:
    from datasets import load_dataset

    kw = {"split": src.get("split", "train"), "streaming": True}
    if src.get("data_files"):
        kw["data_files"] = src["data_files"]
    ds = load_dataset(src["hf"], src.get("config"), **kw) if src.get("config") else load_dataset(src["hf"], **kw)
    n_docs = n_chars = 0
    t0 = time.time()
    # sentence-per-line corpora (IndicCorp v2 is shuffled sentences): join `group` non-empty lines per document,
    # so the short-document filter does not throw most of it away
    group = src.get("group_lines", 0)

    def docs():
        buf: list[str] = []
        for row in ds:
            t = text_of(row, src.get("field"))
            if not group:
                if t.strip():
                    yield t
                continue
            if t.strip():
                buf.append(t.strip())
            if len(buf) >= group:
                yield "\n".join(buf)
                buf = []
        if buf:
            yield "\n".join(buf)

    with open(out_path, "w", encoding="utf-8") as f:
        for t in docs():
            f.write(json.dumps({"text": t, "src": src["name"]}, ensure_ascii=False) + "\n")
            n_docs += 1
            n_chars += len(t)
            if n_docs % 20000 == 0:
                print(f"  {src['name']}: {n_docs} docs, {n_chars / 1e6:.0f}M chars, {time.time() - t0:.0f}s", flush=True)
            if n_chars >= char_budget:
                break
    return {"docs": n_docs, "chars": n_chars, "seconds": round(time.time() - t0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--total-tokens", type=float, default=8e8)
    ap.add_argument("--only", default=None, help="comma list of source names")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for src in SOURCES:
        if src["hf"] is None or (a.only and src["name"] not in a.only.split(",")):
            continue
        budget = a.total_tokens * src["share"] * CHARS_PER_TOKEN
        print(f"[download] {src['name']} ({src['licence']}): up to {budget / 1e6:.0f}M chars", flush=True)
        try:
            stats[src["name"]] = stream_source(src, budget, out / f"{src['name']}.jsonl")
        except Exception as e:
            if not src.get("optional"):
                raise
            print(f"[download] optional source {src['name']} skipped: {type(e).__name__}: {e}", flush=True)
            stats[src["name"]] = {"skipped": str(e)[:300]}
    (out / "download_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
