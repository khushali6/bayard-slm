"""Compare our tokenizer with GPT-2's on this task's text (Part 1 "show us").

    python -m slm.tok.compare --ours artifacts/tokenizer.json --jobs data/jobs/test.jsonl --clean data/clean
Writes docs/tokenizer_comparison.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data.catalog import render_record
from .tokenizer import Tok

PROBES = ["₹40,000", "₹1,20,000 per adult", "5N 6D", "5n 6d coorg for 4 of us, no Mysore, cheapest pls",
          "10000 wala", "sabse sasta wala package chahiye bhai", "hum 4 log hai, 2 bachhe",
          "Goa Escape 5N 6D", "kitne ka hai 4 star?", "Thiruvananthapuram", "Kanyakumari", "Chikmagalur"]


def gpt2():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        return lambda s: enc.encode(s), lambda ids: [enc.decode([i]) for i in ids]
    except Exception:
        from tokenizers import Tokenizer

        t = Tokenizer.from_pretrained("gpt2")
        return (lambda s: t.encode(s).ids), (lambda ids: [t.decode([i]) for i in ids])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="artifacts/tokenizer.json")
    ap.add_argument("--jobs", default="data/jobs/test.jsonl")
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--out", default="docs/tokenizer_comparison.md")
    a = ap.parse_args(argv)
    ours = Tok(a.ours)
    g_enc, g_pieces = gpt2()

    def o_pieces(ids):
        return [ours.tk.decode([i]) for i in ids]

    lines = ["# Tokenizer comparison: ours (byte-level BPE, 32k) vs GPT-2 (byte-level BPE, 50k)", "",
             "## How each one splits the hard strings", "", "| text | ours | GPT-2 |", "|---|---|---|"]
    for p in PROBES:
        oi, gi = ours.encode_text(p), g_enc(p)
        lines.append(f"| `{p}` | {len(oi)}: {' · '.join(repr(x)[1:-1] for x in o_pieces(oi))} | "
                     f"{len(gi)}: {' · '.join(repr(x)[1:-1] for x in g_pieces(gi))} |")
    corpora = {}
    exs = [json.loads(line) for line in open(a.jobs, encoding="utf-8")]
    corpora["Job A customer messages (test)"] = [e["message"] for e in exs if e["job"] == "A"]
    corpora["Job B records (test)"] = [render_record(r) for e in exs if e["job"] == "B" for r in e["records"]]
    for src in ("fineweb-edu", "wikipedia-en", "phinc", "indiccorp-v2-en"):
        p = Path(a.clean) / f"{src}.jsonl"
        if p.exists():
            docs = []
            with open(p, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if i >= 2000:
                        break
                    docs.append(json.loads(line)["text"])
            corpora[f"{src} (2,000 docs)"] = docs
    lines += ["", "## Tokens per 100 characters (lower is better)", "",
              "| text | chars | ours | GPT-2 | ours / GPT-2 |", "|---|---|---|---|---|"]
    for name, docs in corpora.items():
        ch = sum(len(d) for d in docs)
        o = sum(len(ours.encode_text(d)) for d in docs)
        g = sum(len(g_enc(d)) for d in docs)
        lines.append(f"| {name} | {ch:,} | {100 * o / ch:.1f} | {100 * g / ch:.1f} | {o / g:.2f} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
