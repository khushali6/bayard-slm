"""Script-generated travel text for pre-training (from the TRAIN catalogue only).

Package descriptions with ₹ prices in Indian digit grouping, "5N 6D" durations,
and Hinglish chat lines, so the tokenizer and the base model see this
domain's surface forms. Nothing here comes from the test catalogue.
"""
from __future__ import annotations

import argparse
import json
import random

from .catalog import DISPLAY, build_catalog, fmt_inr
from .synth_jobs import gen_job_a

OPENERS = ["Discover", "Experience", "Enjoy", "Explore", "Unwind in", "Fall in love with"]


def describe(rec: dict, rng: random.Random) -> str:
    places = " and ".join(DISPLAY.get(p, p.title()) for p in rec["places"])
    s = [f"{rec['title']}: {rng.choice(OPENERS)} {places} on this {rec['days']}-day, {rec['days'] - 1}-night holiday."]
    for star, price in rec["tiers"].items():
        hotel = rec["hotels"].get(star, "a partner hotel")
        if price is None:
            s.append(f"The {star}-star plan stays at {hotel}; its price is to be confirmed.")
        else:
            s.append(f"The {star}-star plan stays at {hotel} and costs ₹{fmt_inr(price)} per adult"
                     f" ({rng.choice(['Rs.', 'INR', 'Rs'])} {price:,} per person).")
    s.append("Includes " + ", ".join(rec["inclusions"]) + ".")
    if rng.random() < 0.5:
        s.append(f"Ideal for a {rng.choice(['family', 'couple', 'group of friends', 'solo traveller'])}; "
                 f"{rng.choice(['book early for the best rates', 'prices are per adult on twin sharing', 'child rates on request'])}.")
    return " ".join(s)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic-travel.jsonl")
    ap.add_argument("--docs", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude", default="data/jobs/test.jsonl", help="never emit a line equal to a test message")
    a = ap.parse_args(argv)
    from pathlib import Path

    from .leakcheck import norm

    banned = set()
    if Path(a.exclude).exists():
        for line in open(a.exclude, encoding="utf-8"):
            e = json.loads(line)
            banned.add(norm(e.get("message") or e.get("question") or ""))
    rng = random.Random(a.seed)
    cat = build_catalog("train", seed=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(a.docs):
            if rng.random() < 0.6:
                recs = rng.sample(cat, rng.randint(1, 4))
                text = "\n".join(describe(r, rng) for r in recs)
            else:  # a short Hinglish customer chat (messages only)
                msgs = [gen_job_a(rng, i, "train", cat)["message"] for _ in range(rng.randint(3, 8))]
                text = "\n".join(m for m in msgs if norm(m) not in banned) or "namaste"
            f.write(json.dumps({"text": text, "src": "synthetic-travel"}, ensure_ascii=False) + "\n")
    print(f"[synth_text] wrote {a.docs} docs to {a.out}")


if __name__ == "__main__":
    main()
