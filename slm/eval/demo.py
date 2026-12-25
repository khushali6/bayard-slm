"""Demo video step 3: 5 examples picked at random *by this script*, answered live.

    python -m slm demo            # model in artifacts/final, test set data/eval/test.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import time

from ..infer.run import build
from .evaluate import FIELDS, b_correct, field_ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/final")
    ap.add_argument("--test", default="data/eval/test.jsonl")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else int(time.time())
    rows = [json.loads(line) for line in open(a.test, encoding="utf-8")]
    pick = random.Random(seed).sample(rows, a.n)
    print(f"random seed {seed}: picked {[e['id'] for e in pick]} out of {len(rows)} test examples\n")
    eng, tok, ans, _ = build(a.model_dir, a.device)
    for e in pick:
        t0 = time.time()
        print("=" * 100)
        if e["job"] == "A":
            print(f"[Job A] history: {e.get('history')}\n        message: {e['message']!r}")
            obj, conf = ans.job_a(e["id"], e.get("history", []), e["message"])
            print(f"  model: {json.dumps(obj, ensure_ascii=False)}  (confidence {conf:.2f})")
            print(f"  gold : {json.dumps(e['gold'], ensure_ascii=False)}")
            bad = [f for f in FIELDS if not field_ok(f, obj.get(f), e["gold"][f])]
            if sorted(obj["deliver"]) != sorted(e["gold"]["deliver"]):
                bad.append("deliver")
            print(f"  -> {'all fields right' if not bad else 'wrong: ' + ', '.join(bad)}  ({time.time() - t0:.1f}s)")
        else:
            print(f"[Job B] question: {e['question']!r}  ({len(e['records'])} records)")
            for r in e["records"]:
                print(f"        {r['id']} {r['status']:9s} {r['title']} | days {r['days']} | tiers {r['tiers']}")
            answer, conf, raw = ans.job_b(e["id"], e["question"], e["records"])
            print(f"  model raw : {raw}")
            print(f"  final     : {answer}  (confidence {conf:.2f})")
            print(f"  gold      : {e['gold_answer']}")
            print(f"  -> {'correct' if b_correct(answer, e) else 'not matching gold facts'}  ({time.time() - t0:.1f}s)")
    eng.shutdown()


if __name__ == "__main__":
    main()
