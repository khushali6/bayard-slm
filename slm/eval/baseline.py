"""Part 3 step 5: the pre-trained model (no fine-tuning) with a few examples in its prompt.

    python -m slm.eval.baseline --model-dir artifacts/base --train data/jobs/train.jsonl \\
        --test data/jobs/test.jsonl --out preds/baseline_test.jsonl

The base model never saw our control tokens, so the prompt is plain text:
3 Job A examples and 1 Job B example (from the TRAIN split), then the query.
That few-shot block is the same for every query, so the engine stores it once
as shared blocks. Job A uses the same JSON grammar (so JSON is valid and we
compare content); Job B output is cut at the first newline and passed through
the same record check. ``--no-verifier`` keeps the raw Job B text.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

import torch

from ..data.catalog import render_record
from ..engine.engine import Engine, EngineConfig
from ..infer.grammar import JobADecoder, safe_conf, segments_text
from ..infer.places import candidates as place_candidates
from ..infer.verifier import enforce
from ..io import load_model, pick_device
from ..tok.tokenizer import Tok


def shots(train: list[dict], seed: int = 0) -> str:
    rng = random.Random(seed)
    A = rng.sample([e for e in train if e["job"] == "A" and e["gold"]["places"]], 3)
    Bx = [e for e in train if e["job"] == "B" and e["qtype"] == "tier_price" and len(e["records"]) <= 3]
    b = rng.choice(Bx)
    s = "Read each customer message and write it as JSON. Then answer a question using only the package records.\n\n"
    for e in A:
        s += f"Message: {e['message']}\nJSON: {segments_text(e['gold'])}\n\n"
    s += "Records:\n" + "\n".join(render_record(r) for r in b["records"]) + f"\nQuestion: {b['question']}\nAnswer: {b['gold_answer']}\n\n"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="artifacts/base")
    ap.add_argument("--train", default="data/jobs/train.jsonl")
    ap.add_argument("--test", default="data/jobs/test.jsonl")
    ap.add_argument("--out", default="preds/baseline_test.jsonl")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--no-verifier", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-copy-places", action="store_true",
                    help="free place strings in Job A (default: places from the message, as the fine-tuned model)")
    ap.add_argument("--only-job", choices=["A", "B"], default=None)
    ap.add_argument("--resume", action="store_true", help="keep the lines already in --out")
    a = ap.parse_args(argv)
    dev, dtype = pick_device(a.device)
    model = load_model(a.model_dir, dev, dtype)
    tok = Tok(Path(a.model_dir) / "tokenizer.json")
    train = [json.loads(line) for line in open(a.train, encoding="utf-8")]
    prefix = [tok.bos] + tok.encode_text(shots(train))
    tmp = tempfile.mkdtemp()
    eng = Engine(model, EngineConfig(fast_blocks=4096 if str(dev).startswith("cuda") else 512, ram_blocks=8192, rom_dir=tmp, device=dev, keep_cache=False,
                                     dtype={torch.float32: "float32", torch.float16: "float16", torch.bfloat16: "bfloat16"}[dtype]),
                 prefix)
    dec = JobADecoder(tok)
    nl = {i for i, s in enumerate(tok.token_strings()) if "\n" in s}
    banned = torch.tensor(sorted(tok.special_ids), dtype=torch.long)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and Path(a.out).exists():
        done = {json.loads(x)["id"] for x in open(a.out, encoding="utf-8") if x.endswith("\n")}
    with open(a.out, "a" if a.resume else "w", encoding="utf-8") as f:
        for n, line in enumerate(open(a.test, encoding="utf-8")):
            if a.limit and n >= a.limit:
                break
            e = json.loads(line)
            if e["id"] in done or (a.only_job and e["job"] != a.only_job):
                continue
            if e["job"] == "A":
                q = prefix + tok.encode_text(f"Message: {e['message']}\nJSON:") + tok.encode_text(" ")
                with eng.open(e["id"], q) as s:
                    cands = None if a.no_copy_places else place_candidates(e["message"], e.get("history") or [])
                    obj, conf, _ = dec.decode(s.feed, s.prefill(), cands)
                f.write(json.dumps({"id": e["id"], "json": obj, "conf": safe_conf(conf)}, ensure_ascii=False) + "\n")
                f.flush()
            else:
                recs = "\n".join(render_record(r) for r in e["records"] if "draft" not in str(r.get("status", "")))
                q = prefix + tok.encode_text(f"Records:\n{recs}\nQuestion: {e['question']}\nAnswer:")
                with eng.open(e["id"], q) as s:
                    lg = s.prefill()
                    out, lp = [], 0.0
                    for _ in range(a.max_new):
                        lg = lg.float()
                        lg[banned.to(lg.device)] = float("-inf")
                        t = int(lg.argmax())
                        if t in nl:
                            break
                        lp += float(torch.log_softmax(lg, -1)[t])
                        out.append(t)
                        lg = s.feed([t])
                raw = tok.decode(out).strip()
                ans = raw if a.no_verifier else enforce(raw, e["records"])[0]
                conf = float(torch.tensor(lp / max(1, len(out))).exp())
                f.write(json.dumps({"id": e["id"], "answer": ans, "raw": raw, "conf": conf}, ensure_ascii=False) + "\n")
                f.flush()
    eng.shutdown()
    print(f"[baseline] wrote {a.out}")


if __name__ == "__main__":
    main()
