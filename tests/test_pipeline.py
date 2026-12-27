"""Data cleaning, leak check, training resume and the official run command (tiny, CPU, offline)."""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from slm.config import get_config
from slm.data.clean import junk_reason, minhash, scrub_pii
from slm.io import save_model
from slm.model import SLM

ROOT = Path(__file__).resolve().parents[1]


def test_pii_is_scrubbed_but_prices_survive():
    c = Counter()
    t = ("Call +91 98450 12345 or 9845012345, mail a.b@example.co.in, US (415) 555-0100, "
         "aadhaar 2345 6789 0123, office 080-12345678. The trip costs ₹38,500 and ₹1,20,000 in 2024; "
         "open p_0235 200000 wala.")
    out = scrub_pii(t, c)
    assert "98450" not in out and "example.co.in" not in out and "555-0100" not in out and "6789" not in out
    assert "₹38,500" in out and "₹1,20,000" in out and "2024" in out
    assert "12345678" not in out
    assert "p_0235 200000" in out  # a package id followed by a budget is not a landline number
    c2 = Counter()
    years = scrub_pii("Seasons 1990 1991 1992 and 2004 2005 2006 were dry.", c2)
    assert "1990 1991 1992" in years and "2004 2005 2006" in years and c2["pii_id_number"] == 0
    assert c["pii_email"] == 1 and c["pii_phone"] >= 4


def test_junk_filter_and_near_duplicates():
    assert junk_reason("too short", "fineweb-edu") == "too_short"
    assert junk_reason("@@@ ### $$$ " * 50, "fineweb-edu") == "few_letters"
    doc = " ".join(f"word{i} is part of a long and normal english sentence number {i}." for i in range(80))
    near = doc.replace("sentence number 5.", "sentence number five.")
    other = " ".join(f"completely different text about mountains {i} and rivers." for i in range(80))
    s1, s2, s3 = minhash(doc), minhash(near), minhash(other)
    assert (s1 == s2).mean() > 0.8 and (s1 == s3).mean() < 0.2


def test_leakcheck_removes_test_duplicates_from_train(jobs, tmp_path):
    import shutil

    d = tmp_path / "jobs"
    shutil.copytree(jobs, d)
    test0 = json.loads(open(d / "test.jsonl", encoding="utf-8").readline())
    with open(d / "train.jsonl", "a", encoding="utf-8") as f:  # plant a leak
        f.write(json.dumps(dict(test0, id="leak1")) + "\n")
    (d / "dev.jsonl").write_text((d / "train.jsonl").read_text().split("\n", 1)[0] + "\n")
    from slm.data.catalog import build_catalog

    for split in ("train", "test"):
        (d / f"catalog_{split}.json").write_text(json.dumps(build_catalog(split)))
    from slm.data.leakcheck import main

    main(["--jobs", str(d), "--clean", str(tmp_path / "none"), "--out", str(tmp_path / "leak.md")])
    ids = {json.loads(line)["id"] for line in open(d / "train.jsonl", encoding="utf-8")}
    assert "leak1" not in ids
    assert "test package ids also in the training catalogue: 0" in (tmp_path / "leak.md").read_text()


def test_training_resumes_exactly(tmp_path):
    rng = np.random.default_rng(0)
    pat = rng.integers(0, 200, size=(20, 32))
    seq = np.concatenate([pat[i] for i in rng.integers(0, 20, size=400)]).astype(np.uint16)
    (tmp_path / "d").mkdir()
    seq.tofile(tmp_path / "d" / "train.bin")
    seq[:3000].tofile(tmp_path / "d" / "val.bin")
    args = ["--model", "tiny", "--vocab-size", "200", "--data", str(tmp_path / "d"), "--seq-len", "32",
            "--micro-batch", "4", "--grad-accum", "2", "--max-steps", "12", "--dtype", "fp32", "--log-every", "1",
            "--eval-every", "1000", "--warmup", "3", "--lr", "3e-3"]
    from slm.train.trainer import main

    main(args + ["--out", str(tmp_path / "a"), "--save-every-min", "100"])
    main(args + ["--out", str(tmp_path / "b"), "--stop-after-hours", "1e-9"])  # stops (and saves) after 1 step
    main(args + ["--out", str(tmp_path / "b"), "--save-every-min", "100"])  # resumes
    la = [json.loads(x) for x in open(tmp_path / "a" / "log.jsonl")]
    lb = [json.loads(x) for x in open(tmp_path / "b" / "log.jsonl")]
    fa = {r["step"]: r["loss"] for r in la if "loss" in r}
    fb = {r["step"]: r["loss"] for r in lb if "loss" in r}
    assert fa[12] == fb[12] and fa[5] == fb[5]


def test_run_command_end_to_end(tok, jobs, tmp_path):
    torch.manual_seed(0)
    m = SLM(get_config("tiny", vocab_size=tok.vocab_size))
    md = tmp_path / "model"
    save_model(m, md, dtype=torch.float32)
    import shutil

    shutil.copy(tok.path, md / "tokenizer.json")
    inp = tmp_path / "in.jsonl"
    rows = [json.loads(line) for line in open(jobs / "test.jsonl", encoding="utf-8")][:30]
    rows.append({"id": "b04", "job": "B", "question": "How much is the 4 star option?",
                 "records": [{"id": "p_0142", "title": "Goa Escape 5N 6D", "status": "published", "days": 6,
                              "tiers": {"3": 31000, "4": 38500, "5": None}}]})
    inp.write_text("\n".join(json.dumps({k: v for k, v in r.items() if k in ("id", "job", "history", "message",
                                                                            "question", "records")}) for r in rows))
    out = tmp_path / "preds.jsonl"
    subprocess.run([sys.executable, "-m", "slm", "run", "--input", str(inp), "--out", str(out),
                    "--model-dir", str(md), "--device", "cpu"], check=True, cwd=ROOT,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, timeout=240)
    preds = [json.loads(line) for line in open(out, encoding="utf-8")]
    assert len(preds) == len(rows)
    from slm.eval.evaluate import valid_json
    from slm.infer.verifier import audit

    by = {r["id"]: r for r in rows}
    for p in preds:
        if "json" in p:
            assert valid_json(p["json"])
        else:
            a = audit(p["answer"], by[p["id"]]["records"])
            assert not a["unsupported"] and not a["draft_shown"]


def test_fewshot_baseline_runs_and_resumes(tok, jobs, tmp_path):
    """The Part 3 baseline: valid JSON with places from the message; --resume adds only the missing lines."""
    torch.manual_seed(0)
    md = tmp_path / "base"
    save_model(SLM(get_config("tiny", vocab_size=tok.vocab_size)), md, dtype=torch.float32)
    import shutil

    shutil.copy(tok.path, md / "tokenizer.json")
    out = tmp_path / "base.jsonl"
    cmd = [sys.executable, "-m", "slm.eval.baseline", "--model-dir", str(md), "--train", str(jobs / "train.jsonl"),
           "--test", str(jobs / "test.jsonl"), "--out", str(out), "--device", "cpu", "--max-new", "8"]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run(cmd + ["--limit", "4"], check=True, cwd=ROOT, env=env, timeout=240)
    subprocess.run(cmd + ["--limit", "8", "--resume", "--only-job", "A"], check=True, cwd=ROOT, env=env, timeout=240)
    preds = [json.loads(line) for line in open(out, encoding="utf-8")]
    rows = {json.loads(line)["id"]: json.loads(line) for line in open(jobs / "test.jsonl", encoding="utf-8")}
    ids = [p["id"] for p in preds]
    assert len(ids) == len(set(ids))
    from slm.eval.evaluate import valid_json
    from slm.infer.places import candidates

    for p in preds:
        if "json" in p:
            assert valid_json(p["json"])
            ok = set(candidates(rows[p["id"]]["message"], rows[p["id"]].get("history") or []))
            assert set(p["json"]["places"]) <= ok and set(p["json"]["not_places"]) <= ok


def test_run_never_loses_a_line(tmp_path):
    """Broken JSON, empty lines, unknown jobs and empty records still get a valid, honest prediction."""
    from slm.infer.run import job_of, parse_line
    from slm.infer.verifier import UNSURE, enforce

    assert parse_line('{"id": "x1", "job": "A", "message": "broken')["id"] == "x1"
    assert job_of(parse_line('{"id": "x1", "job": "A", "message": "broken')) == "A"
    assert job_of(parse_line('[1, 2]')) == "A" and parse_line("[1, 2]")["_broken"]
    assert job_of({"job": "C", "question": "?", "records": []}) == "B"
    recs = [{"id": "p_1", "title": "Goa Escape", "status": "published", "days": 3, "tiers": {"3": 100}}]
    assert enforce('{"deliver": ["list_trips"]}', recs)[0] == UNSURE  # stray JSON is never an answer
    assert enforce("Goa is lovely.", recs)[0] == UNSURE  # an uncited claim is not kept
    assert enforce("No package here fits within your budget.", recs)[0].startswith("No package")  # a refusal is
