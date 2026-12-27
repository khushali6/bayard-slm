"""python -m slm run --input hidden.jsonl --out preds.jsonl

Runs fully offline with our own engine. Every Job A line gets valid JSON
(grammar-constrained); every Job B answer passes the record check (or is "unsure").
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

from ..chat import system_ids
from ..engine.engine import Engine, EngineConfig
from ..io import load_calibration, load_model, pick_device
from ..tok.tokenizer import Tok
from .decode import EMPTY_JSON, Answerer
from .verifier import UNSURE

DEFAULT_MODEL_DIR = os.environ.get("SLM_MODEL_DIR", "artifacts/final")


def build(model_dir: str, device: str = "auto", rom_dir: str | None = None, fast_blocks: int | None = None,
          ram_blocks: int = 8192, keep_cache: bool = False):
    dev, dtype = pick_device(device)
    if fast_blocks is None:  # one example at a time: a few chats' worth of blocks is enough (2048 tokens = 128)
        fast_blocks = 4096 if str(dev).startswith("cuda") else 512
    model = load_model(model_dir, dev, dtype)
    tok = Tok(Path(model_dir) / "tokenizer.json")
    tmp = rom_dir or tempfile.mkdtemp(prefix="slm_rom_")
    cfg = EngineConfig(fast_blocks=fast_blocks, ram_blocks=ram_blocks, rom_blocks=1 << 20, rom_dir=tmp, device=dev,
                       dtype={"torch.float32": "float32", "torch.float16": "float16", "torch.bfloat16": "bfloat16"}[str(dtype)],
                       keep_cache=keep_cache)
    eng = Engine(model, cfg, system_ids(tok))
    return eng, tok, Answerer(eng, tok, load_calibration(model_dir)), tmp


def parse_line(line: str) -> dict:
    """One input line -> dict. A broken line never stops the run: its id and job are recovered if possible,
    and it still gets a valid, honest prediction (empty JSON or "unsure")."""
    try:
        ex = json.loads(line)
        if isinstance(ex, dict):
            return ex
    except ValueError:
        pass
    print(f"[run] unreadable input line, answering it safely: {line[:80]!r}", file=sys.stderr)
    out: dict = {"_broken": True}
    for key in ("id", "job"):
        m = re.search(rf'"{key}"\s*:\s*"([^"]*)"', line)
        if m:
            out[key] = m.group(1)
    return out


def job_of(ex: dict) -> str:
    """'A' or 'B'; an unknown or missing job is inferred from the fields present."""
    job = ex.get("job")
    if job in ("A", "B"):
        return job
    return "B" if ("records" in ex or "question" in ex) else "A"


def predict_line(ans: Answerer, ex: dict, with_debug: bool = False) -> dict:
    eid = ex.get("id")
    job = job_of(ex)
    try:
        if ex.get("_broken"):
            raise ValueError("unreadable input line")
        if job == "A":
            obj, conf = ans.job_a(f"run-{eid}", ex.get("history") or [], ex.get("message", ""))
            out = {"id": eid, "json": obj}
        else:
            answer, conf, raw = ans.job_b(f"run-{eid}", ex.get("question", ""), ex.get("records") or [])
            out = {"id": eid, "answer": answer}
            if with_debug:
                out["raw"] = raw
        if with_debug:
            out["conf"] = conf
    except Exception as e:  # never lose a line: fall back to a valid, honest output
        print(f"[run] {eid}: {type(e).__name__}: {e}", file=sys.stderr)
        out = {"id": eid, "json": dict(EMPTY_JSON)} if job == "A" else {"id": eid, "answer": UNSURE}
        if with_debug:
            out["conf"] = 0.0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m slm run")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--debug", action="store_true", help="also write confidences and raw Job B text")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="keep the lines already in --out and add the missing ones")
    a = ap.parse_args(argv)
    eng, tok, ans, tmp = build(a.model_dir, a.device)
    t0 = time.time()
    n = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    done: set = set()
    if a.resume and Path(a.out).exists():
        with open(a.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    break  # a half-written last line (killed mid-write): rewritten below
        good = [ln for ln in open(a.out, encoding="utf-8") if ln.endswith("\n")]
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(ln for ln in good if json.loads(ln).get("id") in done)
    with open(a.input, encoding="utf-8") as fin, open(a.out, "a" if a.resume else "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            ex = parse_line(line)
            if ex.get("id") is not None and ex.get("id") in done:
                continue
            fout.write(json.dumps(predict_line(ans, ex, a.debug), ensure_ascii=False) + "\n")
            fout.flush()  # every line is on disk at once: a killed run resumes with --resume
            n += 1
            if n % 50 == 0:
                print(f"[run] {n} lines, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
            if a.limit and n >= a.limit:
                break
    eng.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[run] wrote {n} predictions to {a.out} in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
