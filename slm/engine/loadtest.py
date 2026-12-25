"""Part 5: 300 chats at once, pauses from seconds to days, fast memory 10% and RAM 25% of need.

    python -m slm loadtest --model-dir artifacts/final --setup ours --out runs/load/ours
    python -m slm loadtest --model-dir artifacts/final --setup A    --out runs/load/A   # no cache between messages
    python -m slm loadtest --model-dir artifacts/final --setup B    --out runs/load/B   # cache dropped when memory full
    python -m slm loadtest ... --random tiny --tokenizer artifacts/tokenizer.json         # CPU, random weights

Each chat sends 3-6 messages (Job A messages and Job B questions+records from the test set),
separated by pauses drawn log-uniformly from 2 seconds to 3 days. Time is *virtual*: events
are replayed in time order, so "days" cost nothing; LRU order follows the virtual clock.
Every finished message is appended (fsync) to results.jsonl with its reply token ids, so a
run killed with ``kill -9`` can be restarted with --resume and compared with a clean run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path

import torch

from ..chat import job_a_prompt, job_b_prompt, system_ids
from ..config import get_config
from ..infer.grammar import segments_text
from ..infer.places import candidates as place_candidates
from ..io import load_model, pick_device
from ..model import SLM
from ..tok.tokenizer import Tok
from .engine import Engine, EngineConfig

B = 16
JOB_A_MAX_REPLY = 224  # longest JSON the Job A grammar can emit (4 deliver values, 2x4 places of 10 tokens, numbers)


def build_workload(test_path: str, tok: Tok, n_chats: int, seed: int, max_tokens: int, reply_budget: int,
                   short_replies: bool = False):
    rng = random.Random(seed)
    exs = [json.loads(line) for line in open(test_path, encoding="utf-8")]
    sys_ids = system_ids(tok)
    events, need_blocks = [], 0
    for c in range(n_chats):
        t = rng.uniform(0, 3600)
        n_turns = rng.randint(3, 6)
        worst = expected = len(sys_ids)
        for k in range(n_turns):
            ex = rng.choice(exs)
            if ex["job"] == "B":
                ex = dict(ex, records=ex["records"][:4])
                turn = job_b_prompt(tok, ex["question"], ex["records"])[len(sys_ids):]
                worst_reply = typical_reply = reply_budget
            elif short_replies:  # every reply is at most --max-new greedy tokens, Job A too
                turn = job_a_prompt(tok, [], ex["message"])[len(sys_ids):]
                worst_reply = typical_reply = reply_budget
            else:
                turn = job_a_prompt(tok, [], ex["message"])[len(sys_ids):]
                # A Job A reply is a whole JSON object, not capped by --max-new. Its worst case keeps every chat
                # inside the model's context whatever the model writes; its usual length (the gold JSON) sizes
                # "what all the chats need", so that the 10% / 25% memory caps really put pressure on the engine.
                worst_reply = max(reply_budget, JOB_A_MAX_REPLY)
                typical_reply = len(tok.encode_text(segments_text(ex["gold"]))) + 1 if "gold" in ex else reply_budget
            if worst + len(turn) + worst_reply > max_tokens:
                break
            events.append({"t": t, "chat": f"c{c:03d}", "turn": k, "job": ex["job"], "ids": turn,
                           "message": ex.get("message")})
            worst += len(turn) + worst_reply
            expected += len(turn) + typical_reply
            t += math.exp(rng.uniform(math.log(2), math.log(3 * 86400)))  # 2 s ... 3 days
        need_blocks += -(-expected // B)
    events.sort(key=lambda e: (e["t"], e["chat"]))
    for i, e in enumerate(events):
        e["i"] = i
    return events, need_blocks


def make_model(a):
    dev, dtype = pick_device(a.device, a.dtype)
    if a.model_dir:
        model = load_model(a.model_dir, dev, dtype)
        tok = Tok(Path(a.model_dir) / "tokenizer.json")
    else:
        tok = Tok(a.tokenizer)
        torch.manual_seed(0)
        model = SLM(get_config(a.random, vocab_size=tok.vocab_size)).to(dev, dtype).eval()
    return model, tok, dev, dtype


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def pct_ci(xs, q, iters: int = 1000, seed: int = 0):
    """95% bootstrap interval of a percentile (ms)."""
    if len(xs) < 2:
        return None
    import numpy as np

    x = np.asarray(xs) * 1000
    rng = np.random.default_rng(seed)
    v = np.quantile(x[rng.integers(0, len(x), (iters, len(x)))], q, axis=1)
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--random", default="tiny")
    ap.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    ap.add_argument("--test", default="data/eval/test.jsonl")
    ap.add_argument("--setup", choices=["ours", "A", "B"], default="ours")
    ap.add_argument("--chats", type=int, default=300)
    ap.add_argument("--fast-frac", type=float, default=0.10)
    ap.add_argument("--ram-frac", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--crossover", default=None, help="crossover.json from `python -m slm crossover`")
    ap.add_argument("--prefetch", action="store_true", help="optional extra: read ROM while the customer types")
    ap.add_argument("--short-replies", action="store_true",
                    help="every reply is --max-new greedy tokens, Job A included (no JSON grammar): the engine's "
                         "work per message is then prefill + a few tokens; used for the 300-chat runs on CPU")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                    help="auto: fp32 on CPU, bf16/fp16 on GPU. bf16 on CPU halves memory (used for the 300-chat run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/load/ours")
    ap.add_argument("--resume", action="store_true", help="continue after a crash (keeps ROM and results)")
    ap.add_argument("--print-every", type=int, default=25)
    a = ap.parse_args(argv)

    model, tok, dev, dtype = make_model(a)
    events, need = build_workload(a.test, tok, a.chats, a.seed, a.max_tokens, reply_budget=a.max_new + 2,
                                 short_replies=a.short_replies)
    sys_ids = system_ids(tok)
    n_shared = len(sys_ids) // B
    fast = max(int(a.fast_frac * need), n_shared + 2 * (a.max_tokens // B) + 2)
    ram = max(1, int(a.ram_frac * need))
    out = Path(a.out)
    rom_dir = out / "rom"
    if not a.resume:
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    cross = None
    if a.crossover and Path(a.crossover).exists():
        cross = json.loads(Path(a.crossover).read_text()).get("crossover_tokens_cold")
    cfg = EngineConfig(fast_blocks=fast, ram_blocks=ram, rom_blocks=(1 << 30) if a.setup == "ours" else 0,
                       rom_dir=str(rom_dir), device=dev, keep_cache=a.setup != "A", crossover_tokens=cross,
                       dtype={torch.float32: "float32", torch.float16: "float16", torch.bfloat16: "bfloat16"}[dtype])
    t_boot = time.perf_counter()
    eng = Engine(model, cfg, sys_ids, log=print)
    boot_s = time.perf_counter() - t_boot
    info = {"setup": a.setup, "chats": a.chats, "events": len(events), "need_blocks": need, "fast_blocks": fast,
            "ram_blocks": ram, "block_bytes": eng.block_bytes, "model": model.cfg.name, "device": str(dev),
            "dtype": str(dtype), "crossover_tokens": cross, "prefetch": a.prefetch, "max_new": a.max_new,
            "short_replies": a.short_replies}
    print(f"[load] {json.dumps(info)}", flush=True)

    # conversation state: rebuilt from results.jsonl on --resume
    done: dict[int, dict] = {}
    res_path = out / "results.jsonl"
    if a.resume and res_path.exists():
        for line in open(res_path, encoding="utf-8"):
            try:
                r = json.loads(line)
                done[r["i"]] = r
            except json.JSONDecodeError:
                pass  # a line cut by the kill
        print(f"[load] resuming: {len(done)} of {len(events)} messages already done; "
              f"engine recovered {eng.stats.events['recovered_blocks']} blocks from ROM", flush=True)
    conv: dict[str, list[int]] = {}
    from ..infer.decode import Answerer

    ans = Answerer(eng, tok, max_new_b=a.max_new)
    fres = open(res_path, "a", encoding="utf-8")
    ttfts, gen_tok, gen_time, t_wall0 = [], 0, 0.0, time.perf_counter()
    for e in events:
        c = e["chat"]
        if c not in conv:
            conv[c] = list(sys_ids)
        if e["i"] in done:
            conv[c] += e["ids"] + done[e["i"]]["reply"] + [tok.end]
            continue
        if a.prefetch:
            nxt = next((x for x in events[e["i"] + 1:e["i"] + 2]), None)
            if nxt is not None and nxt["chat"] in eng.chats:
                eng.prefetch(nxt["chat"])
        prompt = conv[c] + e["ids"]
        t0 = time.perf_counter()
        s = eng.open(c, prompt, prev_len=len(conv[c]))
        logits = s.prefill()
        s.mark_first_token()
        if e["job"] == "A" and not a.short_replies:
            _, _, reply = ans.dec.decode(s.feed, logits, place_candidates(e["message"], []))  # as `slm run` does
        else:
            reply, _ = ans.greedy(s, logits, a.max_new)
        s.close()
        dt = time.perf_counter() - t0
        conv[c] = prompt + reply + [tok.end]
        ttfts.append(s.ttft)
        gen_tok += len(reply)
        gen_time += dt
        rec = {"i": e["i"], "chat": c, "turn": e["turn"], "job": e["job"], "ttft": s.ttft, "seconds": dt,
               "prompt_tokens": len(prompt), "reply": reply,
               "reply_sha": hashlib.sha1(json.dumps(reply).encode()).hexdigest()[:12]}
        fres.write(json.dumps(rec) + "\n")
        fres.flush()
        os.fsync(fres.fileno())
        if len(ttfts) % a.print_every == 0:
            u = eng.usage()
            mv = eng.stats.moves
            print(f"[load] msg {e['i'] + 1}/{len(events)} t={e['t'] / 86400:5.2f}d | fast {u['fast_used']}/{u['fast_cap']}"
                  f" ram {u['ram_used']}/{u['ram_cap']} rom {u['rom_used']} | moves fast->ram {mv['fast->ram']}"
                  f" ram->rom {mv['ram->rom']} ram->fast {mv['ram->fast']} rom->fast {mv['rom->fast']}"
                  f" recomputed {mv['recomputed']} | ttft p50 {1000 * pct(ttfts, .5):.0f} ms", flush=True)
    eng.flush()
    wall = time.perf_counter() - t_wall0
    rep = eng.report()
    summary = info | {
        "messages_this_run": len(ttfts), "boot_seconds": boot_s, "wall_seconds": wall,
        "ttft_p50_ms": 1000 * pct(ttfts, .5), "ttft_p95_ms": 1000 * pct(ttfts, .95),
        "ttft_mean_ms": 1000 * statistics.mean(ttfts) if ttfts else None,
        "ttft_p50_ci95_ms": pct_ci(ttfts, .5), "ttft_p95_ci95_ms": pct_ci(ttfts, .95),
        "tokens_per_second": gen_tok / gen_time if gen_time else None, "generated_tokens": gen_tok,
        "rom_disk_bytes": eng.rom.disk_bytes() if eng.rom else 0,
    } | rep
    (out / ("summary_resume.json" if a.resume else "summary.json")).write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: summary[k] for k in ("ttft_p50_ms", "ttft_p95_ms", "tokens_per_second", "moves", "hit_rate",
                                              "rom_bytes_written", "rom_bytes_read")}, indent=1, default=str))
    eng.shutdown()


if __name__ == "__main__":
    main()
