"""Part 5 step 4: kill -9 the engine halfway through the load test, restart it, compare answers.

    python -m slm.engine.crashtest --model-dir artifacts/final --out runs/crash
    python -m slm.engine.crashtest --random tiny --tokenizer artifacts/tokenizer.json --out runs/crash   # CPU

1. reference: the full load test without a crash (setup "ours")
2. the same load test in a child process; when half of the messages are done: SIGKILL (kill -9)
3. restart with --resume: the engine re-indexes ROM, quiet chats load their cache back from ROM
4. every reply (before and after the crash) is compared token by token with the reference
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def count_lines(p: Path) -> int:
    try:
        with open(p, "rb") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/crash")
    ap.add_argument("--kill-at", type=float, default=0.5)
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--reference", default=None, help="dir of an existing clean 'ours' load test run")
    ap.add_argument("--corrupt-one", action="store_true",
                    help="after the kill, flip one byte in one ROM block (of the chat with the most blocks): "
                         "the restarted engine must reject it by checksum and recompute it")
    a, rest = ap.parse_known_args(argv)
    out = Path(a.out)
    base = [sys.executable, "-m", "slm", "loadtest", "--setup", "ours"] + rest
    ref = Path(a.reference) if a.reference else out / "reference"
    if not (a.skip_reference and (ref / "results.jsonl").exists()):
        print("== 1. reference run (no crash)", flush=True)
        subprocess.run(base + ["--out", str(ref)], check=True)
    ref_rows = {r["i"]: r for r in map(json.loads, open(ref / "results.jsonl"))}
    total = len(ref_rows)
    crash = out / "crashed"
    print(f"== 2. same load test; kill -9 after {int(a.kill_at * total)} of {total} messages", flush=True)
    p = subprocess.Popen(base + ["--out", str(crash)])
    while p.poll() is None and count_lines(crash / "results.jsonl") < int(a.kill_at * total):
        time.sleep(0.05)
    n_before = count_lines(crash / "results.jsonl")
    if hasattr(signal, "SIGKILL"):
        os.kill(p.pid, signal.SIGKILL)  # kill -9: no cleanup, no flush, no atexit
    else:
        p.kill()  # Windows: TerminateProcess, the same hard kill
    p.wait()
    print(f"== KILLED ({'SIGKILL' if hasattr(signal, 'SIGKILL') else 'TerminateProcess'}, pid {p.pid}) with {n_before} messages done; ROM files on disk: "
          f"{sum(1 for _ in (crash / 'rom' / 'blocks').rglob('*.kv'))}", flush=True)
    damaged = None
    if a.corrupt_one:
        later = {r["chat"] for i, r in ref_rows.items() if i >= n_before}  # chats that will speak again
        by_chat: dict = {}
        for f in sorted((crash / "rom" / "blocks").rglob("*.kv")):
            if f.parent.name in later:
                by_chat.setdefault(f.parent.name, []).append(f)
        if by_chat:
            f = max(by_chat.values(), key=len)[0]  # a full block of the longest such chat: it must be read back
            data = bytearray(f.read_bytes())
            data[len(data) - 100] ^= 0xFF  # inside the tensor payload: the header is still valid
            f.write_bytes(bytes(data))
            damaged = str(f.relative_to(crash))
            print(f"== DAMAGED one ROM block by hand: flipped one byte of {damaged}", flush=True)
    print("== 3. restart with --resume", flush=True)
    subprocess.run(base + ["--out", str(crash), "--resume"], check=True)
    rows = {}
    for line in open(crash / "results.jsonl"):
        try:
            r = json.loads(line)
            rows[r["i"]] = r
        except json.JSONDecodeError:
            pass
    same = sum(1 for i, r in rows.items() if i in ref_rows and r["reply"] == ref_rows[i]["reply"])
    after = [i for i in rows if i >= n_before]
    same_after = sum(1 for i in after if rows[i]["reply"] == ref_rows[i]["reply"])
    tok_tot = sum(len(ref_rows[i]["reply"]) for i in rows)
    tok_diff = sum(sum(1 for x, y in zip(rows[i]["reply"], ref_rows[i]["reply"]) if x != y)
                   + abs(len(rows[i]["reply"]) - len(ref_rows[i]["reply"])) for i in rows)
    s = json.loads((crash / "summary_resume.json").read_text())
    res = {"messages": total, "done_before_kill": n_before, "done_after_restart": len(after),
           "identical_replies": same, "identical_after_restart": same_after,
           "token_mismatch_rate": tok_diff / max(1, tok_tot),
           "recovered_blocks_from_rom": s["events"].get("recovered_blocks"),
           "rom_to_fast_after_restart": s["moves"].get("rom->fast", 0),
           "recomputed_blocks_after_restart": s["moves"].get("recomputed", 0),
           "damaged_block": damaged,
           "rom_rejected_after_restart": {k: v for k, v in s["events"].items() if "rejected" in k}}
    (out / "crash_test.json").write_text(json.dumps(res, indent=1))
    print("== 4. result\n" + json.dumps(res, indent=1))
    print("PASS: all answers identical" if same == total and len(rows) == total else "DIFFERENCES FOUND (see above)")


if __name__ == "__main__":
    main()
