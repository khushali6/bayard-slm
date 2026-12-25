"""Demo: damage one ROM block by hand, then show the engine catches it and recomputes.

    python scripts/corrupt_block.py --rom runs/load/ours/rom            # flips one byte in a random block
(or all in one: python -m slm.engine.crashtest ... --corrupt-one)
Then restart a load test / chat that uses that block: the engine logs
"block <chat>/<n> rejected (checksum mismatch) -> recompute" and the answer is unchanged.
"""
import argparse
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--rom", required=True)
ap.add_argument("--file", default=None)
ap.add_argument("--seed", type=int, default=None)
a = ap.parse_args()
files = sorted(Path(a.rom).rglob("*.kv"))
f = Path(a.file) if a.file else random.Random(a.seed).choice(files)
data = bytearray(f.read_bytes())
pos = len(data) - 100  # inside the tensor payload
data[pos] ^= 0xFF
f.write_bytes(bytes(data))
print(f"flipped byte {pos} of {f} ({len(data)} bytes)")
