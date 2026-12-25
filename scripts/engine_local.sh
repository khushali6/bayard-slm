#!/usr/bin/env bash
# The `pipeline.sh engine` stage on a machine without a GPU (used for the reported engine results).
# Fast memory is then a capped pool in RAM, as the brief allows. Every reply is MAX_NEW greedy tokens
# (--short-replies, Job A included): the engine work per message is prefill + a few tokens, which keeps the
# CPU run to hours.
# * Load tests (ours / A / B, 300 chats): bf16 (DTYPE). In fp32 the 1B model (4.2 GB) plus fast + RAM pools
#   at 10% + 25% of need (1.44 MB blocks) do not fit in 16 GB of RAM; bf16 halves both and is fast on CPUs
#   with AMX.
#   On a CPU without bf16 hardware, DTYPE=float32 MAX_TOKENS=1024 (each chat capped at 1,024 tokens) fits too.
# * Crash test: fp32 (exact: "same answers after kill -9" is checked token by token), CRASH_CHATS chats.
#   M=artifacts/final T=data/jobs/test.jsonl OUT=/tmp/engine bash scripts/engine_local.sh
# Safe to run again: a setup whose summary.json exists is skipped.
set -euo pipefail
# glibc: give freed block copies (0.7-1.4 MB each, thousands per minute) back to the OS instead of keeping
# fragmented arenas, so the process size stays at model + capped pools
export MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2
M=${M:?model dir}; T=${T:?test.jsonl}; OUT=${OUT:?scratch dir}; CH=${CHATS:-300}; MN=${MAX_NEW:-8}
DTYPE=${DTYPE:-bfloat16}; CC=${CRASH_CHATS:-100}; MT=${MAX_TOKENS:-2048}
mkdir -p docs/results "$OUT"
COMMON=(--model-dir "$M" --test "$T" --device cpu --max-new "$MN" --short-replies --crossover docs/results/crossover.json)
[ -f docs/results/crossover.json ] || python -m slm crossover --model-dir "$M" --device cpu --reps 3 --out docs/results/crossover.json
for S in ours A B; do
  if [ ! -f "$OUT/load/$S/summary.json" ]; then
    rm -rf "$OUT/load/$S"
    python -m slm loadtest "${COMMON[@]}" --chats "$CH" --dtype "$DTYPE" --max-tokens "$MT" --setup $S --out "$OUT/load/$S" --print-every 100
  fi
  cp "$OUT/load/$S/summary.json" "docs/results/load_$S.json"
done
if [ ! -f "$OUT/crash/crash_test.json" ]; then
  rm -rf "$OUT/crash"
  python -m slm.engine.crashtest --out "$OUT/crash" --corrupt-one "${COMMON[@]}" --chats "$CC" --dtype float32 --print-every 100
fi
cp "$OUT/crash/crash_test.json" docs/results/
echo "[engine_local] done"
