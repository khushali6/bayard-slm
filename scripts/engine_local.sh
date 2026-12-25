#!/usr/bin/env bash
# The `pipeline.sh engine` stage on a machine without a GPU (used for the reported engine results).
# Fast memory is then a capped pool in RAM, as the brief allows; the model runs in fp32, so "same answer with
# and without swapping" is checked exactly. Replies are MAX_NEW tokens long to keep the CPU run to hours.
#   M=artifacts/final T=data/jobs/test.jsonl OUT=/tmp/engine bash scripts/engine_local.sh
# Safe to run again: a setup whose summary.json exists is skipped.
set -euo pipefail
M=${M:?model dir}; T=${T:?test.jsonl}; OUT=${OUT:?scratch dir}; CH=${CHATS:-300}; MN=${MAX_NEW:-8}
mkdir -p docs/results "$OUT"
COMMON=(--model-dir "$M" --test "$T" --device cpu --chats "$CH" --max-new "$MN" --short-replies --crossover docs/results/crossover.json)
[ -f docs/results/crossover.json ] || python -m slm crossover --model-dir "$M" --device cpu --reps 3 --out docs/results/crossover.json
for S in ours A B; do
  if [ ! -f "$OUT/load/$S/summary.json" ]; then
    rm -rf "$OUT/load/$S"
    python -m slm loadtest "${COMMON[@]}" --setup $S --out "$OUT/load/$S" --print-every 100
  fi
  cp "$OUT/load/$S/summary.json" "docs/results/load_$S.json"
done
if [ ! -f "$OUT/crash/crash_test.json" ]; then
  rm -rf "$OUT/crash"
  python -m slm.engine.crashtest --out "$OUT/crash" --skip-reference --reference "$OUT/load/ours" --corrupt-one "${COMMON[@]}"
fi
cp "$OUT/crash/crash_test.json" docs/results/
echo "[engine_local] done"
