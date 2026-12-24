#!/usr/bin/env bash
# The `pipeline.sh eval` stage without a GPU (used for the reported results: 4 CPU cores, ~7 h).
#   M=artifacts/final B=artifacts/base J=data/jobs bash scripts/eval_local.sh
# The baseline (few-shot, base model) runs on the first BASE_LIMIT test lines only: it is slow on CPU.
set -euo pipefail
M=${M:?final model dir}; B=${B:?base model dir}; J=${J:?jobs dir}; BASE_LIMIT=${BASE_LIMIT:-300}
mkdir -p preds docs/results
t0=$(date +%s)
python -m slm run --model-dir "$M" --input "$J/dev.jsonl" --out preds/dev.jsonl --debug --device cpu
python -m slm eval --preds preds/dev.jsonl --gold "$J/dev.jsonl" --calibrate "$M" --name dev
t1=$(date +%s)
python -m slm run --model-dir "$M" --input "$J/test.jsonl" --out preds/test_debug.jsonl --debug --device cpu
t2=$(date +%s)
python - <<'PY'
import json
with open("preds/test.jsonl", "w") as f:  # the official file: only id + json/answer
    for line in open("preds/test_debug.jsonl"):
        p = json.loads(line)
        f.write(json.dumps({k: v for k, v in p.items() if k in ("id", "json", "answer")}, ensure_ascii=False) + "\n")
PY
python -m slm eval --preds preds/test_debug.jsonl --gold "$J/test.jsonl" --name finetuned
python -m slm.eval.baseline --model-dir "$B" --train "$J/train.jsonl" --test "$J/test.jsonl" --out preds/baseline_test.jsonl \
  --device cpu --limit "$BASE_LIMIT"
python -m slm eval --preds preds/baseline_test.jsonl --gold "$J/test.jsonl" --name baseline_fewshot
t3=$(date +%s)
echo "{\"dev_s\": $((t1-t0)), \"test_s\": $((t2-t1)), \"baseline_s\": $((t3-t2)), \"device\": \"cpu x$(nproc)\"}" > docs/results/eval_timing.json
echo "[eval_local] done"
