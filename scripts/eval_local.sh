#!/usr/bin/env bash
# The `pipeline.sh eval` stage without a GPU (used for the reported results: 4 CPU cores).
#   M=artifacts/final B=artifacts/base J=data/jobs bash scripts/eval_local.sh
# Safe to run again after a crash or restart: every prediction file is resumed, not restarted.
# Calibration needs only the dev Job B lines. The few-shot baseline (base model) runs on the first
# BASE_LIMIT test lines, and the fine-tuned model is also scored on those same lines for a fair comparison.
set -euo pipefail
M=${M:?final model dir}; B=${B:?base model dir}; J=${J:?jobs dir}; BASE_LIMIT=${BASE_LIMIT:-300}
mkdir -p preds docs/results
grep '"job": "B"' "$J/dev.jsonl" > preds/dev_B_input.jsonl
python -m slm run --model-dir "$M" --input preds/dev_B_input.jsonl --out preds/dev.jsonl --debug --device cpu --resume
python -m slm eval --preds preds/dev.jsonl --gold "$J/dev.jsonl" --calibrate "$M" --only-predicted
python -m slm run --model-dir "$M" --input "$J/test.jsonl" --out preds/test_debug.jsonl --debug --device cpu --resume
python - <<'PY'
import json
with open("preds/test.jsonl", "w") as f:  # the official file: only id + json/answer
    for line in open("preds/test_debug.jsonl"):
        p = json.loads(line)
        f.write(json.dumps({k: v for k, v in p.items() if k in ("id", "json", "answer")}, ensure_ascii=False) + "\n")
PY
python -m slm eval --preds preds/test_debug.jsonl --gold "$J/test.jsonl" --name finetuned
n=$(wc -l < preds/baseline_test.jsonl 2>/dev/null || echo 0)
if [ "$n" -lt "$BASE_LIMIT" ]; then
  python -m slm.eval.baseline --model-dir "$B" --train "$J/train.jsonl" --test "$J/test.jsonl" --out preds/baseline_test.jsonl \
    --device cpu --limit "$BASE_LIMIT"
fi
python -m slm eval --preds preds/baseline_test.jsonl --gold "$J/test.jsonl" --name baseline_fewshot --only-predicted
python - "$J/test.jsonl" "$BASE_LIMIT" <<'PY'   # the fine-tuned predictions for the baseline's lines (by id)
import json, sys
ids = [json.loads(l)["id"] for l in open(sys.argv[1])][: int(sys.argv[2])]
p = {json.loads(l)["id"]: l for l in open("preds/test_debug.jsonl")}
open(f"preds/test_debug_first{sys.argv[2]}.jsonl", "w").writelines(p[i] for i in ids if i in p)
PY
python -m slm eval --preds preds/test_debug_first$BASE_LIMIT.jsonl --gold "$J/test.jsonl" --name finetuned_first$BASE_LIMIT --only-predicted
echo "[eval_local] done"
