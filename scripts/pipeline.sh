#!/usr/bin/env bash
# The whole flow, stage by stage. Every stage can be re-run; training stages resume.
#
#   bash scripts/pipeline.sh data        # CPU (Kaggle CPU notebook, ~2-3 h, no GPU quota used)
#   bash scripts/pipeline.sh sweep       # GPU, ~1.5 h on 2x T4
#   bash scripts/pipeline.sh throughput  # GPU, 10 min: measures 1B tokens/s to size the main run
#   bash scripts/pipeline.sh pretrain    # GPU, run again in each new session until it finishes
#   bash scripts/pipeline.sh sft         # GPU, ~2 h
#   bash scripts/pipeline.sh eval        # GPU, ~1.5 h (dev calibration, test, baseline)
#   bash scripts/pipeline.sh engine      # GPU, crossover + load tests A/B/ours + crash test
#   bash scripts/pipeline.sh report      # CPU, plots + tables into docs/
#
# Paths can be overridden with environment variables (defaults suit Kaggle).
set -euo pipefail
STAGE=${1:?stage}
WORK=${WORK:-/kaggle/working}            # persisted between Kaggle sessions (20 GB)
SCRATCH=${SCRATCH:-/tmp/slm}             # big, not persisted
DATA_IN=${DATA_IN:-$WORK}                # where tokens/ and artifacts/ live (a Kaggle dataset input in GPU sessions)
GPUS=${GPUS:-$(python -c "import torch;print(max(1,torch.cuda.device_count()))")}
TOKENS_TOTAL=${TOKENS_TOTAL:-8e8}        # tokens to download/pack (more than we train on)
PRETRAIN_TOKENS=${PRETRAIN_TOKENS:-4e8}  # set from the throughput stage: tok/s * hours * 3600
HF_REPO=${HF_REPO:-}                     # optional private HF repo for checkpoints, e.g. you/bayard-slm-ckpt
# runs (checkpoints: ~13 GB for the 1B model with Adam state) go to the big non-persisted disk when they are
# carried between sessions by HF_REPO; Kaggle's /kaggle/working (20 GB) cannot hold two of them.
if [ -n "$HF_REPO" ]; then RUNS=${RUNS:-$SCRATCH/runs}; else RUNS=${RUNS:-$WORK/runs}; fi
mkdir -p "$SCRATCH" "$RUNS" docs/figures docs/results preds artifacts
HF_ARG=()
[ -n "$HF_REPO" ] && HF_ARG=(--hf-repo "$HF_REPO")
pull() {  # restore a run dir / model dir saved by an earlier Kaggle session
  [ -n "$HF_REPO" ] && python -m slm.train.hf_sync pull --repo "$HF_REPO" --remote "$1" --local "$2" || true
}
push() {
  [ -n "$HF_REPO" ] && python -m slm.train.hf_sync push --repo "$HF_REPO" --local "$1" --remote "$2" || true
}
need_data() {  # GPU sessions: use the Kaggle input if attached, else pull what the data stage pushed to HF
  if [ ! -f "$DATA_IN/tokens/pack_stats.json" ]; then
    DATA_IN=$WORK
    [ -f "$WORK/tokens/pack_stats.json" ] || pull prep/tokens "$WORK/tokens"
    [ -f "$WORK/artifacts/tokenizer.json" ] || pull prep/artifacts "$WORK/artifacts"
    [ -f "$WORK/data/jobs/test.jsonl" ] || pull prep/jobs "$WORK/data/jobs"
  fi
  [ -f "$DATA_IN/tokens/pack_stats.json" ] || { echo "no packed data: run the data stage (or attach its output)"; exit 1; }
  [ -d docs/results ] && [ -f "$DATA_IN/docs/leak_check.md" ] && cp -rn "$DATA_IN/docs/." docs/ || true
}

case $STAGE in
data)
  python -m slm.data.synth_jobs --out data/jobs --train-a "${N_A:-40000}" --train-b "${N_B:-26000}"
  python -m slm.data.download --out "$SCRATCH/raw" --total-tokens "$TOKENS_TOTAL"
  python -m slm.data.synth_text --out "$SCRATCH/raw/synthetic-travel.jsonl" --exclude data/jobs/test.jsonl
  python -m slm.data.clean --raw "$SCRATCH/raw" --out "$SCRATCH/clean" --workers "$(nproc)"
  python -m slm.data.leakcheck --jobs data/jobs --clean "$SCRATCH/clean" --out docs/leak_check.md
  python -m slm.tok.train --clean "$SCRATCH/clean" --jobs data/jobs/train.jsonl --out artifacts/tokenizer.json
  python -m slm.tok.compare --ours artifacts/tokenizer.json --jobs data/jobs/test.jsonl --clean "$SCRATCH/clean"
  python -m slm.data.pack --clean "$SCRATCH/clean" --tokenizer artifacts/tokenizer.json --out "$WORK/tokens" --total-tokens "$TOKENS_TOTAL"
  cp "$SCRATCH/clean/clean_stats.json" "$SCRATCH/raw/download_stats.json" docs/results/ || true
  cp "$WORK/tokens/pack_stats.json" docs/results/ || true
  mkdir -p "$WORK/artifacts" "$WORK/data" && cp -r artifacts/* "$WORK/artifacts/" && cp -r data/jobs "$WORK/data/" && cp -r docs "$WORK/"
  push "$WORK/tokens" prep/tokens
  push "$WORK/artifacts" prep/artifacts
  push "$WORK/data/jobs" prep/jobs
  push docs docs
  ;;
sweep)
  need_data
  pull runs/sweep "$RUNS/sweep"
  python -m slm.train.sweep --data "$DATA_IN/tokens" --out "$RUNS/sweep" --gpus "$GPUS" --seq-len 1024 --dtype fp16
  python -m slm.train.plots --sweep "$RUNS/sweep" --out docs/figures
  push "$RUNS/sweep" runs/sweep
  ;;
throughput)
  need_data
  torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --model 1b --fsdp --dtype fp16 --grad-ckpt \
    --data "$DATA_IN/tokens" --out "$SCRATCH/throughput" --seq-len 2048 --micro-batch "${MB:-2}" --grad-accum "${GA:-16}" \
    --max-steps 12 --log-every 1 --eval-every 100000 --save-every-min 100000
  echo "set PRETRAIN_TOKENS = (tok_s above) x (GPU hours you can spend) x 3600"
  ;;
pretrain)
  need_data
  pull runs/pretrain_1b "$RUNS/pretrain_1b"
  # lr from the sweep's choice, scaled to width (see REPORT.md); --stop-after-hours keeps us inside Kaggle's 12 h
  torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --model 1b --fsdp --dtype fp16 --grad-ckpt \
    --data "$DATA_IN/tokens" --out "$RUNS/pretrain_1b" --seq-len 2048 --micro-batch "${MB:-2}" --grad-accum "${GA:-16}" \
    --lr "${LR:-3e-4}" --warmup 300 --tokens "$PRETRAIN_TOKENS" --eval-every 200 --eval-windows 128 \
    --save-every-min 40 --stop-after-hours "${HOURS:-11.2}" "${HF_ARG[@]}"
  if python -m slm.train.export --run "$RUNS/pretrain_1b" --tokenizer "$DATA_IN/artifacts/tokenizer.json" --out "$WORK/artifacts/base"; then
    push "$WORK/artifacts/base" artifacts/base
  fi
  ;;
sft)
  need_data
  [ -f "$WORK/artifacts/base/model.pt" ] || pull artifacts/base "$WORK/artifacts/base"
  pull runs/sft_1b "$RUNS/sft_1b"
  torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --task sft --init "$WORK/artifacts/base" --fsdp --dtype fp16 \
    --grad-ckpt --tokenizer "$DATA_IN/artifacts/tokenizer.json" --sft-train "$DATA_IN/data/jobs/train.jsonl" \
    --sft-val "$DATA_IN/data/jobs/dev.jsonl" --out "$RUNS/sft_1b" --seq-len 2048 --micro-batch "${MB:-2}" --grad-accum 8 \
    --lr 5e-5 --min-lr-frac 0.1 --warmup 100 --epochs 1 --eval-every 200 --save-every-min 40 \
    --stop-after-hours "${HOURS:-11.2}" "${HF_ARG[@]}"
  python -m slm.train.export --run "$RUNS/sft_1b" --tokenizer "$DATA_IN/artifacts/tokenizer.json" --out "$WORK/artifacts/final"
  push "$WORK/artifacts/final" artifacts/final
  ;;
eval)
  need_data
  [ -f "$WORK/artifacts/final/model.pt" ] || pull artifacts/final "$WORK/artifacts/final"
  [ -f "$WORK/artifacts/base/model.pt" ] || pull artifacts/base "$WORK/artifacts/base"
  J=$DATA_IN/data/jobs
  python -m slm run --model-dir "$WORK/artifacts/final" --input "$J/dev.jsonl" --out preds/dev.jsonl --debug
  python -m slm eval --preds preds/dev.jsonl --gold "$J/dev.jsonl" --calibrate "$WORK/artifacts/final"
  python -m slm run --model-dir "$WORK/artifacts/final" --input "$J/test.jsonl" --out preds/test_debug.jsonl --debug
  python - <<'EOF'
import json
with open("preds/test.jsonl", "w") as f:  # the official file: only id + json/answer
    for line in open("preds/test_debug.jsonl"):
        p = json.loads(line)
        f.write(json.dumps({k: v for k, v in p.items() if k in ("id", "json", "answer")}, ensure_ascii=False) + "\n")
EOF
  python -m slm eval --preds preds/test_debug.jsonl --gold "$J/test.jsonl" --name finetuned
  python -m slm.eval.baseline --model-dir "$WORK/artifacts/base" --train "$J/train.jsonl" --test "$J/test.jsonl" --out preds/baseline_test.jsonl
  python -m slm eval --preds preds/baseline_test.jsonl --gold "$J/test.jsonl" --name baseline_fewshot
  push "$WORK/artifacts/final" artifacts/final   # now with calibration.json
  push docs docs
  push preds preds
  ;;
engine)
  need_data
  [ -f "$WORK/artifacts/final/model.pt" ] || pull artifacts/final "$WORK/artifacts/final"
  M=$WORK/artifacts/final
  T=$DATA_IN/data/jobs/test.jsonl
  python -m slm crossover --model-dir "$M" --out docs/results/crossover.json
  for S in ours A B; do
    python -m slm loadtest --model-dir "$M" --test "$T" --setup $S --out "$SCRATCH/load/$S" --crossover docs/results/crossover.json
    cp "$SCRATCH/load/$S/summary.json" "docs/results/load_$S.json"
  done
  python -m slm.engine.crashtest --out "$SCRATCH/crash" --skip-reference --reference "$SCRATCH/load/ours" --model-dir "$M" --test "$T" --crossover docs/results/crossover.json
  cp "$SCRATCH/crash/crash_test.json" docs/results/
  push docs docs
  ;;
report)
  for r in sweep pretrain_1b sft_1b; do [ -d "$RUNS/$r" ] || pull "runs/$r" "$RUNS/$r"; done
  python -m slm.train.plots --sweep "$RUNS/sweep" --main "$RUNS/pretrain_1b" --sft "$RUNS/sft_1b" --out docs/figures
  python scripts/make_tables.py
  ;;
*) echo "unknown stage $STAGE"; exit 1 ;;
esac
