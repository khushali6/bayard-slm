#!/usr/bin/env bash
# The whole flow, stage by stage. Every stage can be re-run; training stages resume.
#
#   bash scripts/pipeline.sh data        # CPU (Kaggle CPU notebook, ~2-3 h, no GPU quota used)
#   bash scripts/pipeline.sh sweep       # GPU, ~1.5 h on 2x T4
#   bash scripts/pipeline.sh throughput  # GPU, ~30 min: 1B tokens/s in 3 settings, to size the main run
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
  # 8 steps of the real 1B run in three memory/speed settings; the fastest that fits sizes the main run.
  need_data
  mkdir -p "$WORK/throughput"
  for spec in "ckpt_mb2:2:16:--grad-ckpt" "nockpt_mb1:1:32:" "ckpt_mb2_compile:2:16:--grad-ckpt --compile"; do
    IFS=: read -r name mb ga extra <<< "$spec"
    echo "[throughput] $name: micro-batch $mb, grad-accum $ga ${extra:-}"
    rm -rf "$SCRATCH/throughput_$name"
    # shellcheck disable=SC2086
    if timeout 25m torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --model 1b --fsdp --dtype fp16 $extra \
        --data "$DATA_IN/tokens" --out "$SCRATCH/throughput_$name" --seq-len 2048 --micro-batch "$mb" --grad-accum "$ga" \
        --max-steps 8 --log-every 1 --eval-every 100000 --no-save; then
      cp "$SCRATCH/throughput_$name/log.jsonl" "$WORK/throughput/$name.jsonl"
    else
      echo "[throughput] $name failed (out of memory or too slow); skipped"
    fi
  done
  python - "$WORK/throughput" <<'PY'
import json, statistics, sys
from pathlib import Path
d = Path(sys.argv[1]); res = {}
for f in sorted(d.glob("*.jsonl")):
    rows = [json.loads(l) for l in open(f) if '"tok_s"' in l]
    later = [r["tok_s"] for r in rows if r["step"] >= 3] or [r["tok_s"] for r in rows]
    res[f.stem] = {"tok_s": statistics.median(later), "skipped_steps": sum(r["skipped"] for r in rows)}
best = max(res, key=lambda k: res[k]["tok_s"]) if res else None
out = {"configs": res, "best": best}
if best:
    t = res[best]["tok_s"]
    out["tokens_per_hour"] = t * 3600
    for h in (9, 10, 18, 20):
        out[f"tokens_in_{h}h"] = t * 3600 * h
(d / "summary.json").write_text(json.dumps(out, indent=1))
print("[throughput] RESULT " + json.dumps(out))
PY
  push "$WORK/throughput" results/throughput
  ;;
pretrain)
  need_data
  pull runs/pretrain_1b "$RUNS/pretrain_1b"
  # lr: the sweep's best 3e-3 at width 384, scaled to width 2048 (x384/2048 = 5.6e-4; see REPORT.md)
  # the fastest throughput setting: MB / GA / EXTRA (e.g. EXTRA=--compile, or no --grad-ckpt) from the throughput stage
  PRE_FLAGS=${PRE_FLAGS-}  # throughput on 2x T4: no checkpointing, micro-batch 1 = 2.6k tok/s (fits in 15 GB)
  # --stop-after-hours keeps us inside Kaggle's 12 h
  # shellcheck disable=SC2086
  torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --model 1b --fsdp --dtype fp16 $PRE_FLAGS \
    --data "$DATA_IN/tokens" --out "$RUNS/pretrain_1b" --seq-len 2048 --micro-batch "${MB:-1}" --grad-accum "${GA:-16}" \
    --lr "${LR:-5.6e-4}" --warmup 200 --tokens "$PRETRAIN_TOKENS" --eval-every 200 --eval-windows 128 \
    --save-every-min 60 --hf-every-min 180 --stop-after-hours "${HOURS:-11.2}" "${HF_ARG[@]}"
  if python -m slm.train.export --run "$RUNS/pretrain_1b" --tokenizer "$DATA_IN/artifacts/tokenizer.json" --out "$WORK/artifacts/base"; then
    push "$WORK/artifacts/base" artifacts/base
  fi
  ;;
sft)
  need_data
  [ -f "$WORK/artifacts/base/model.pt" ] || pull artifacts/base "$WORK/artifacts/base"
  pull runs/sft_1b "$RUNS/sft_1b"
  # shellcheck disable=SC2086
  torchrun --nproc_per_node "$GPUS" -m slm.train.trainer --task sft --init "$WORK/artifacts/base" --fsdp --dtype fp16 \
    ${SFT_FLAGS-} --tokenizer "$DATA_IN/artifacts/tokenizer.json" --sft-train "$DATA_IN/data/jobs/train.jsonl" \
    --sft-val "$DATA_IN/data/jobs/dev.jsonl" --out "$RUNS/sft_1b" --seq-len 2048 --micro-batch "${MB:-1}" --grad-accum "${GA:-16}" \
    --lr 5e-5 --min-lr-frac 0.1 --warmup 50 --epochs "${EPOCHS:-1}" --eval-every 200 --save-every-min 40 \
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
  # GPU: crossover, load tests (ours / A: everything in fast memory / B: no cache), kill -9 crash test,
  # and the run command's speed on one GPU (for the "< 60 min" check). CHATS=300 is the full test; fewer saves quota.
  need_data
  [ -f "$WORK/artifacts/final/model.pt" ] || pull artifacts/final "$WORK/artifacts/final"
  M=$WORK/artifacts/final
  T=$DATA_IN/data/jobs/test.jsonl
  CH=${CHATS:-300}
  head -n "${TIME_LINES:-200}" "$T" > "$SCRATCH/time_input.jsonl"
  python - "$M" "$SCRATCH/time_input.jsonl" <<'PY'
import json, subprocess, sys, time
t = time.time()
subprocess.run([sys.executable, "-m", "slm", "run", "--model-dir", sys.argv[1], "--input", sys.argv[2],
                "--out", "/tmp/time_preds.jsonl"], check=True, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": "0"})
s = time.time() - t
n = sum(1 for _ in open(sys.argv[2]))
import torch
r = {"lines": n, "seconds": round(s, 1), "seconds_per_line": round(s / n, 3), "gpu": torch.cuda.get_device_name(0),
     "projected_minutes_for_1000_lines": round(s / n * 1000 / 60, 1)}
open("docs/results/run_timing.json", "w").write(json.dumps(r, indent=1))
print("[engine] run timing", r, flush=True)
PY
  python -m slm crossover --model-dir "$M" --out docs/results/crossover.json
  for S in ours A B; do
    python -m slm loadtest --model-dir "$M" --test "$T" --setup $S --chats "$CH" --out "$SCRATCH/load/$S" --crossover docs/results/crossover.json
    cp "$SCRATCH/load/$S/summary.json" "docs/results/load_$S.json"
    push docs docs
  done
  python -m slm.engine.crashtest --out "$SCRATCH/crash" --skip-reference --reference "$SCRATCH/load/ours" --corrupt-one --model-dir "$M" --test "$T" \
    --chats "$CH" --crossover docs/results/crossover.json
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
