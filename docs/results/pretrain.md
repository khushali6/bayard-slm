# 1B pre-training on Kaggle 2× T4 (one session)

`bash scripts/pipeline.sh pretrain`, started 2026-12-24 03:22 UTC; stage finished OK in 435 min.

| | value |
|---|---|
| model | 1b, 1059.2M params (d2048, 22 layers, GQA 16/4) |
| tokens | 79.95M (1220 steps × 65,536) |
| speed | ~3,190 tok/s (FSDP2, fp16, no activation checkpointing, micro-batch 1, seq 2048) |
| training time | 7.14 h (+ checkpoints, HF pushes, export) |
| LR | 5.6e-4 peak (sweep), 200 warmup steps, cosine to 10% |
| skipped steps | 0; loss scale grew 32k → 131k |
| val loss | 5.689 (step 200) → 4.992 (400) → 4.451 (600) → 4.150 (800) → 3.878 (1200) → **3.873** (1220), ppl 48.1 |
| sweep fit prediction at 5.2e17 FLOPs | 3.74 (fit `L = 10.21·C^-0.0246` from three small models at 1024 context) |

The real loss (3.87) is close to the prediction (3.74), 3.5% above it: a rough fit over less than one decade
of compute, extrapolated 17×, and the 1B run is far from compute-optimal (that would be ~20 tokens per parameter; this run used 0.075).

Outputs: `hf://khushali678/bayard-slm-work/runs/pretrain_1b` (checkpoint), `artifacts/base` (exported model).

Checked after the session (2026-12-24): the HF repo holds `runs/pretrain_1b/ckpt_0001220` (13.0 GB) and
`artifacts/base` (model.pt 2.12 GB). The exported model loads on CPU (1059.2M params). Greedy continuations are
English but repetitive, as expected after 80M tokens: "Kerala is a state in southern India. Tourists visit its
backwaters and" → " rivers. References External links Kerala …". Loss on an unseen Wikipedia-style sentence: 3.97.
Training log: `docs/results/pretrain/log.jsonl`; curve: `docs/figures/pretrain_loss.png`.
