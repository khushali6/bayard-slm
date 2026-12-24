# 1B throughput on Kaggle 2× T4 (FSDP2, fp16, sequence 2048)

`bash scripts/pipeline.sh throughput`, 2026-12-24. Model: 1b (1059.2M params), 131k tokens per step in this test.

| setting | result |
|---|---|
| activation checkpointing, micro-batch 2 | failed: `CheckpointError` (FSDP cast the RoPE tables in the forward only; fixed since, see REPORT item 13) |
| no checkpointing, micro-batch 1 | **2,630 tok/s** (steps 2–6: 2,627–2,635), fits in 15 GB |

Loss in the first 6 steps (warmup): 10.79 → 9.03, no skipped steps, loss scale 32768.

Main run: no checkpointing, micro-batch 1, gradient accumulation 16 (65k tokens per step),
`PRETRAIN_TOKENS = 8e7` ≈ 8.5 h at 2,630 tok/s.
