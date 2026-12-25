# Bayard SLM: a 1B language model trained from scratch, served by our own engine

A 1.06B-parameter decoder-only model (0.99B without the tied embedding), trained from random weights on public data, then
fine-tuned for two jobs of a tour operator's chat:

* **Job A**: customer message (Hinglish, typos) → JSON, through a decoder that *cannot* emit invalid JSON;
* **Job B**: question + 3–8 package records → short answer where every fact cites its record, checked in code.

It runs on **our own inference engine**. Its KV cache lives in blocks of 16 tokens that move by
themselves between fast memory (GPU), RAM and ROM (SSD). ROM blocks are checksummed and stamped
with the model's id, and survive a `kill -9`.

Every number in REPORT.md is read from a file the code wrote: `docs/results/`, `docs/figures/`.

## Setup and run (5 commands)

```bash
git clone https://github.com/khushali6/bayard-slm && cd bayard-slm
pip install -r requirements.txt
python scripts/download_model.py                     # weights + tokenizer -> artifacts/final (needs internet once)
python -m slm run --input hidden.jsonl --out preds.jsonl   # offline from here on
pytest                                               # 29 tests, CPU, offline, about 1 min
```

* **Model weights and tokenizer:** https://huggingface.co/khushali678/bayard-slm-1b (public; `base/` holds the
  pre-trained model before fine-tuning). `scripts/download_model.py` fetches the fine-tuned one.
* **Demo video:** `<FILL: link>`
* `python -m slm run` uses a GPU if there is one (fp16/bf16), otherwise the CPU (fp32). The 1,000-line
  hidden set took **2.2 h on 4 CPU cores** (measured: 7,828 s for 867 lines, 9.0 s a line, fp32). On one T4 it
  should take roughly 20–30 min (estimate, not measured: the free GPU hours went to training). Prefill is
  well under 0.1 s on a GPU and each line generates about 40–80 tokens, so time is the per-token Python loop.

## Hardware and hours

| what | hardware | hours | source |
|---|---|---|---|
| data download, cleaning, tokenizer, packing | Kaggle CPU notebook (4 vCPU, 30 GB RAM) | 1.0 (760.8M tokens packed) | notebook log |
| 3 small models (sweep) | Kaggle 2× T4 16 GB | 1.5 | `docs/results/sweep/sweep_kaggle.log` |
| 1B pre-training | Kaggle 2× T4 16 GB, FSDP, fp16 | 7.1 (tokens: 79.95M) | `docs/figures/training_summary.json` |
| fine-tuning | Kaggle 2× T4 | 1.4 (0.4 epoch, 796 steps) | same |
| evaluation (dev calibration, 1,000 test lines, Job A re-run, few-shot baseline), crossover, load tests ours/A/B, crash test | 4-core cloud CPU, no GPU (fp32) | about 12: evaluation 6.3, engine 3.8, plus 2 lost to out-of-memory runs (REPORT item 17) | `docs/results/` |
| code, tests, small-model CPU experiments | 4-core cloud CPU, no GPU | — | — |

Only free compute was used: Kaggle gives 30 GPU hours a week on 2× T4. That budget is why the 1B
model sees a few hundred million tokens rather than the ~20 billion that would be compute-optimal.
REPORT.md (Part 2) explains the choice and what the sweep predicts from it.

## Assumptions (the brief allowed choosing and writing them down)

1. **Job A reads the current message.** `history` is context; fields mentioned only in history are not
   copied (one flag in `slm/data/synth_jobs.py` changes this).
2. `days` is the day count: "5n 6d" → 6, "5 nights" → 6, "a week" → 7. `tier` is the hotel star rating
   (3/4/5) as in the records' `tiers` keys. `budget_max` is the number the customer said, in INR
   ("1.5 lakh" → 150000, "10000 wala" → 10000). `party` defaults children to 0 when only a head-count is given.
3. `deliver` is compared as a set. We output it in the brief's order: list_trips, open_trip, compare,
   cheapest, price, book, question, complaint, smalltalk.
4. Place names are lowercase canonical names. Known misspellings are normalised ("mysor" → "mysore");
   unknown places are copied as written.
5. **Drafts:** any record whose `status` contains "draft" is removed *in code* before the model sees the
   records, and the answer checker also deletes any sentence naming a draft.
6. **Numbers in Job B:** a sentence is kept only if every number and every multi-word name in it appears in
   a record it cites. We avoid restating the customer's own numbers ("the days you asked for") so this
   strict rule never deletes a correct sentence. Whether a package is really the *cheapest* is not checked:
   a strict minimum-price check also flagged 8 dev and 27 test gold answers (which records and which star
   count as "cheapest" varies), so it would have deleted correct answers.
7. "unsure": Job B answers "I am unsure…" when the checker removes everything, or when the model's
   confidence is below a threshold chosen on the dev set (`calibration.json`).
8. The engine treats the client's transcript as the source of truth: each message sends the full
   conversation token ids, and the engine reuses the longest cached prefix (as chat backends do).
9. Load-test pauses run on a virtual clock (seconds to days), so the test takes under an hour, not days.
   Eviction order follows that clock.

## AI tools used

* **Parts 1–5:** an AI coding assistant (Claude Code) wrote most of the code, scripts, tests and documents
  under my direction, and ran the CPU experiments and evaluation in a cloud container. I ran every GPU stage on
  Kaggle myself, chose the compute plan, checked the results and decided what to keep or cut when the quota ran
  low. `<FILL: one or two sentences in your own words on what you decided or changed yourself>`
* **No AI anywhere in the system or its data:** no hosted model writes training data, judges outputs or runs
  at inference. All Job A/B data comes from the scripts in `slm/data/`.
* **Part 6 (`leetcode/`):** written by me with no AI tools.

## What is where

```
slm/model.py            the transformer (RMSNorm, RoPE, GQA, SwiGLU), training + cached inference paths
slm/tok/                our BPE tokenizer: training, GPT-2 comparison
slm/data/               download, cleaning (PII, junk, MinHash dedup), packing, Job A/B generator, leak check
slm/train/              training loop (FSDP2, fp16 loss scaling, exact resume), sweep, export, plots
slm/chat.py             chat format; control tokens only ever inserted as ids
slm/infer/grammar.py    Job A decoder that cannot produce invalid JSON
slm/infer/verifier.py   Job B: every number and name checked against the cited records
slm/engine/             the engine: paged KV blocks, fast/RAM/ROM tiers, ROM store, crossover, load and crash tests
slm/eval/               metrics with 95% CIs, ECE, few-shot baseline, demo
scripts/pipeline.sh     every stage of the flow, in order
notebooks/              Kaggle notebooks that call pipeline.sh
tests/                  pytest suite (CPU, offline, tiny random-weight model)
leetcode/               Part 6
```

## Reproducing everything

See `docs/RUNBOOK.md`, the step-by-step plan on free Kaggle GPUs. In short:

```bash
bash scripts/pipeline.sh data       # CPU session
bash scripts/pipeline.sh sweep      # GPU
bash scripts/pipeline.sh pretrain   # GPU, re-run each session until done (resumes)
bash scripts/pipeline.sh sft        # GPU
bash scripts/pipeline.sh eval       # GPU
bash scripts/pipeline.sh engine     # GPU
bash scripts/pipeline.sh report     # CPU: figures + docs/results/tables.md
```
