# RUNBOOK: from this repo to a submitted assignment, on free compute only

Everything here is free: GitHub, Kaggle (CPU + 30 GPU hours a week on 2× T4), and Hugging Face
(private repo for checkpoints, public repo for the final weights). No paid API, no hosted AI model.

Total GPU budget used by this plan: **~28 of the 30 weekly hours**. Check the quota bar in the Kaggle
editor before each session.

## 0. Accounts and secrets (30 min, day 1)

1. **GitHub:** create a repository `bayard-slm` and push this code. Keep it private until you submit
   if you prefer.
2. **Kaggle:** sign up and verify your phone number. Without phone verification there is no internet and
   no GPU in notebooks.
3. **Hugging Face:** sign up, then create a **write** token (Settings → Access Tokens).
4. **Two HF model repos**, both created automatically by the scripts:
   * `khushali678/bayard-slm-work`: **private**. Carries data, checkpoints and results between Kaggle sessions.
   * `khushali678/bayard-slm-1b`: the final weights the reviewers download (public at submission).
5. **Kaggle secrets** (notebook editor → Add-ons → Secrets), ticked for each notebook:
   * `HF_TOKEN`: the write token.
   * `GITHUB_TOKEN`: only if the GitHub repo is private. Use a fine-grained token, read-only "Contents",
     limited to that one repo.

   Secrets never go in the code, in git, or in the notebook text. `.gitignore` already blocks `.env`
   and `*.token`.
6. In both notebooks, set `GITHUB_REPO` and `HF_REPO` in the first cell.

## 1. Data (Kaggle CPU, no GPU quota, ~3 h, day 1)

Import `notebooks/01_data_cpu.ipynb` into Kaggle (File → Import Notebook).
* Accelerator: **None**. Internet: **on**.
* **Save Version → Save & Run All**: it runs in the background, so you can close the tab.

It runs `pipeline.sh data`:
1. Job A/B data, with separate train/test catalogues and an OOD subset.
2. Download.
3. Synthetic travel text.
4. Cleaning (PII, junk, exact and near duplicates).
5. Leak check.
6. Tokenizer and the GPT-2 comparison.
7. Packing.

Then it runs pytest. Packed tokens, tokenizer, Job data and `docs/` are pushed to `HF_REPO` under
`prep/` and `docs/`.

**Check before going on:**
* `docs/leak_check.md` says 0 leaks remain.
* `docs/tokenizer_comparison.md` exists.
* `docs/results/clean_stats.json` shows the PII counts.

## 2. Sweep + throughput (GPU, ~2 h, day 2)

Import `notebooks/02_train_gpu.ipynb`.
* Accelerator: **GPU T4 x2**. Internet: on.
* Set `STAGE = 'sweep'` and run all. Then set `STAGE = 'throughput'` and run the last cells again.

Outputs:
* `docs/figures/sweep_loss_vs_compute.png`
* `sweep_lr.png`
* `sweep_summary.json`, which includes the best learning rate.

The throughput stage runs 8 steps of the 1B model in three settings (checkpointing with micro-batch 2,
no checkpointing with micro-batch 1, checkpointing with `--compile`) and prints a line starting
`[throughput] RESULT`. Use the fastest setting (`MB`, `GA`, `PRE_FLAGS`) and set
`PRETRAIN_TOKENS = tok_s × (pre-training hours you can afford) × 3600`.
The learning rate comes from the sweep: 3e-3 at width 384, scaled to width 2048 → 5.6e-4 (the default).

**Stopping a session.** The stage cell runs `scripts/kaggle_stage.py`, which prints
`[kaggle_stage] <stage>: finished OK` when done. In an interactive session, press ⏻ right then: an open
session uses quota even when idle. For long stages prefer **Save Version → Save & Run All**, which ends
by itself.

## 3. Pre-training (GPU, 2 sessions × 10 h, days 2–4)

Set `STAGE = 'pretrain'`, with `HOURS = '10'` (already set in the notebook). Use **Save Version → Save & Run All**
(a background run is not stopped by a closed tab).
* The trainer stops itself at 10 h.
* It saves a checkpoint every 40 min, and pushes the run to `HF_REPO` every 2 h and at the end.
* The next session pulls the checkpoint and **resumes exactly** (same data order, same losses).

Run it again until the log says the token budget is reached. Then the stage exports `artifacts/base`.

* Watch `loss` and `skipped`. A few skipped steps at the start are normal (fp16 loss scale search).
* If loss turns to nan, or many steps are skipped in a row: lower `LR` to 2e-4 and re-run (it resumes).
* If you get CUDA out-of-memory: `export MB=1 GA=32` (same tokens per step).

## 4. Fine-tuning (GPU, ~2.5 h, day 4–5)

`STAGE = 'sft'`. Output: `artifacts/final`, pushed to `HF_REPO`.

## 5. Evaluation (GPU, ~2 h, day 5)

`STAGE = 'eval'` runs:
1. dev predictions, then calibration (`calibration.json`);
2. test predictions → `preds/test.jsonl`;
3. scores with 95% intervals → `docs/results/finetuned.md` plus the 10 worst failures;
4. the few-shot baseline on the base model → `docs/results/baseline_fewshot.md`.

**Note the wall time of the test `run`.** It shows whether 1,000 hidden lines fit in 60 minutes. A T4 is
slower than the 24 GB GPU the reviewers use, so if it fits here it fits there.

If a Part 3 target is missed: read `finetuned_worst.md`. Common fixes are more SFT data of the failing
kind (`--train-a/--train-b`, or the generator's templates) and a second SFT epoch (`--epochs 2`).
Re-run only `sft` and `eval`.

## 6. Engine proof (GPU, ~2 h, day 5–6)

`STAGE = 'engine'` runs:
* crossover on the 1B model;
* load tests for ours, setup A and setup B (300 chats; fast memory 10% and RAM 25% of need);
* the `kill -9` crash test.

Results go to `docs/results/`.

## 7. Report (CPU, 10 min, day 6)

Run `STAGE = 'report'` in a CPU session. It makes the plots plus `docs/results/tables.md`.

## 8. Put it together (day 6–7)

1. Download `docs/` and `preds/` from `HF_REPO`:
   ```bash
   python -m slm.train.hf_sync pull --repo khushali678/bayard-slm-work --remote docs --local docs
   ```
   ```bash
   python -m slm.train.hf_sync pull --repo khushali678/bayard-slm-work --remote preds --local preds
   ```
2. Publish the weights:
   ```bash
   python scripts/upload_model.py --repo khushali678/bayard-slm-1b --dir /kaggle/working/artifacts/final
   ```
   Set `REPO` in `scripts/download_model.py`, and make the HF repo public at submission.
3. Fill every `<FILL>` in README.md and every `<RESULT>` in REPORT.md from `docs/results/tables.md`.
   Write the "what I decided myself" line in README in your own words.
4. Check that the 5 commands in README work on a clean machine (a fresh Kaggle CPU notebook works).
5. `git grep -nI "hf_\|ghp_\|github_pat"` must find no token. Then commit and push.
6. **Part 6 (LeetCode):** solve the 3 problems yourself, with no AI, in `leetcode/`.
7. **Demo video:** record it yourself, 8–12 min (`docs/DEMO_SCRIPT.md`).

## If the GPU quota runs out

* Google Colab (free T4, single GPU, a few hours a day) can run `eval`, `engine` and `sft` with `GPUS=1`.
  Clone the repo, set `HF_TOKEN` in Colab secrets, then:
  ```bash
  HF_REPO=khushali678/bayard-slm-work bash scripts/pipeline.sh eval
  ```
* The Kaggle quota resets weekly. A run that crosses the reset gets a second 30 hours.
* Cutting pre-training to 1 session (10 h) still gives a working model. The grammar and the checker
  keep the five rules either way; only accuracy drops. Say so in REPORT.md if you do this.

## Where things are

| what | where |
|---|---|
| packed tokens, tokenizer, Job data | `HF_REPO/prep/` (and the output of notebook 01) |
| sweep / pre-training / SFT runs | `HF_REPO/runs/` |
| base and final model | `HF_REPO/artifacts/{base,final}` |
| results, figures, predictions | `HF_REPO/docs`, `HF_REPO/preds` |
