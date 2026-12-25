# Demo video: what to show, with the exact commands (8–12 min, one take)

The brief: record your screen **with your own voice**, in **one take**, everything running **live on your own
machine**. A submission without the video is not scored. This page lists what to show and the commands to type.
The "say" column gives points to cover, not a script: say them in your own words.

## Before recording (once, ~15 min, not on camera)

A laptop with 8 GB+ RAM is enough. No GPU is needed: on CPU the model runs in fp32, about 5–15 s per example.

```bash
git clone https://github.com/khushali6/bayard-slm && cd bayard-slm
```
```bash
pip install -r requirements.txt
```
```bash
python scripts/download_model.py
```
```bash
python -m slm demo --n 1
```

The last command checks that everything works. Close every window that shows a token or secret
(Kaggle Secrets, Hugging Face settings, any `.env` file). Increase the terminal font size. Open these files in an
editor or browser tab so you can switch to them quickly:
`REPORT.md`, `docs/leak_check.md`, `docs/tokenizer_comparison.md`, `docs/figures/sweep_loss_vs_compute.png`,
`docs/figures/pretrain_loss.png`, `docs/figures/sft_loss.png`, `docs/results/finetuned.md`,
`docs/results/tables.md`, `docs/results/finetuned_worst.md`.

## The 7 things the brief requires, in order

| # | min | show | say (points, not a script) |
|---|---|---|---|
| 0 | 0:00–0:45 | README top | what you built: a 1B model from random weights, two jobs, your own engine; free compute only (Kaggle 2× T4) |
| 1 | 0:45–2:15 | REPORT.md Part 1 table, `docs/leak_check.md`, `docs/tokenizer_comparison.md` | which datasets and why (English web, Wikipedia for places, Indian English, Hinglish), licences; the leak check removed 9,464 exact + 1,052 near matches from train; the tokenizer: `₹` is one token (GPT-2 breaks it into 3 byte pieces), digits are one per token on purpose (so prices are copied digit by digit), Hinglish words stay whole ("sabse sasta wala package chahiye bhai": 6 tokens vs 13); customer messages need 6% fewer tokens than GPT-2 |
| 2 | 2:15–3:45 | `docs/figures/sweep_loss_vs_compute.png`, `pretrain_loss.png`, `sft_loss.png` | three small models chose the learning rate; the fit predicted 3.74, the 1B reached 3.87 (perplexity 48) after 80M tokens in 7.1 h; why so few tokens (free GPU hours) |
| 3 | 3:45–5:45 | **command A** below | the script picks 5 test examples at random (point at the seed it prints); Job A JSON is always valid; Job B cites `[p_xxxx]`, and the "raw" line shows what the checker removed or re-cited |
| 4 | 5:45–7:45 | **command B** below | blocks moving fast→RAM→ROM as it runs (point at the counters); then `docs/results/tables.md`: the full 300-chat results, ours vs A vs B |
| 5+6 | 7:45–9:45 | **command C** below | it is killed with `kill -9` halfway, one ROM block is damaged by hand, it restarts: "recovered N blocks", "rejected (checksum mismatch) -> recompute", and every answer identical |
| — | 9:45–10:45 | `docs/results/finetuned.md`, `docs/results/finetuned_worst.md` | the scores with 95% intervals against the targets; 2 of the worst failures and why they happened |
| 7 | 10:45–11:30 | — | **in your own words: one decision you would change with another week** |

### Command A: 5 random test examples (step 3)

```bash
python -m slm demo
```

It prints `random seed …: picked […]`, then for each example the input, the model's output, the gold and whether
it is right. Do not pass `--seed`: the brief wants the script to pick them on screen.

### Command B: the engine under load, live (step 4)

```bash
python -m slm loadtest --model-dir artifacts/final --chats 12 --max-new 8 --short-replies --print-every 5 --out runs/demo_load
```

Each `[load]` line shows how many blocks are in fast memory / RAM / ROM and how many moved between each pair of
tiers. Memory is capped at 10% (fast) and 25% (RAM) of what the chats need, so ROM is used. It takes a few minutes
on CPU. Afterwards, show the full 300-chat run in `docs/results/tables.md`.

### Command C: kill -9, a damaged ROM block, restart, same answers (steps 5 and 6)

```bash
python -m slm.engine.crashtest --corrupt-one --model-dir artifacts/final --chats 8 --max-new 8 --short-replies --print-every 100 --out runs/demo_crash
```

What it does, in order (point at each line as it appears):
1. `== 1. reference run (no crash)`: the same load test without any crash;
2. `== 2. … kill -9 after N of M messages` and `== KILLED (SIGKILL …)`: the engine process is killed;
3. `== DAMAGED one ROM block by hand: flipped one byte of rom/blocks/…`;
4. `== 3. restart with --resume`: `[engine] recovered … blocks … from ROM` and
   `[engine] block …/… rejected (checksum mismatch) -> recompute`;
5. `== 4. result`: `identical_replies` equals `messages`, then `PASS: all answers identical`.

Optional: open the damaged file's header to show the model id and checksum:
```bash
head -c 400 runs/demo_crash/crashed/rom/blocks/*/000000.kv | strings | head -5
```

## After recording

Upload it (for example unlisted on YouTube, or Google Drive with link sharing) and put the link in README.md under
"Demo video".
