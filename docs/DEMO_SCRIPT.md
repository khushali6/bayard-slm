# Demo video: shot list (8–12 min)

Record it yourself, in your own voice, with the screen visible (OBS Studio is free). This is only an
outline of what to show. Say things in your own words. Do not read a script someone else wrote.
Use a Kaggle T4 notebook or any machine with the model downloaded.

| min | show | say (points, not a script) |
|---|---|---|
| 0:00–1:00 | README top + repo layout | what you built: a 1B model from scratch, two jobs, own engine; free compute only |
| 1:00–2:30 | `docs/figures/sweep_loss_vs_compute.png`, `pretrain_loss.png` | the sweep, the fit, why 1B with few tokens, what the fit predicted vs what you got |
| 2:30–4:30 | `python -m slm demo` (it prints its random seed) | 5 random test examples live: Job A JSON, Job B answer with `[p_xxxx]`; point at a typo/Hinglish one |
| 4:30–5:30 | `slm/infer/grammar.py` + one Job B answer with a removed sentence (`--debug` output) | why JSON can never be invalid; how the checker removes unsupported facts and drafts |
| 5:30–6:30 | `docs/results/finetuned.md` | the Part 3 table with intervals, the OOD rows, the baseline, ECE; one target you missed (if any) and why |
| 6:30–8:30 | `python -m slm loadtest ... --print-every 200` (a short run, `--chats 50`) | blocks moving fast→RAM→ROM live; then the full 300-chat numbers: ours vs A vs B |
| 8:30–10:00 | crash test: start the load test, `kill -9` it, start again with `--resume` | "recovered N blocks from ROM", identical replies; open one ROM file header (checksum, model id) |
| 10:00–11:00 | `docs/results/finetuned_worst.md` | 2–3 of the worst failures and what you would change |
| 11:00–12:00 | — | what went wrong during the week; what you would do with more compute |

Before recording:
* run `python -m slm demo` once to check it works, then let the recording use a fresh random seed;
* keep secrets off screen. Do not open Kaggle's Secrets panel or any `.env` file.
