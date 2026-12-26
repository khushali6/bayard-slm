# Demo video: how to record it (8–12 min, one take, your own voice)

The brief: a screen recording, **8–12 minutes, in one take, in your own voice**, with everything running live.
A submission without the video is not scored. This page gives the setup, the exact commands (each one checked
on the 1B model), what to show when, and points to cover. The points are reminders, not a script: say them in
your own words. Step 7 (one decision you would change) must be entirely your own.

Runtime of the three live commands on a 4-core CPU: **A 1.4 min, B 2.3 min, C 2.5 min** (about 6 minutes of the
video). You talk over them while they run.

---

## 1. Pick the machine (once)

| option | when | notes |
|---|---|---|
| **your laptop, macOS or Linux** (recommended) | 16 GB RAM (8 GB can work if everything else is closed), 6 GB free disk | no GPU needed: the model runs on the CPU in fp32 (about 5–12 s per example) |
| your laptop, Windows | same | works with Python for Windows; if anything misbehaves, use WSL (Ubuntu) and run the same commands there |
| Kaggle notebook (CPU, free) | the laptop is too small or too slow | 30 GB RAM, Linux. Run each command in a cell starting with `!` and record the browser tab |

## 2. Setup (once, about 20 minutes, not on camera)

The repo will be private, so get the code while logged in to GitHub: open
https://github.com/khushali6/bayard-slm → green **Code** button → **Download ZIP**, unzip it, and open a
terminal in that folder (it is called `bayard-slm-main`). Or, if you use git with your GitHub login:

```bash
git clone https://github.com/khushali6/bayard-slm
```
```bash
cd bayard-slm
```

Python 3.10 or newer. A virtual environment keeps it clean:

```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
(Windows PowerShell: `.venv\Scripts\Activate.ps1`)

```bash
pip install -r requirements.txt
```
```bash
python scripts/download_model.py
```
The download is about 2 GB, from https://huggingface.co/khushali678/bayard-slm-1b (public, no login).

**Full rehearsal:** run the three commands of section 4 once, start to finish, so you know what appears and how
long it takes. Then delete the outputs, so the take starts clean:

```bash
rm -rf runs
```
(Windows PowerShell: `Remove-Item -Recurse -Force runs`)

## 3. Recording setup

* **Recorder:** OBS Studio (free, every OS) with "Display Capture" and your microphone; or on macOS
  `Cmd + Shift + 5` → "Record Entire Screen", Options → your microphone. Record the **whole screen**, not one window,
  because you switch between the terminal and the files. (The Windows Game Bar records only one app: use OBS.)
* **Test 20 seconds first:** check that your voice is clear and the terminal text is readable in the recording.
* **Screen:** terminal font large (about 16–18 pt), dark or light theme, nothing else on screen. Close every
  window that shows a token or password (Kaggle settings, Hugging Face settings, `.env` files, email).
* **Open these files beforehand** in an editor or browser tabs, in this order, so switching is one click:
  1. `README.md`
  2. `REPORT.md` (Part 1 data table)
  3. `docs/leak_check.md`
  4. `docs/tokenizer_comparison.md`
  5. `docs/figures/sweep_loss_vs_compute.png`
  6. `docs/figures/pretrain_loss.png`
  7. `docs/figures/sft_loss.png`
  8. `docs/results/finetuned.md`
  9. `REPORT.md` (Part 5: load test table and crash test)
  10. `docs/results/finetuned_worst.md`
* Keep a timer in view (phone) to stay between 8 and 12 minutes.
* **One take:** if a command is slow, keep talking about what it is doing. If something fails, say what happened
  and carry on; do not cut the video.

## 4. The video, minute by minute

| # | time | show | points to cover (in your own words) |
|---|---|---|---|
| 0 | 0:00–0:40 | `README.md` top | who you are; what you built: a 1.06B model trained from random weights on public data, two jobs (message → JSON, answer with citations), your own inference engine with fast memory / RAM / disk; free compute only (Kaggle 2× T4) |
| 1 | 0:40–2:00 | `REPORT.md` Part 1, `docs/leak_check.md`, `docs/tokenizer_comparison.md` | the datasets and why (English web, Wikipedia for places, Indian English, Hinglish) and their licences. Leak check: 9,464 exact + 1,052 near copies of test messages removed from train; 0 test packages in the training catalogue. Tokenizer: Hinglish stays whole ("sabse sasta wala package chahiye bhai": 6 tokens vs 13 for GPT-2), digits are one per token so prices are copied digit by digit, `₹` is one token (GPT-2: 3 byte pieces); customer messages need 6% fewer tokens than GPT-2 |
| 2 | 2:00–3:00 | the three loss figures | three small models (sweep) chose the learning rate and gave a fit that predicted a loss of 3.74; the 1B reached 3.87 (perplexity 48) on 80M tokens in 7.1 h; fine-tuning loss 0.14 → 0.03; why so few tokens: 30 free GPU hours a week |
| 3 | 3:00–4:45 | **command A** | the script picks 5 test examples at random: point at the seed and ids it prints. Job A: the JSON is always valid (the decoder cannot write anything else). Job B: every fact cites `[p_xxxx]`; compare "model raw" with "final": the checker deletes a sentence with a wrong fact and says "unsure". Some examples will be wrong: say why (that is fine, and honest) |
| 4 | 4:45–7:15 | **command B**, then `REPORT.md` Part 5 load-test table | while it runs: blocks of 16 tokens; fast memory capped at 10% and RAM at 25% of what the chats need; point at the counters as blocks move fast → RAM → ROM (disk) and come back (`rom->fast`). Then the full 300-chat result: 5× faster than no cache (A); the same as B on this 4-core CPU because disk writes compete for the CPU (say it plainly, as in the REPORT); 981/981 answers identical across all setups |
| 5+6 | 7:15–9:45 | **command C** | it reuses the run you just watched as the reference. Point at each line: `kill -9` halfway (a hard kill: no cleanup), one ROM block damaged by hand, restart: "recovered N blocks", "rejected (checksum mismatch) -> recompute", then every answer identical and `PASS`. Mention the same test on 100 chats (432/432) in the REPORT, and the unplanned machine restart (5,082 blocks recovered, 0 rejected) |
| — | 9:45–10:45 | `docs/results/finetuned.md`, `docs/results/finetuned_worst.md` | the targets against the results with 95% intervals: valid JSON 100%, fields 92–99%, deliver 87.2%, unsupported facts 0%, citations 100%, drafts 0; the weak spots: Job B answers fully right 38%, new phrasings of "cheapest". Two of the 10 worst failures and why |
| 7 | 10:45–11:30 | your face or the README | **one decision you would change with another week, in your own words** |

### Command A: 5 random test examples

```bash
python -m slm demo
```

Do not pass `--seed`: the brief wants the script to pick the examples on screen. Each example shows the input,
the model's output, the gold answer and whether it is right.

### Command B: the engine under load, live

```bash
python -m slm loadtest --model-dir artifacts/final --chats 12 --max-tokens 1024 --max-new 8 --short-replies --print-every 4 --out runs/demo_load
```

Each `[load]` line: blocks in fast memory / RAM / ROM, and how many moved between the tiers. RAM fills around
message 20 and ROM is used from about message 24. It ends with a summary (time to first token, hit rates).

### Command C: kill -9, a damaged ROM block, restart, same answers

```bash
python -m slm.engine.crashtest --corrupt-one --skip-reference --reference runs/demo_load --kill-at 0.6 --model-dir artifacts/final --chats 12 --max-tokens 1024 --max-new 8 --short-replies --print-every 100 --out runs/demo_crash
```

It must use exactly the same settings as command B, because B's run is the reference. What appears, in order:
1. `== 2. same load test; kill -9 after 27 of 45 messages`, then `== KILLED (SIGKILL …) … ROM files on disk: 20`;
2. `== DAMAGED one ROM block by hand: flipped one byte of rom/blocks/c005/000010.kv`;
3. `== 3. restart with --resume`, `[engine] recovered 20 blocks of 1 chats from ROM`,
   `[engine] block c005/10 rejected (checksum mismatch) -> recompute`;
4. `== 4. result`: `"identical_replies": 45`, then `PASS: all answers identical`.

(Checked on the 1B model with these exact commands. The workload has a fixed seed, so you should see the same
messages; the number of ROM files at the kill and the damaged block can differ a little, because disk writes run
in the background.)

## 5. Step 7: your decision (prepare, do not read)

Think of one decision you made, what you would do instead with one more week, and why. The REPORT's "What went
wrong" and "Limits" sections list the decisions and their measured effects if you want to refresh your memory,
but choose and explain it yourself, in your own words. Speak for about 45 seconds.

## 6. After recording

1. Check the length (8–12 min), that your voice is audible, and that no token or password is visible anywhere.
2. Upload it: YouTube as **Unlisted**, or Google Drive with "Anyone with the link can view".
3. Put the link in `README.md` at `<FILL: link>` (under "Setup and run"), commit and push.

## If something goes wrong

| problem | fix |
|---|---|
| `Killed` or the laptop freezes (out of memory) | close other apps; or use a Kaggle CPU notebook |
| `FileNotFoundError: artifacts/final/...` | run `python scripts/download_model.py` again |
| command C shows `ROM files on disk: 0` | command B and C did not use the same settings: delete `runs`, run B, then C, exactly as above |
| very slow (more than 20 s per example in A) | an old CPU: still fine, keep talking while it runs; or use Kaggle |
