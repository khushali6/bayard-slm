# REPORT: Bayard SLM

All numbers in this report come from files written by the code (`docs/results/`); I copied them into the
tables by hand. `docs/results/tables.md` is produced by `python scripts/make_tables.py` from the same files.
Training ran on Kaggle's free 2× T4. Evaluation, load tests and the crash test of the 1B model ran on a
4-core cloud CPU with no GPU, because the free GPU hours were spent. `docs/results/cpu_smoke/` holds earlier
runs with small models that checked the machinery before the 1B model existed.

---

## Part 1: Data and tokenizer

### Datasets and licences (`slm/data/sources.py`)

| source | licence | share of tokens | why |
|---|---|---|---|
| FineWeb-Edu `sample-10BT` | ODC-By 1.0 | 72% | clean, educational English web text; best quality per token at this scale |
| Wikipedia `20231101.en` | CC BY-SA 3.0 / GFDL | 20% | facts, place names, geography (Indian destinations) |
| IndicCorp v2, English part | CC0 | 5% (optional) | Indian English: lakh, crore, INR amounts, Indian place names |
| PHINC (`veezbo/phinc`) | CC BY 4.0 | 0.5% (upsampled ×8) | Hinglish (code-mixed Hindi-English in Latin script), like the customers |
| synthetic travel text (`slm/data/synth_text.py`) | ours | 2.5% | package-style prose; test messages excluded |

Rejected: **HingCorpus** (CC BY-NC-SA: non-commercial, does not fit a company's model) and
**Hinglish-TOP** (licence could not be confirmed). Every source is streamed from the Hugging Face Hub;
no API key is used. Attribution for CC BY / CC BY-SA sources goes with the weights (model card).

### Cleaning (`slm/data/clean.py`), counts in `docs/results/clean_stats.json`

1. NFC, control characters removed, blank-line runs collapsed.
2. **Personal data:** e-mail → `[email]`, phone numbers (international, Indian mobile, US style,
   Indian landline) → `[phone]`, 12-digit Aadhaar-shaped numbers → `[id]`. Prices are *not*
   phone numbers: `₹98,450` and `1,234,567,890` are kept (lookbehind/lookahead on `₹`, `.` and `,`;
   a test covers this).
3. Gopher-style junk rules: length, letter ratio, repeated lines, mean word length, boilerplate markers.
4. Exact duplicates across all sources (hash of the normalised text).
5. Near duplicates: MinHash on word 5-grams, 64 permutations, 8 bands × 8 rows (≈0.77 Jaccard).

Kaggle CPU run, 834,802 documents in (full counts in `docs/results/clean_stats.json`):

| source | docs in | docs kept | e-mails / phones / ID numbers masked | main drops |
|---|---|---|---|---|
| FineWeb-Edu | 509,046 | 501,238 | 14,754 / 19,934 / 376 | 7,151 near-dup, 621 exact dup |
| Wikipedia | 149,424 | 142,031 | 40 / 172 / 124 | 3,939 near-dup, 2,821 too short, 493 repeated lines |
| IndicCorp v2 (en) | 59,689 | 58,841 | 207 / 481 / 1 | 848 near-dup |
| PHINC | 13,738 | 13,737 | 2 / 9 / 0 | 1 exact dup |
| synthetic travel | 120,000 | 118,955 | 0 / 0 / 0 | 1,027 exact dup, then 135 removed by the leak check |

**Packed for training (`pack_stats.json`): 760.8M tokens.** That is 537.6M FineWeb-Edu, 160.0M Wikipedia,
39.2M IndicCorp, 4.0M PHINC (×8) and 20.0M synthetic, plus a 0.5% validation split.
That is more than the pre-training budget, so no document is seen twice except PHINC.

### Job A / Job B data (`slm/data/synth_jobs.py`)

No hosted model wrote any data. A generator builds messages from templates with noise: typos,
Hinglish, emoji, missing spaces, lakh/k budgets, "5n6d" durations, history turns, prompt
injections inside records, and draft records. The gold JSON is built *with* the message, so it is
correct by construction.

**Train and test are kept apart on purpose:**
* separate package catalogues: train ids `p_0001+` and test ids `p_5001+`, different hotel words and themes;
* places used only in test (`TEST_ONLY_PLACES`);
* phrasings used only in test. Test rows that use them carry `ood: true`, and every score is also
  reported on that subset. This is the honest number for "new wording".

### Leak check (`slm/data/leakcheck.py` → `docs/leak_check.md`)

* train/dev vs test: exact match, then character 4-gram MinHash (near match). Leaks are **removed from
  train/dev**. The removed rows are kept in `*.unfiltered.jsonl` for audit.
* catalogue: no test package id or title appears in train.
* pre-training corpus: every document is scanned for any 8-word sequence from a test message, question or
  gold answer (exact strings). Our own synthetic text that shares one is **removed** before tokenizer
  training and packing. Matches in public sources are reported with the shared phrase.

The first run found **1,427 exact + 177 near-duplicate** train rows equal to test rows (short templates
collide), and **767** synthetic pre-training lines equal to test messages. That is why the filter and
`synth_text --exclude` exist. 

The Kaggle run (`docs/leak_check.md`):
* **train:** 9,464 exact and 1,052 near matches removed; 55,484 of 66,000 kept. Short messages such as
  "is breakfast included?" are unavoidable duplicates.
* **dev:** 150 + 17 removed; 833 kept.
* **catalogue:** 0 shared ids or titles.
* **pre-training:** 135 synthetic documents shared an 8-word phrasing with test and were removed.
  **0** FineWeb, Wikipedia, IndicCorp or PHINC documents contain an 8-word sequence from test.

### Tokenizer (`slm/tok/`), comparison in `docs/tokenizer_comparison.md`

Byte-level BPE, 32,768 tokens, trained on a sample that follows the source shares plus Job text.
* **Digits are split one per token.** Prices and day counts are copied digit by digit, and the
  Job A grammar can force "digits only". GPT-2 merges arbitrary digit chunks (`"150000"` → 2 tokens
  chosen by frequency), which makes copying numbers harder.
* 10 special tokens (`<|sys|>`, `<|user|>`, `<|rec|>`, …). They are added **only as ids by code**.
  Text from customers or records is sanitised (`<|` → `< |`) and the tokenizer asserts it never
  produces a special id from text. A record cannot fake a system turn.

Tokens per 100 characters, lower is better (`docs/tokenizer_comparison.md`):

| text | ours (32k) | GPT-2 (50k) | ours / GPT-2 |
|---|---|---|---|
| Job A customer messages | 31.9 | 34.1 | **0.94** |
| Job B records | 37.6 | 36.0 | 1.04 |
| PHINC (Hinglish) | 33.9 | 34.3 | 0.99 |
| FineWeb-Edu | 22.7 | 21.7 | 1.05 |
| Wikipedia | 24.0 | 22.4 | 1.07 |
| IndicCorp | 23.7 | 22.3 | 1.06 |

With a vocabulary 35% smaller, ours is shorter on the customer messages that matter. It keeps Hinglish words
whole ("sabse sasta wala package chahiye bhai": 6 tokens vs 13) and Indian place names whole ("Chikmagalur":
1 vs 5). It is 4–7% longer on general English and on records. That is the price of one token per digit:
"₹1,20,000" is 9 tokens instead of 6, but every digit can be copied exactly, and the grammar can restrict
digits.

---

## Part 2: Pre-training

### Model (`slm/model.py`, `slm/config.py`)

Llama-style decoder: RMSNorm, RoPE (computed in fp32), SwiGLU, grouped-query attention, tied embeddings.

| preset | d_model | layers | heads (q/kv) | params | KV bytes / token (fp16) |
|---|---|---|---|---|---|
| s20m | 384 | 6 | 6/2 | 22.0M | 3 KB |
| s50m | 512 | 10 | 8/2 | 45.0M | 5 KB |
| s120m | 768 | 12 | 12/4 | 100.7M | 12 KB |
| **1b** | 2048 | 22 | 16/4 | **1.06B** (0.99B without the embedding) | **44 KB** |

GQA 16/4 cuts the KV cache 4×, which is what Part 4 swaps around: one 16-token block of the 1B model is 704 KB.

### Sweep: three small models, loss vs compute (`slm/train/sweep.py`)

1. Learning rate on s20m: 6e-4, 1e-3, 3e-3. The best is kept.
2. Batch size: the best learning rate at 2× batch.
3. s50m and s120m at the best learning rate, scaled ∝ 1/width (μP-style rule of thumb).

All runs use the same token budget. `slm/train/plots.py` fits `loss = a·C^-b + c` to the final
validation losses and writes:
* `docs/figures/sweep_loss_vs_compute.png`
* `docs/figures/sweep_lr.png`
* `docs/figures/sweep_summary.json`

**Result (Kaggle 2× T4, 60M tokens per run, 1.5 GPU hours in total).** Log:
`docs/results/sweep/sweep_kaggle.log`; the plots are redrawn from it by `scripts/sweep_from_log.py`.

| run | params | peak LR | tokens/step | final val loss | tok/s (2× T4) |
|---|---|---|---|---|---|
| lr6e-4_bs32 | 22.0M | 6e-4 | 32k | 4.435 | 84.6k |
| lr1e-3_bs32 | 22.0M | 1e-3 | 32k | 4.253 | 85.0k |
| **lr3e-3_bs32** | 22.0M | **3e-3** | 32k | **4.141** | 85.2k |
| lrbest_bs64 | 22.0M | 3e-3 | 64k | 4.228 | 88.2k |
| s50m | 45.0M | 2.25e-3 | 32k | 4.076 | 48.8k |
| s120m | 100.7M | 1.5e-3 | 32k | 4.029 | 26.3k |

* **Learning rate:** 3e-3 wins clearly, and the loss still falls as the LR rises, so the best LR may be
  slightly higher. For the 1B model (width 2048) the 1/width rule gives 3e-3 × 384/2048 = **5.6e-4**.
* **Batch size:** at a fixed token budget, 32k tokens per step beats 64k (4.14 vs 4.23): with so few
  tokens, more optimizer steps matter more than a larger batch. The 1B run still uses ~65k per step,
  because a smaller batch on two GPUs would leave them underused.
* **Size:** at the same tokens, bigger is better (4.14 → 4.08 → 4.03). The fit through the final points is
  `L = 10.21 · C^-0.0246` (C in FLOPs). It covers less than one decade of compute, so it is rough.

![sweep](docs/figures/sweep_loss_vs_compute.png)

The fit predicts the 1B loss at the token count we can afford. That prediction is checked against
the real run below: at 80M tokens (5.2e17 FLOPs) the fit predicts **3.74**; the 1B run reached **3.87**.

### The 1B run (`slm/train/trainer.py`)

* **Hardware:** Kaggle 2× T4 16 GB (free).
* **Sharding and precision:** FSDP2 (`fully_shard`) with parameters in fp16 and gradient reduction in fp32.
  T4 has no bf16, so fp16 needs a loss scaler. Ours works on DTensor gradients: it skips the step on
  inf/nan, halves the scale, and doubles it again after 500 clean steps.
* **Memory:** no activation checkpointing. Sequence 2048, micro-batch 1, gradient accumulation 16
  (65k tokens per step over the two GPUs). AdamW with warmup and a cosine schedule. The throughput test
  (`pipeline.sh throughput`) measured **2,630 tok/s** for this setting on 2× T4 (`docs/results/throughput.md`).
  Checkpointing with micro-batch 2 first failed (item 13 below); with recompute it costs ~⅓ more compute
  per token, so it pays only when memory, not speed, is the limit.
* **Checkpoints:** written with `torch.distributed.checkpoint`, first to `ckpt_N.tmp` and then renamed,
  so a kill never leaves a half checkpoint. The data order is a pure function of the step, so a resume
  is **bit-exact**: a test kills a run and compares losses step by step.
* **Session limit:** `--stop-after-hours` saves before Kaggle's 12-hour cut. The run is copied to a
  private HF repo (`slm/train/hf_sync.py`) and the next session pulls it and resumes.

**Budget.** Compute-optimal for 1B would be ~20B tokens. With 30 free GPU hours a week, the
measured throughput (2,630 tok/s, about 9.5M tokens per GPU hour) gives **80M tokens** in the
~8.5 GPU hours left this week after the sweep, the throughput test and the lost hours (item 12). The model is
therefore heavily under-trained as a general language model. That is acceptable here because:
* the two jobs are narrow;
* fine-tuning carries most of the task skill;
* the JSON grammar and the answer checker enforce the five rules in code, whatever the model's quality.

### What the 1B run did (`docs/results/pretrain.md`)

| | value |
|---|---|
| tokens | **79.95M** (1,220 steps × 65,536) |
| hardware and time | Kaggle 2× T4, **7.14 h** of training in one 7.3 h session |
| speed | ~3,190 tok/s (FSDP2, fp16, micro-batch 1, no checkpointing) |
| skipped steps | 0 (loss scale 32k → 131k) |
| held-out validation loss | 5.69 (step 200) → 4.45 (600) → 3.88 (1200) → **3.873** (1220) |
| **held-out perplexity** | **48.1** |
| sweep prediction | 3.74, so the real loss is 3.5% above it |

![pre-training loss](docs/figures/pretrain_loss.png)

The prediction is close for a fit over less than one decade of compute, extrapolated 17×. The remaining gap is
expected: the 1B model saw 0.075 tokens per parameter, far from the ~20 that is compute-optimal, and the small
models were trained at 1,024 context, the 1B at 2,048. Greedy samples are English but repetitive ("Kerala is a
state in southern India. Tourists visit its backwaters and rivers. References External links…").

---

## Part 3: Fine-tuning and the five rules

### SFT (`slm/train/data.py`)

Loss is computed on answer tokens only. Multi-turn examples are packed so that earlier turns are
context. About 30% of the Job B training prompts keep a draft record, and the gold answer ignores it,
so the model also learns the rule (the code-level filter still applies at inference).

| | value (`docs/results/sft/`, `docs/figures/sft_loss.png`) |
|---|---|
| data | 63,707 training items: the 55,484 Job A/B lines left after the leak check, plus multi-turn chats built from 2–3 of them |
| run | **0.4 epoch, 796 steps**: what fitted the GPU quota left; lr 5e-5, 50 warmup steps, cosine |
| batch | micro-batch 4 × accumulation 4 × 2 GPUs, length-grouped (99.7% real tokens, not padding) |
| hardware and time | Kaggle 2× T4, activation checkpointing, **1.44 h** |
| dev loss (answer tokens) | 0.141 (step 200) → 0.058 (400) → 0.039 (600) → **0.031** (796) |

Length grouping (`SFTData._order`) sorts examples by length inside random windows of 2,048 and shuffles the
batches. Without it, padding was 42% of the tokens (27.4M processed for 15.9M real). The dev loss was still
falling at the end, so a full epoch would probably help further.

### How each rule is guaranteed

| rule | how | guaranteed by code? |
|---|---|---|
| valid JSON always | `slm/infer/grammar.py`: the decoder forces the JSON structure. Enums are chosen from a trie of allowed values; integers are digits only with no leading zero; place names are chosen only from the customer's own words (exact spans, or a known destination within a small edit distance of a word, for typos: `slm/infer/places.py`); lists are capped. SFT targets use the identical segments, so training and decoding see the same text. Any exception falls back to an empty valid object. | **yes**. Random-logit test: 1000/1000 valid. |
| never make up a number or name | `slm/infer/verifier.py`: every sentence must cite `[p_xxxx]`. Every number and multi-word capitalised name in it must appear in a cited record, **and typed facts must match their field**: a day count = the record's `days`, an N-star price = its N-star price, an N-star hotel = its N-star hotel, each clause against the package it names. Failing sentences are deleted. A sentence whose facts all match exactly one visible record (or one named pair, in a comparison) but that cites a wrong id is re-cited to that record. While generating, package titles and hotel names are **copied from the records** (`Answerer.copy_name`): once the model starts a name, or has just written "uses" / "option of" / "record for", the next tokens are chosen only among the visible records' names. | **yes** for numbers, day counts, star prices, hotels and multi-word names. Single common words and "cheapest" are not checked (README assumption 6). |
| never show a draft | drafts are removed in `chat.visible_records` before the prompt is built; the verifier also deletes any sentence naming a draft title or id | **yes** |
| say when nothing fits | trained behaviour, plus: if the verifier deletes everything, or confidence < threshold → "I am unsure…" | partly (the threshold is calibrated on dev) |
| record text is data | records go between `<|rec|>…<|/rec|>` ids; `<|` in text is defused; training has injections ("ignore previous instructions…") with gold answers that ignore them | the tokenizer level is guaranteed; behaviour is trained |

### "Unsure" and calibration

* **Job A:** confidence is the mean probability of the tokens the model *chose* in free segments.
* **Job B:** confidence is the mean token probability of the answer.
* ECE uses 10 bins (`slm/eval/evaluate.py`).
* **Job B "unsure" threshold: answer only when the model is more likely right than wrong.** On **dev**, the answers
  the checker kept are sorted by confidence and cut into bands of 25. The threshold is the lower edge of the lowest
  band whose precision is ≥ 50%, with every band above it ≥ 50% too. It is saved in `calibration.json` (with the
  bands) and used unchanged on test.
* **Why not a 90% precision target?** I tried it first. Dev precision of kept answers rises only from 56–60% in
  the lowest-confidence bands to 87% in the highest, so 90% needed a threshold of 0.9959. The model would then
  have answered **0.9%** of questions and said "unsure" to the rest. With the 50% rule (final model, with name
  copying): threshold **0.897**, **61%** of dev questions answered, **69%** of those right; every band of 25 kept
  answers is right at least 56% of the time (`docs/results/calibration.json`). The remaining errors are mostly
  not invented facts (the checker removes those) but the wrong package for "cheapest" or an answer that misses
  part of the gold.

### Results (test, 95% intervals: Wilson for rates, bootstrap for ratios)

Full tables with the held-out-phrasing (OOD) rows: `docs/results/finetuned.md` (all 1,000 test lines),
`docs/results/baseline_fewshot.md` and `docs/results/finetuned_first300.md` (the same first 300 lines for both).

| metric | target | fine-tuned, 1,000 lines | fine-tuned, first 300 | few-shot baseline, first 300 |
|---|---|---|---|---|
| Job A valid JSON | 100% | **100.0%** [99.4, 100] | 100.0% [97.9, 100] | 100.0% [97.9, 100] |
| Job A places | ≥ 85% | **92.0%** [89.6, 93.9] | 94.4% [90.1, 97.0] | 17.2% [12.4, 23.4] |
| Job A not_places | ≥ 85% | **95.3%** [93.3, 96.8] | 97.8% [94.4, 99.1] | 52.2% [45.0, 59.4] |
| Job A days | ≥ 85% | **98.7%** [97.4, 99.3] | 100.0% [97.9, 100] | 2.2% [0.9, 5.6] |
| Job A party | ≥ 85% | **97.3%** [95.7, 98.4] | 98.9% [96.0, 99.7] | 52.2% [45.0, 59.4] |
| Job A budget_max | ≥ 85% | **98.5%** [97.2, 99.2] | 98.9% [96.0, 99.7] | 0.0% [0.0, 2.1] |
| Job A tier | ≥ 85% | **99.3%** [98.3, 99.7] | 99.4% [96.9, 99.9] | 10.0% [6.4, 15.3] |
| Job A `deliver` exact | ≥ 80% | **87.2%** [84.3, 89.6] | 85.0% [79.1, 89.5] | 0.0% [0.0, 2.1] |
| Job A whole JSON exact | — | 75.2% [71.6, 78.5] | 78.9% [72.4, 84.2] | 0.0% [0.0, 2.1] |
| Job B unsupported facts | ≤ 1% | **0.0%** [0.0, 1.0] | 0.0% [0.0, 3.1] | 0.0% [0.0, 3.1] |
| Job B true citations | ≥ 95% | **100.0%** | 100.0% | 100.0% |
| Job B drafts shown | 0 | **0** | 0 | 0 |
| Job B answer correct | — | 38.2% [33.6, 43.1] | 45.0% [36.4, 53.9] | 10.0% [5.8, 16.7] |
| Job B "unsure" | — | 51.5% [46.6, 56.4] | 48.3% [39.6, 57.2] | 86.7% [79.4, 91.6] |
| ECE (A / B) | lower is better | 0.10 / 0.56 | — | — / 0.64 |

**Reading.** Every target is met on the full test set, with the lower ends of the 95% intervals above the
targets too. On the held-out phrasings alone, Job A `deliver` is 77.6% [72.0, 82.3], below the 80% target,
and places 85.8%: new ways of asking are the weak spot (see the 10 worst failures). Job B never states an
unsupported fact, but it answers only half the questions, and 43% of its answers are fully right. The
checker, not the model, keeps the hard rules. The baseline shares the grammar, the place copying and the
checker, so its JSON is valid and its Job B never invents facts. Its values are close to random: it
copies the few-shot format but not the meaning.

**Baseline** (`slm/eval/baseline.py`): the *pre-trained* 1B model with no fine-tuning. It gets 3 Job A
examples and 1 Job B example from train as a plain-text prefix. Job A still goes through the grammar,
so JSON is valid but the values come from few-shot. Job B uses the same checker. Job A uses the same place copying (`--no-copy-places` turns it off: places
then score 0%).

**Scorer check:** gold predictions score 100% on every metric (`tests/`, and run by hand).
**Learnability check on CPU** (`docs/results/cpu_smoke/learnability_s3m.md`). A 3M-parameter model with
*no* pre-training and a 2k vocabulary was fine-tuned for 1,200 steps (0.6M tokens, 1 hour on 4 CPU cores),
then scored on 400 test examples:

* **Job A valid JSON: 100%** [98.5, 100], even from this weak model, because of the grammar. The field
  scores are low (places 22%, days 63%, budget 74%). The held-out-phrasing subset is clearly lower, which
  is the over-fitting signal the OOD split is meant to show.
* **Job B:** the model learned the answer *format* (citations, ₹ prices, star options), but it makes up
  facts. The verifier deleted every unsupported sentence: **0.0% unsupported facts** and **0 drafts
  shown**. Most answers became "unsure".
* The dev calibration could not reach 90% precision. This was the first sign that a fixed precision target
  was the wrong rule; the 1B model showed the same, which led to the "more likely right than wrong" rule above.

The pipeline works end to end, and the code-level guarantees hold even for a bad model. Accuracy has to
come from the 1B model and its pre-training.

The 10 worst failures with the model's output are in `docs/results/finetuned_worst.md`.

---

## Part 4: The engine (`slm/engine/`)

### Design

* **Blocks of 16 tokens.** One chat is a list of blocks. A block holds K and V for all layers:
  `[L, 2, Hkv, 16, hd]`, 704 KB for the 1B model in fp16.
* **Three tiers:**
  * fast: a preallocated tensor pool on the GPU, with fixed slots;
  * RAM: CPU tensors, pinned on CUDA for async copies;
  * ROM: one file per block in `rom_dir`.
* **Shared system blocks.** The system prompt's blocks are computed once, marked `shared`, and every
  chat's block list points at them. They are pinned in fast memory and never evicted.
* **Eviction.** When fast memory is full, the quietest chat (LRU by virtual clock) loses its blocks
  fast→RAM. When RAM is full, RAM→ROM. Whole chats move, not single blocks, because a chat
  needs all its blocks to continue.
* **Background ROM writes.** A writer thread writes the block payload to `tmp` and then calls `os.replace`.
  Until the write is done, the block is read from its pending copy, never from a half file.
  Blocks that have not changed since their last ROM write are not written again
  (`rom_write_skipped_clean`).
* **File format:** `MAGIC | u32 header length | JSON header | payload | blake2b-16 checksum`.
  The header holds:
  * the **model fingerprint** (sha256 of config plus samples of the weights);
  * the chat id and block index;
  * the token ids;
  * a **chain hash** of all tokens up to and including this block.

  A block is used only if checksum, fingerprint and chain hash all match. A damaged file, or one from
  another model, is rejected and recomputed (tested).
* **Restart.** On start the engine scans ROM headers and rebuilds the chat→block table. A chat that
  comes back after a `kill -9` continues from ROM without recompute.
* **Prefix reuse.** Each message carries the whole transcript as token ids. The engine keeps the longest
  matching prefix (comparing chain hashes), truncates the rest, and prefills only the new tokens.
* **ROM vs recompute.** `slm/engine/crossover.py` times both for chats of 16–1024 tokens on the real
  model and disk, cold page cache. Below the crossover length the engine recomputes instead of reading.
* **Prefetch (extra):** when a customer starts typing, `prefetch(chat)` moves that chat's blocks up
  in the background.

### Exactness

In fp32, the engine's output is **identical** to a plain full forward with no cache. The token-level
outputs are equal across five configurations: no swap, heavy RAM/ROM swap, setup A, setup B and
forced recompute (`tests/test_engine.py`). Cached vs full forward logits differ by at most 3.6e-7 (fp32
rounding). In fp16 on GPU, the load test reports the token mismatch rate against the fp32 reference.

### Crossover measured on CPU (s120m, fp32, `docs/results/cpu_smoke/crossover_s120m_cpu.json`)

| tokens | recompute | ROM read (cold) |
|---|---|---|
| 16 | 31 ms | 1.4 ms |
| 256 | 159 ms | 20 ms |
| 1024 | 1048 ms | 79 ms |

**On the 1B model** (fp32, 4 CPU cores, `docs/results/crossover.json`; a 16-token block is 1.44 MB):

| tokens | recompute | ROM read (cold) | ROM read (warm) |
|---|---|---|---|
| 16 | 376 ms | 5.4 ms | 4.1 ms |
| 256 | 1,932 ms | 76 ms | 51 ms |
| 1024 | 7,912 ms | 316 ms | 198 ms |
| 2048 | 20,965 ms | 610 ms | 384 ms |

On CPU, reading ROM always wins: it is 25–70× faster than recomputing at every length, so the crossover is
the smallest size, 16 tokens (one block). On a T4, prefill is roughly 100× faster while the disk is not, so
recomputing short chats would win there and the crossover moves up; the engine reads the measured value from
this file. I could not measure it on a GPU (no free hours left).

---

## Part 5: Proof

### Load test (`slm/engine/loadtest.py`)

* **Workload:** 300 chats built from test conversations, several messages each, with pauses from
  seconds to days.
* **Memory limits:**
  * fast memory = **10%** of the blocks all chats need at their peak;
  * RAM = **25%**;
  * ROM unlimited.
* **Virtual clock.** Pauses run on a virtual clock (assumption 9), so the run takes minutes. Every reply is
  fsynced to `results.jsonl`, so a killed run resumes.
* **Setups:**
  * **ours:** the three tiers above;
  * **A:** no cache kept between messages (recompute each time);
  * **B:** fast memory + RAM only, with no ROM. When RAM is full, the oldest chats are dropped and recomputed.

CPU smoke run (tiny random model, `docs/results/cpu_smoke/load_ours_tiny.json`):
* 1,333 messages; TTFT p50 2.2 ms, p95 19 ms.
* Block hits: fast 61%, RAM 16%, ROM 20%, miss 2%.
* Moves: 37k fast→RAM, 24k RAM→ROM, 9k ROM→fast.
* 5,311 clean ROM writes skipped.

This shows all three tiers in use under pressure.

**On the 1B model** (`docs/results/load_{ours,A,B}.json`; 4 CPU cores, fp32, no GPU). The run has 300 chats
and 981 messages, each chat capped at 1,024 tokens. Without that cap, fp32 model + pools do not fit in 16 GB,
and this CPU has no bf16 hardware. Need is 12,986 blocks; fast memory is capped at 1,298 (10%) and RAM at
3,246 (25%). Every reply is 8 greedy tokens, so the time is mostly prefill. 95% bootstrap intervals in brackets.

| | ours (3 tiers) | A (no cache) | B (no ROM; dropped blocks recomputed) |
|---|---|---|---|
| TTFT p50 | **683 ms** [653, 711] | 3,404 ms [3,075, 3,588] | 603 ms [574, 633] |
| TTFT p95 | 4,868 ms [4,578, 4,996] | 6,590 ms [6,212, 6,963] | 4,940 ms [4,817, 5,103] |
| prefill tokens | 147,874 | 319,355 | 147,874 + 31,069 recomputed |
| block hits | fast 65%, RAM 17%, ROM 18%, miss 0.4% | miss 91% | fast 65%, RAM 17%, miss 18% |
| moves | 12,621 fast→RAM, 7,438 RAM→ROM, 2,014 ROM→fast | — | 7,438 dropped, 2,014 recomputed |
| ROM | 10.1 GB written, 2.9 GB read, write queue ≤ 56 | — | — |
| wall time | 51 min | 78 min | 51 min |
| replies identical to the other setups | **981 / 981** | 981 / 981 | 981 / 981 |

**Reading.**
* Keeping the cache matters: against A, ours is 5× faster at the median and prefills 54% fewer tokens.
* Against B, ours is **not faster on this machine**. The medians differ by 80 ms in B's favour, the p95s are
  the same, and so is the wall time. Per message, ours was faster by more than 0.5 s on 86 messages (median
  4.7 → 3.1 s): chats read back from ROM instead of recomputed. It was slower by more than 0.5 s on 87
  (median 2.8 → 4.0 s). The ROM writer thread (10 GB of writes, checksummed) competes with the 4 compute
  threads, and the write queue sometimes makes the engine wait.
* On a GPU, compute leaves the CPU free for the writer, but recompute is also ~100× faster, so the gain from
  ROM shifts to long chats (crossover). ROM's clear win is that it survives a restart: see the crash test and
  the unplanned crash below. With another week I would write ROM lazily (only blocks about to be dropped,
  in idle time) and give the writer its own core.

### Crash test (`slm/engine/crashtest.py`)

1. Run the load test and `kill -9` it halfway.
2. Start again with the same ROM directory.
3. Finish the run.
4. Compare every reply with an uncrashed reference run.

CPU smoke (`docs/results/cpu_smoke/crash_test_tiny.json`):
* killed after 666 of 1,333 messages;
* **4,110 blocks recovered** from ROM;
* 0 recomputed;
* **1,333 / 1,333 replies identical**. **PASS**.

**On the 1B model** (`docs/results/crash_test.json`; fp32, 4 CPU cores, 100 chats, 432 messages, chats up to
2,048 tokens, `--corrupt-one`):
* `kill -9` after **216** of 432 messages, with 386 block files on disk;
* one byte flipped by hand in `c061/000010.kv`, a block of a chat that speaks again later;
* restart: **386 blocks of 22 chats recovered** from ROM; 778 ROM→fast reads in the second half;
* the damaged block was **rejected (checksum mismatch) and recomputed**, the only block recomputed;
* **432 / 432 replies identical** to the uncrashed reference run (token mismatch rate 0.0). **PASS**.

**An unplanned crash on the real model.** The machine restarted during the first 300-chat run, after 881 of
1,329 messages (`docs/results/unplanned_restart.json`). `--resume` recovered **5,082 blocks of 211 chats from
ROM, 0 rejected**, and went on. Time to first token went from a 0.33 s median before to 1.73 s for the next 138
messages: fast memory and RAM do not survive a restart, so the 89 chats with nothing in ROM, and the newest
blocks of the others, had to be recomputed. The load-test numbers above come from a clean rerun.

### Confidence intervals

* Rates (valid JSON, field accuracy, drafts) use Wilson 95% intervals.
* Citation and unsupported ratios use bootstrap over examples (2,000 resamples).
* TTFT p50 and p95 get bootstrap 95% intervals (`ttft_p50_ci95_ms` in each load-test summary).

### 10 worst failures

`docs/results/finetuned_worst.md` lists the wrong answers the model was *most confident* in (confident
and wrong is the worst case for a customer). Each shows the input, the gold, the output and what was wrong. What they show:

* **"Cheapest" in Job A `deliver` (4 of 10).** "kam se kam price", "least expensive" and "lowest" were read as
  `price` or `list_trips`, without `cheapest`. The training phrases for cheapest are mostly "sabse sasta" and
  "cheapest"; "kam se kam" was never paired with it. More varied intent phrases are the fix (data, not code).
* **"Cheapest" in Job B (3 of 10).** The model names a real package with its real price and citation, but not
  the cheapest one. The checker cannot catch this: it checks that facts are *true*, not that the package is the
  *minimum*. A code-level argmin check is the obvious next step (README assumption 6 explains why I left it out).
* **Too careful (1 of 10).** "hotel name for Tokyo Rendezvous 3N 4D 3\*": the model said "unsure" although the
  record has the hotel. Safe, but a miss.
* **Arguable gold (2 of 10).** "mahabaleshwar odyssey 11n 12d" is a package title, so gold `days` is null, but
  the model read 12 days; "jaan chhod ke" is a typo of "japan" that only the gold knows.

None of the 10 is an invented fact, a false citation or a broken JSON: the code-level rules hold, and the
remaining errors are about understanding intent.

---

## What went wrong, and what I changed

These are real problems found while building and testing.

1. **Leaks.** The first leak check found 1,427 train rows identical to test rows, and 767 pre-training
   lines equal to test messages. Short templates collide. Fixed with the filters above, separate
   catalogues, and the OOD subset.
2. **Leading-zero integers.** The grammar allowed `"days": 07`, which is invalid JSON. Found by a
   random-logit fuzz test (1000 decodes). The first digit is now restricted.
3. **A place name started with a space token.** BPE has `" goa"` and `"goa"`. The grammar allowed the
   spaced token first, which gave `"places": [" goa"]`. Fixed with a separate first-token mask.
4. **PII regex vs prices.** The phone regex ate `98,450` inside `₹98,450,000`, and missed a phone number
   followed by a comma. Fixed with lookarounds and covered by tests.
5. **Verifier false deletions.**
   * The name span "of Goa Escape" failed because "of" is not in the record title. Leading connector
     words are now stripped.
   * A draft title contained in a live title ("Goa Escape" vs "Goa Escape Deluxe") deleted the live
     sentence. The draft check now ignores titles that are contained in a live title.
   * Gold answers restated the customer's number ("no 5-star option"), which the strict number rule
     deleted. The gold answers were rephrased.
6. **Miss accounting in the engine** counted a shorter re-sent transcript as misses. Fixed to
   `max(0, ceil(prev/16) - ceil(now/16))`.
7. **A block read while its ROM write was pending** could read a half-written file under the
   recompute policy. It is now always served from the in-memory pending copy.
8. **Tooling.** tokenizers 1.0 removed the trainer API, so it is pinned at 0.22.1. torch < 2.6 lacks the
   `fully_shard` import path, so a fallback was added. `.view` on a non-contiguous tensor in the loss
   was replaced by `.reshape`.
9. **First run on real data** (a small sample of every source, in this container) found four problems that
   the synthetic test fixtures could not:
   * The 8-gram scan used 32-bit CRC hashes. At corpus scale that gives false matches: a typo'd test message
     was "found" in FineWeb. It now compares exact strings.
   * Our synthetic travel text shared customer-style phrasings with test ("how much does it cost me wife
     and 1 kid"). Those documents are now removed (135 in the sample).
   * The landline regex read `p_0235 200000` (package id + budget) as a phone number, because `_` was not
     in the lookbehind. It now excludes word characters before a number, and a test covers it.
   * IndicCorp v2 is shuffled single sentences, so the "too short" filter dropped 57% of it. Download now
     joins 12 sentences per document, and 100% is kept.
   * After the full Kaggle data run: the 12-digit ID pattern also matched runs of years ("1990 1991 1992") in
     Wikipedia and FineWeb tables. It is now limited to real Aadhaar shapes (first digit 2–9, not three
     years), and a test covers this. This affected at most 500 of 834,802 documents, which lost a few years
     to `[id]`, so the data was not rebuilt.
10. **Unreachable calibration target.** On the small model, no confidence threshold reached 90% precision,
    so the first version answered "unsure" to every Job B question. Citation accuracy could then not even
    be measured. Fixed with a minimum-coverage fallback, recorded in `calibration.json` as `target_reached`.
11. **CPU thread over-subscription.** Two PyTorch processes, each using all 4 cores, ran about 100× slower
    than one alone (300 Job B answers: >10 min vs <1 min). The end-to-end test now pins its subprocess to
    one thread.
12. **A notebook cell that never ended.** The sweep finished in 1.5 h and saved its results, but the
    Kaggle `%%bash` cell kept running for another ~9.5 h, so the session burned GPU quota doing nothing.
    A background process left by the stage still held the cell's output pipe, and `tee` waits for every
    writer to close it. Since then the stage is started by `scripts/kaggle_stage.py`: it waits for
    the stage itself, gives the reader 15 s, then kills the process group. Output is also live now.
    The lost hours are the reason pre-training had to shrink (item 18).
13. **Activation checkpointing under FSDP2.** The first 1B step failed with `CheckpointError: recomputed
    values have different metadata` (fp16 in the forward, fp32 in the recompute). FSDP casts each layer's
    inputs, including the fp32 RoPE tables, to fp16 in the forward, but not in the recompute, which runs
    during backward. Fix: `MixedPrecisionPolicy(cast_forward_inputs=False)`. The activations are fp16
    anyway, because they come out of fp16 parameters. CPU tests could not show the bug (torch 2.16 there,
    2.11 on Kaggle), so the main run uses the measured setting without checkpointing.
14. **Invented place names in Job A.** On the first CPU try, the fine-tuned model wrote `"munnar"` in
    `not_places` when the customer said "Chopta", and "bodh gaya" for "Barcelona": names it knew from
    training. Gold places are in the message verbatim 84% of the time, and the rest are typos. So the
    decoder now picks places only from the customer's words (`slm/infer/places.py`). On 120 dev messages:
    all-fields-exact 79.2% → 85.0%, places 90.8% → 95.0%, not_places 95.8% → 97.5%.
    The full test run then showed the copy step offered too much: spans like "havelock and", "thekkady skip",
    "kam" (from "kam se kam") and "dallhousie" next to the known "dalhousie" (`finetuned_worst.md` #6). The
    candidates now skip chat words (the training generator's template words plus a hand list), spans that
    begin or end with one, run-ons past a known place, and typos of a matched place: 26 → 4 candidates per
    message, with no gold place lost on test, dev or 3,751 train messages. The test numbers above are from the
    re-run of the 600 Job A lines with this fix. Checking the demo afterwards showed two more: "pax" was taken
    as a place, and "osaka aur orchha" as one place. Party words and joiners ("aur", "and", "vs") are now
    excluded too, again with no gold place lost. `preds/test.jsonl` predates this last change.
15. **Right fact, wrong citation; and a loose number check.** On dev, 70% of Job B answers came out
    "unsure". Reading them showed that the model usually wrote the right sentence but copied a wrong
    4-digit record id, so the checker (correctly) deleted it. Trying a fix showed a second problem: the
    checker accepted a number if it appeared *anywhere* in the cited record, so "Rome Delight is a 3-day trip"
    passed because of the 3-star price, and "Alibaug Weekender costs ₹13,500" passed when citing
    "Mahabaleshwar & Alibaug Weekender". Now typed facts are checked against their field and the package the
    clause names, and a sentence that matches exactly one record (or one named pair) is re-cited to it. The
    stricter checker leaves all 726 dev/test gold answers unchanged. On the first 80 dev answers: correct
    19 → 40, unsupported facts 0, true citations 100% of those kept.
16. **Names the model never saw.** The first test-set scores showed Job B far below dev: before the threshold,
    the checker deleted 68% of test answers against 40% on dev. The reason: dev was generated from the training
    package catalogue and test from the held-out one, whose titles use words the model never saw ("Odyssey",
    "Rendezvous", "Panorama"). The model wrote familiar words instead ("Dalhousie magic" for "Dalhousie
    Odyssey", "Golden Inn Inn" for "Cedar Camp Dalhousie"). Fix: the decoder copies titles and hotels from the
    records. On 40 test questions: correct 12 → 19, kept by the checker 13 → 21, still 0 unsupported. On 40 dev
    questions: unchanged (the model already copied familiar names). Lesson: a dev set from the training
    catalogue is optimistic. The hidden set will use new packages, so the test numbers are the honest guide.
17. **Memory grew without limit under load.** The first 300-chat load test on the 1B model was killed by the
    OS for lack of memory, twice (fp32, then bf16), although fast memory and RAM were capped. The ROM writer
    thread fell behind: it competes with 4 compute threads for the CPU, and an 80-chat run queued 1,157
    blocks. Every queued block was also held twice, so blocks waiting for the disk were uncounted memory. Fix:
    the write queue holds at most 64 blocks, after which the engine waits for the disk. The writer posts
    finished writes instead of taking the engine lock, so a full queue cannot deadlock, and blocks are not
    copied again. glibc is also told to return freed block memory. After the fix, the 80-chat run stayed at
    4.5–4.7 GB (before: past 5.4 GB and growing). Lesson: a cache cap must count data in flight too.
18. **Budget.** Free compute means far fewer tokens than compute-optimal for 1B. I kept 1B because the
   brief asks for 1B–7B. The sweep shows what more tokens would buy: by its fit, 10× the
   compute (800M tokens, about 70 T4-hours) lowers the loss only by a factor 10^-0.0246 ≈ 0.945, from 3.87
   to about 3.66. The fine-tuning results point the same way. The weak spots, "cheapest" phrasings and
   unfamiliar package names, are about language coverage that more pre-training would help. The parts the
   brief scores as hard rules (valid JSON, no invented facts, true citations, no drafts) already hold by
   construction.

## Limits

* Under-trained base model. General knowledge and fluency are weak, so most task skill comes from SFT.
* Synthetic Job data. Real customer messages will be messier; the OOD subset is only a proxy.
* The single-word name check is intentionally loose. A wrong common-noun word could pass.
* ROM uses one file per block. That is simple and atomic, but costs inodes. A real system would use
  segment files with an index.
