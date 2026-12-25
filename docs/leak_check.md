# Leak check

Test set: 1000 examples (600 Job A, 400 Job B). Near match = character 4-gram Jaccard >= 0.8.

## train.jsonl vs test

- 66000 examples checked: 9464 exact and 1052 near matches of a test example -> **removed**; 55484 kept.
- e.g. `Is it safe to travel there in monsoon?` (exact, 1.00); `hello ji - wifi milega?` (near, 0.83); `u are very helpful` (exact, 1.00); `is breakfast included?` (exact, 1.00); `75k ke andar kya hai?` (near, 0.81)

## dev.jsonl vs test

- 1000 examples checked: 150 exact and 17 near matches of a test example -> **removed**; 833 kept.
- e.g. `hey - worst experience ever 🙏` (exact, 1.00); `kya visa on arrival milta hai?` (exact, 1.00); `Is it safe to travel there in monsoon?` (exact, 1.00); `ok bye` (exact, 1.00); `do we need a visa?` (exact, 1.00)

## Package records

- test package ids also in the training catalogue: 0
- test package titles also in the training catalogue: 0

## Pre-training corpus

- documents scanned: 834,802
- documents containing an 8-word sequence from a test example: 135 (synthetic-travel: 135)
- synthetic pre-training lines equal to a test message: 0
- synthetic-travel documents sharing an 8-word sequence with test: 135 -> **removed** before tokenizer training and packing
- most frequent shared 8-word sequences (template phrases, not test answers, if they are generic):
  - `how much does it cost me wife and` (17 docs)
  - `w 1 kid how much does it cost` (11 docs)
  - `looking for a holiday we are 2 adults` (11 docs)
  - `6 nights 7 days holiday plan karna hai` (10 docs)
  - `and 1 kid how much does it cost` (10 docs)
  - `holiday plan karna hai for 4 of us` (9 docs)
  - `2 adult and 1 child need a trip` (8 docs)
  - `wife and 1 kid how much does it` (8 docs)

