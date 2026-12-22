# Leak check

Test set: 1000 examples (600 Job A, 400 Job B). Near match = character 4-gram Jaccard >= 0.8.

## train.jsonl vs test

- 5000 examples checked: 720 exact and 62 near matches of a test example -> **removed**; 4218 kept.
- e.g. `hey - do we need a visa?` (near, 0.80); `3 days Havelock package hai kya?` (near, 0.88); `anything within 30,000 per person?` (exact, 1.00); `Which trips are under ₹50,000?` (exact, 1.00); `cool` (exact, 1.00)

## dev.jsonl vs test

- 1000 examples checked: 163 exact and 14 near matches of a test example -> **removed**; 823 kept.
- e.g. `anything within 75,000 per person?` (exact, 1.00); `Is the hotel pet friendly?` (exact, 1.00); `Which trips are under ₹15,000?` (exact, 1.00); `what is the cancellation policy?` (exact, 1.00); `is there a pool?` (exact, 1.00)

## Package records

- test package ids also in the training catalogue: 0
- test package titles also in the training catalogue: 0

## Pre-training corpus

- documents scanned: 120,284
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

