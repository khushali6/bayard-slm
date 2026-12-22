# Leak check

Test set: 1000 examples (600 Job A, 400 Job B). Near match = character 4-gram Jaccard >= 0.8.

## train.jsonl vs test

- 10000 examples checked: 1468 exact and 135 near matches of a test example -> **removed**; 8397 kept.
- e.g. `is breakfast included pls` (exact, 1.00); `are pets allowed?` (exact, 1.00); `what is the cancellation policy?` (exact, 1.00); `budget 50k, options?` (exact, 1.00); `wifi milega 🙏` (exact, 1.00)

## dev.jsonl vs test

- 1000 examples checked: 161 exact and 12 near matches of a test example -> **removed**; 827 kept.
- e.g. `CAN WE GET VEG FOOD?` (exact, 1.00); `anything within 40,000 per person?` (exact, 1.00); `Is the hotel pet friendly?` (exact, 1.00); `PAYMENT DEDUCTED BUT NO BOOKING!` (exact, 1.00); `anything within 30,000 per person?` (exact, 1.00)

## Package records

- test package ids also in the training catalogue: 0
- test package titles also in the training catalogue: 0

## Pre-training corpus

- documents scanned: 3,000
- documents containing an 8-word sequence from a test example: 2
- synthetic pre-training lines equal to a test message: 0

