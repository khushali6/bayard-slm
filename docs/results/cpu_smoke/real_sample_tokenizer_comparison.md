# Tokenizer comparison: ours (byte-level BPE, 32k) vs GPT-2 (byte-level BPE, 50k)

## How each one splits the hard strings

| text | ours | GPT-2 |
|---|---|---|
| `₹40,000` | 7: ₹ · 4 · 0 · , · 0 · 0 · 0 | 6: � · � · � · 40 · , · 000 |
| `₹1,20,000 per adult` | 11: ₹ · 1 · , · 2 · 0 · , · 0 · 0 · 0 ·  per ·  adult | 10: � · � · � · 1 · , · 20 · , · 000 ·  per ·  adult |
| `5N 6D` | 5: 5 · N ·   · 6 · D | 4: 5 · N ·  6 · D |
| `5n 6d coorg for 4 of us, no Mysore, cheapest pls` | 17: 5 · n ·   · 6 · d ·  coorg ·  for ·   · 4 ·  of ·  us · , ·  no ·  Mysore · , ·  cheapest ·  pls | 19: 5 · n ·  6 · d ·  co · org ·  for ·  4 ·  of ·  us · , ·  no ·  M · ys · ore · , ·  cheapest ·  pl · s |
| `10000 wala` | 6: 1 · 0 · 0 · 0 · 0 ·  wala | 3: 10000 ·  w · ala |
| `sabse sasta wala package chahiye bhai` | 7: sabse ·  sasta ·  wala ·  package ·  cha · hiye ·  bhai | 13: s · ab · se ·  s · asta ·  w · ala ·  package ·  ch · ahi · ye ·  b · hai |
| `hum 4 log hai, 2 bachhe` | 9: hum ·   · 4 ·  log ·  hai · , ·   · 2 ·  bachhe | 10: hum ·  4 ·  log ·  ha · i · , ·  2 ·  b · ach · he |
| `Goa Escape 5N 6D` | 8: Goa ·  Escape ·   · 5 · N ·   · 6 · D | 7: Go · a ·  Escape ·  5 · N ·  6 · D |
| `kitne ka hai 4 star?` | 7: kitne ·  ka ·  hai ·   · 4 ·  star · ? | 8: kit · ne ·  ka ·  ha · i ·  4 ·  star · ? |
| `Thiruvananthapuram` | 7: Th · ir · u · van · anth · apur · am | 7: Th · iru · van · anth · ap · ur · am |
| `Kanyakumari` | 2: K · anyakumari | 5: K · any · ak · um · ari |
| `Chikmagalur` | 1: Chikmagalur | 5: Ch · ik · mag · al · ur |

## Tokens per 100 characters (lower is better)

| text | chars | ours | GPT-2 | ours / GPT-2 |
|---|---|---|---|---|
| Job A customer messages (test) | 30,319 | 30.8 | 34.1 | 0.90 |
| Job B records (test) | 614,526 | 38.7 | 36.0 | 1.07 |
| fineweb-edu (2,000 docs) | 4,545,915 | 22.2 | 21.6 | 1.03 |
| wikipedia-en (2,000 docs) | 1,203,785 | 22.5 | 21.8 | 1.03 |
| phinc (2,000 docs) | 31,517 | 34.3 | 35.0 | 0.98 |
| indiccorp-v2-en (2,000 docs) | 315,944 | 23.9 | 22.2 | 1.07 |
