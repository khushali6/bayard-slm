# Tokenizer comparison: ours (byte-level BPE, 32k) vs GPT-2 (byte-level BPE, 50k)

## How each one splits the hard strings

| text | ours | GPT-2 |
|---|---|---|
| `₹40,000` | 7: ₹ · 4 · 0 · , · 0 · 0 · 0 | 6: � · � · � · 40 · , · 000 |
| `₹1,20,000 per adult` | 11: ₹ · 1 · , · 2 · 0 · , · 0 · 0 · 0 ·  per ·  adult | 10: � · � · � · 1 · , · 20 · , · 000 ·  per ·  adult |
| `5N 6D` | 5: 5 · N ·   · 6 · D | 4: 5 · N ·  6 · D |
| `5n 6d coorg for 4 of us, no Mysore, cheapest pls` | 17: 5 · n ·   · 6 · d ·  coorg ·  for ·   · 4 ·  of ·  us · , ·  no ·  Mysore · , ·  cheapest ·  pls | 19: 5 · n ·  6 · d ·  co · org ·  for ·  4 ·  of ·  us · , ·  no ·  M · ys · ore · , ·  cheapest ·  pl · s |
| `10000 wala` | 6: 1 · 0 · 0 · 0 · 0 ·  wala | 3: 10000 ·  w · ala |
| `sabse sasta wala package chahiye bhai` | 6: sabse ·  sasta ·  wala ·  package ·  chahiye ·  bhai | 13: s · ab · se ·  s · asta ·  w · ala ·  package ·  ch · ahi · ye ·  b · hai |
| `hum 4 log hai, 2 bachhe` | 9: hum ·   · 4 ·  log ·  hai · , ·   · 2 ·  bachhe | 10: hum ·  4 ·  log ·  ha · i · , ·  2 ·  b · ach · he |
| `Goa Escape 5N 6D` | 8: Goa ·  Escape ·   · 5 · N ·   · 6 · D | 7: Go · a ·  Escape ·  5 · N ·  6 · D |
| `kitne ka hai 4 star?` | 7: kitne ·  ka ·  hai ·   · 4 ·  star · ? | 8: kit · ne ·  ka ·  ha · i ·  4 ·  star · ? |
| `Thiruvananthapuram` | 6: Th · ir · u · van · anth · apuram | 7: Th · iru · van · anth · ap · ur · am |
| `Kanyakumari` | 2: K · anyakumari | 5: K · any · ak · um · ari |
| `Chikmagalur` | 1: Chikmagalur | 5: Ch · ik · mag · al · ur |

## Tokens per 100 characters (lower is better)

| text | chars | ours | GPT-2 | ours / GPT-2 |
|---|---|---|---|---|
| Job A customer messages (test) | 30,319 | 31.9 | 34.1 | 0.94 |
| Job B records (test) | 597,906 | 37.6 | 36.0 | 1.04 |
| fineweb-edu (2,000 docs) | 9,949,263 | 22.7 | 21.7 | 1.05 |
| wikipedia-en (2,000 docs) | 43,935,805 | 24.0 | 22.4 | 1.07 |
| phinc (2,000 docs) | 293,949 | 33.9 | 34.3 | 0.99 |
| indiccorp-v2-en (2,000 docs) | 5,641,190 | 23.7 | 22.3 | 1.06 |
