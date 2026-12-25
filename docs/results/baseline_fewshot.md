### baseline_fewshot

n = 180 Job A, 120 Job B (95% CI in brackets)

| metric | target | all test | held-out phrasing only |
|---|---|---|---|
| Job A valid JSON | 100% | 100.0% [97.9, 100.0] | 100.0% [95.4, 100.0] |
| Job A field: places | >= 85% | 17.2% [12.4, 23.4] | 6.3% [2.7, 14.0] |
| Job A field: not_places | >= 85% | 52.2% [45.0, 59.4] | 38.0% [28.1, 49.0] |
| Job A field: days | >= 85% | 2.2% [0.9, 5.6] | 2.5% [0.7, 8.8] |
| Job A field: party | >= 85% | 52.2% [45.0, 59.4] | 40.5% [30.4, 51.5] |
| Job A field: budget_max | >= 85% | 0.0% [0.0, 2.1] | 0.0% [0.0, 4.6] |
| Job A field: tier | >= 85% | 10.0% [6.4, 15.3] | 13.9% [8.0, 23.2] |
| Job A deliver exactly right | >= 80% | 0.0% [0.0, 2.1] | 0.0% [0.0, 4.6] |
| Job A whole JSON exactly right | - | 0.0% [0.0, 2.1] | 0.0% [0.0, 4.6] |
| Job B answers with a number/name not in records | <= 1% | 0.0% [0.0, 3.1] | 0.0% [0.0, 18.4] |
| Job B citations that are true | >= 95% | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Job B answers showing a draft package | 0 | 0 | 0 |
| Job B answer correct (gold facts + citation) | - | 10.0% [5.8, 16.7] | 0.0% [0.0, 18.4] |
| Job B says unsure | - | 86.7% [79.4, 91.6] | 94.1% [73.0, 99.0] |
| Job B correct when it does answer | - | 0.0% [0.0, 19.4] | 0.0% [0.0, 79.3] |

ECE Job A: **0.003** (10 bins). Reliability: 0.0-0.1: n=180 conf=0.003 acc=0.0

ECE Job B: **0.640** (10 bins). Reliability: 0.1-0.2: n=2 conf=0.167 acc=0.0, 0.2-0.3: n=2 conf=0.273 acc=0.0, 0.3-0.4: n=3 conf=0.378 acc=0.0, 0.4-0.5: n=1 conf=0.45 acc=0.0, 0.5-0.6: n=9 conf=0.553 acc=0.333, 0.6-0.7: n=18 conf=0.657 acc=0.111, 0.7-0.8: n=44 conf=0.745 acc=0.023, 0.8-0.9: n=12 conf=0.868 acc=0.167, 0.9-1.0: n=29 conf=0.91 acc=0.138
