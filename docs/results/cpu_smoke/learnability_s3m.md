### learnability_s3m

n = 246 Job A, 154 Job B (95% CI in brackets)

| metric | target | all test | held-out phrasing only |
|---|---|---|---|
| Job A valid JSON | 100% | 100.0% [98.5, 100.0] | 100.0% [96.9, 100.0] |
| Job A field: places | >= 85% | 22.0% [17.2, 27.5] | 5.0% [2.3, 10.6] |
| Job A field: not_places | >= 85% | 81.3% [76.0, 85.7] | 76.5% [68.1, 83.2] |
| Job A field: days | >= 85% | 63.4% [57.2, 69.2] | 49.6% [40.8, 58.4] |
| Job A field: party | >= 85% | 40.7% [34.7, 46.9] | 26.1% [19.0, 34.6] |
| Job A field: budget_max | >= 85% | 74.0% [68.2, 79.1] | 63.9% [54.9, 71.9] |
| Job A field: tier | >= 85% | 79.7% [74.2, 84.2] | 68.1% [59.2, 75.8] |
| Job A deliver exactly right | >= 80% | 34.6% [28.9, 40.7] | 31.9% [24.2, 40.8] |
| Job A whole JSON exactly right | - | 5.7% [3.4, 9.3] | 0.0% [0.0, 3.1] |
| Job B answers with a number/name not in records | <= 1% | 0.0% [0.0, 2.4] | 0.0% [0.0, 16.1] |
| Job B citations that are true | >= 95% | n/a (none to measure) | n/a (none to measure) |
| Job B answers showing a draft package | 0 | 0 | 0 |
| Job B answer correct (gold facts + citation) | - | 12.3% [8.0, 18.5] | 0.0% [0.0, 16.1] |
| Job B says unsure | - | 69.5% [61.8, 76.2] | 50.0% [29.9, 70.1] |
| Job B correct when it does answer | - | 0.0% [0.0, 7.6] | 0.0% [0.0, 27.8] |

ECE Job A: **0.015** (10 bins). Reliability: 0.0-0.1: n=204 conf=0.004 acc=0.01, 0.1-0.2: n=9 conf=0.162 acc=0.222, 0.2-0.3: n=29 conf=0.253 acc=0.31, 0.3-0.4: n=4 conf=0.329 acc=0.25

ECE Job B: **0.507** (10 bins). Reliability: 0.4-0.5: n=8 conf=0.456 acc=0.5, 0.5-0.6: n=57 conf=0.568 acc=0.123, 0.6-0.7: n=56 conf=0.647 acc=0.143, 0.7-0.8: n=28 conf=0.711 acc=0.0, 0.8-0.9: n=5 conf=0.831 acc=0.0
