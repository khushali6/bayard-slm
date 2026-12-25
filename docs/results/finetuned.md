### finetuned

n = 600 Job A, 400 Job B (95% CI in brackets)

| metric | target | all test | held-out phrasing only |
|---|---|---|---|
| Job A valid JSON | 100% | 100.0% [99.4, 100.0] | 100.0% [98.5, 100.0] |
| Job A field: places | >= 85% | 89.2% [86.4, 91.4] | 81.9% [76.7, 86.1] |
| Job A field: not_places | >= 85% | 94.8% [92.8, 96.3] | 89.8% [85.4, 92.9] |
| Job A field: days | >= 85% | 98.8% [97.6, 99.4] | 99.6% [97.8, 99.9] |
| Job A field: party | >= 85% | 97.3% [95.7, 98.4] | 96.1% [92.9, 97.8] |
| Job A field: budget_max | >= 85% | 98.5% [97.2, 99.2] | 97.2% [94.4, 98.7] |
| Job A field: tier | >= 85% | 99.3% [98.3, 99.7] | 98.4% [96.0, 99.4] |
| Job A deliver exactly right | >= 80% | 87.2% [84.3, 89.6] | 77.6% [72.0, 82.3] |
| Job A whole JSON exactly right | - | 72.5% [68.8, 75.9] | 53.5% [47.4, 59.6] |
| Job B answers with a number/name not in records | <= 1% | 0.0% [0.0, 1.0] | 0.0% [0.0, 5.8] |
| Job B citations that are true | >= 95% | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Job B answers showing a draft package | 0 | 0 | 0 |
| Job B answer correct (gold facts + citation) | - | 38.2% [33.6, 43.1] | 37.1% [26.2, 49.5] |
| Job B says unsure | - | 51.5% [46.6, 56.4] | 38.7% [27.6, 51.2] |
| Job B correct when it does answer | - | 43.3% [36.5, 50.3] | 60.5% [44.7, 74.4] |

ECE Job A: **0.102** (10 bins). Reliability: 0.0-0.1: n=3 conf=0.068 acc=0.0, 0.1-0.2: n=5 conf=0.181 acc=0.0, 0.2-0.3: n=13 conf=0.265 acc=0.077, 0.3-0.4: n=26 conf=0.351 acc=0.154, 0.4-0.5: n=24 conf=0.459 acc=0.458, 0.5-0.6: n=45 conf=0.546 acc=0.422, 0.6-0.7: n=37 conf=0.641 acc=0.351, 0.7-0.8: n=38 conf=0.748 acc=0.632, 0.8-0.9: n=52 conf=0.857 acc=0.577, 0.9-1.0: n=357 conf=0.981 acc=0.933

ECE Job B: **0.555** (10 bins). Reliability: 0.7-0.8: n=11 conf=0.747 acc=0.545, 0.8-0.9: n=34 conf=0.866 acc=0.471, 0.9-1.0: n=355 conf=0.95 acc=0.369
