### finetuned

n = 600 Job A, 400 Job B (95% CI in brackets)

| metric | target | all test | held-out phrasing only |
|---|---|---|---|
| Job A valid JSON | 100% | 100.0% [99.4, 100.0] | 100.0% [98.5, 100.0] |
| Job A field: places | >= 85% | 92.0% [89.6, 93.9] | 85.8% [81.0, 89.6] |
| Job A field: not_places | >= 85% | 95.3% [93.3, 96.8] | 90.9% [86.8, 93.9] |
| Job A field: days | >= 85% | 98.7% [97.4, 99.3] | 99.2% [97.2, 99.8] |
| Job A field: party | >= 85% | 97.3% [95.7, 98.4] | 96.1% [92.9, 97.8] |
| Job A field: budget_max | >= 85% | 98.5% [97.2, 99.2] | 97.2% [94.4, 98.7] |
| Job A field: tier | >= 85% | 99.3% [98.3, 99.7] | 98.4% [96.0, 99.4] |
| Job A deliver exactly right | >= 80% | 87.2% [84.3, 89.6] | 77.6% [72.0, 82.3] |
| Job A whole JSON exactly right | - | 75.2% [71.6, 78.5] | 57.1% [50.9, 63.0] |
| Job B answers with a number/name not in records | <= 1% | 0.0% [0.0, 1.0] | 0.0% [0.0, 5.8] |
| Job B citations that are true | >= 95% | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Job B answers showing a draft package | 0 | 0 | 0 |
| Job B answer correct (gold facts + citation) | - | 38.2% [33.6, 43.1] | 37.1% [26.2, 49.5] |
| Job B says unsure | - | 51.5% [46.6, 56.4] | 38.7% [27.6, 51.2] |
| Job B correct when it does answer | - | 43.3% [36.5, 50.3] | 60.5% [44.7, 74.4] |

ECE Job A: **0.098** (10 bins). Reliability: 0.1-0.2: n=3 conf=0.187 acc=0.0, 0.2-0.3: n=13 conf=0.263 acc=0.077, 0.3-0.4: n=19 conf=0.353 acc=0.211, 0.4-0.5: n=20 conf=0.456 acc=0.5, 0.5-0.6: n=40 conf=0.548 acc=0.5, 0.6-0.7: n=44 conf=0.642 acc=0.273, 0.7-0.8: n=34 conf=0.748 acc=0.618, 0.8-0.9: n=51 conf=0.855 acc=0.608, 0.9-1.0: n=376 conf=0.981 acc=0.936

ECE Job B: **0.555** (10 bins). Reliability: 0.7-0.8: n=11 conf=0.747 acc=0.545, 0.8-0.9: n=34 conf=0.866 acc=0.471, 0.9-1.0: n=355 conf=0.95 acc=0.369
