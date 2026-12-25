### finetuned_first300

n = 180 Job A, 120 Job B (95% CI in brackets)

| metric | target | all test | held-out phrasing only |
|---|---|---|---|
| Job A valid JSON | 100% | 100.0% [97.9, 100.0] | 100.0% [95.4, 100.0] |
| Job A field: places | >= 85% | 94.4% [90.1, 97.0] | 92.4% [84.4, 96.5] |
| Job A field: not_places | >= 85% | 97.8% [94.4, 99.1] | 94.9% [87.7, 98.0] |
| Job A field: days | >= 85% | 100.0% [97.9, 100.0] | 100.0% [95.4, 100.0] |
| Job A field: party | >= 85% | 98.9% [96.0, 99.7] | 97.5% [91.2, 99.3] |
| Job A field: budget_max | >= 85% | 98.9% [96.0, 99.7] | 98.7% [93.2, 99.8] |
| Job A field: tier | >= 85% | 99.4% [96.9, 99.9] | 98.7% [93.2, 99.8] |
| Job A deliver exactly right | >= 80% | 85.0% [79.1, 89.5] | 78.5% [68.2, 86.1] |
| Job A whole JSON exactly right | - | 78.9% [72.4, 84.2] | 67.1% [56.1, 76.4] |
| Job B answers with a number/name not in records | <= 1% | 0.0% [0.0, 3.1] | 0.0% [0.0, 18.4] |
| Job B citations that are true | >= 95% | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| Job B answers showing a draft package | 0 | 0 | 0 |
| Job B answer correct (gold facts + citation) | - | 45.0% [36.4, 53.9] | 47.1% [26.2, 69.0] |
| Job B says unsure | - | 48.3% [39.6, 57.2] | 23.5% [9.6, 47.3] |
| Job B correct when it does answer | - | 51.6% [39.4, 63.6] | 61.5% [35.5, 82.3] |

ECE Job A: **0.089** (10 bins). Reliability: 0.1-0.2: n=1 conf=0.177 acc=0.0, 0.3-0.4: n=6 conf=0.351 acc=0.167, 0.4-0.5: n=4 conf=0.441 acc=0.5, 0.5-0.6: n=10 conf=0.554 acc=0.7, 0.6-0.7: n=14 conf=0.634 acc=0.214, 0.7-0.8: n=16 conf=0.745 acc=0.625, 0.8-0.9: n=14 conf=0.847 acc=0.786, 0.9-1.0: n=115 conf=0.977 acc=0.939

ECE Job B: **0.488** (10 bins). Reliability: 0.7-0.8: n=5 conf=0.737 acc=0.8, 0.8-0.9: n=10 conf=0.858 acc=0.5, 0.9-1.0: n=105 conf=0.949 acc=0.429
