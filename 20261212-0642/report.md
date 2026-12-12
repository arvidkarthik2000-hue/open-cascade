# Lab run 20261212-0642

GPU: 39515 MiB, 46068 MiB

| experiment | median gap | p90 | worst | missed | cut into pauses | other cut-ins | transcript | LLM 1st token | LLM 1st sentence | voice 1st audio | agent e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hi-base | **2.44** | 3.02 | 3.29 | 0 | 0/4 | 4 | 1.55 | 0.13 | 0.63 | 0.06 | 2.06 |
| hi-fast | **1.54** | 2.32 | 2.98 | 0 | 2/4 | 1 | 0.00 | 0.11 | 0.38 | 0.06 | 1.25 |
| hi-native | **1.58** | 2.37 | 3.08 | 0 | 3/4 | 2 | 0.00 | 0.12 | 0.46 | 0.06 | 1.41 |
| hi-tuned | **1.75** | 2.34 | 3.18 | 0 | 1/4 | 5 | 0.00 | 0.12 | 0.50 | 0.06 | 1.45 |
