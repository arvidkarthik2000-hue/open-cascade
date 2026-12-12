# Lab run 20261212-0532

GPU: 32514 MiB, 46068 MiB

| experiment | median gap | p90 | worst | missed | cut into pauses | other cut-ins | transcript | LLM 1st token | LLM 1st sentence | voice 1st audio | agent e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en-base | **6.95** | 10.91 | 11.12 | 5 | 1/4 | 0 | 0.91 | 0.11 | 0.36 | 5.08 | 6.66 |
| en-fast | **–** | – | – | 20 | 0/4 | 0 | – | – | – | – | – |
| en-tuned | **6.41** | 9.60 | 11.63 | 6 | 1/4 | 0 | 0.56 | 0.11 | 0.29 | 4.37 | 4.42 |
