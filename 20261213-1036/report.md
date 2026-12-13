# Run 20261213-1036: IndicConformer against Whisper, Tamil and Hindi

One A40 48 GB (Vast offer 56026381), everything local: Gemma-4-31B-Persona-Voice W4A16 on vLLM, Maya 2 Native voices, and the recognizer named in each row (wh = Whisper large-v3 turbo, ic = IndicConformer 600M RNNT, ctc = IndicConformer CTC). The caller audio is the same as run 20261212-0642 (Maya, seed 7). 2 calls of 10 lines per row. No GitHub token on the machine: the results came back through its container log (lab/dump.py, lab/undump.py).

| experiment | median gap | p90 | worst | missed | cut into pauses | other cut-ins | transcript | LLM 1st token | LLM 1st sentence | voice 1st audio | agent e2e |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hi-wh-base | **2.69** | 3.03 | 3.44 | 2 | 0/4 | 2 | 1.48 | 0.13 | 0.56 | 0.06 | 2.27 |
| hi-ic-base | **1.77** | 2.11 | 2.86 | 0 | 0/4 | 2 | 0.87 | 0.13 | 0.61 | 0.06 | 1.47 |
| hi-ctc-base | **1.51** | 1.87 | 2.08 | 0 | 0/4 | 3 | 0.81 | 0.12 | 0.45 | 0.06 | 1.17 |
| hi-ic-tuned | **1.35** | 1.64 | 3.39 | 1 | 0/4 | 2 | 0.55 | 0.12 | 0.28 | 0.06 | 0.95 |
| hi-ctc-tuned | **1.60** | 2.21 | 3.51 | 0 | 0/4 | 0 | 0.58 | 0.12 | 0.49 | 0.06 | 1.15 |
| ta-wh-fast | **2.05** | 2.57 | 3.06 | 0 | 1/4 | 3 | 0.00 | 0.12 | 0.43 | 0.06 | 1.36 |
| ta-ic-base | **1.72** | 2.03 | 2.39 | 0 | 0/4 | 1 | 0.83 | 0.13 | 0.48 | 0.06 | 1.29 |
| ta-ic-fast | **1.41** | 1.74 | 2.08 | 0 | 2/4 | 0 | 0.51 | 0.12 | 0.30 | 0.06 | 0.98 |
| ta-ctc-fast | **1.48** | 1.88 | 2.16 | 0 | 0/4 | 0 | 0.49 | 0.12 | 0.39 | 0.06 | 1.03 |
