# The lab: test calls that time every reply

A scripted caller (`caller.py`) joins a call exactly as the page does, speaks recorded lines (some with a pause in
the middle, to catch an agent that cuts in), and times each reply where a caller would hear it. That gap runs from
the caller line's last sound to the answer's first sound. It also records the call and keeps what the agent heard
and said.

| file | what |
|---|---|
| `caller.py` | the scripted caller |
| `scripts/*.json` | ten-line calls in English, Tamil and Hindi |
| `make_audio.py` | speaks a script's lines with a voice server (Maya 2 Native, a male voice) |
| `plan.json` | the experiments: stacks and settings |
| `plan-followup.json` | the second run of 12 Dec 2026: Hindi and Tamil after the language fix, English on Maya |
| `plan-indicconformer.json` | Tamil and Hindi on IndicConformer (RNNT, then CTC), and on Whisper on the same machine to compare |
| `quality.py` | what the agent heard against the script, and which language it answered in |
| `orchestrate.py` | runs the plan unattended on a GPU machine and pushes results to the `lab-results` branch |
| `vast.py` | rents a Vast.ai GPU for it, shows the cost, destroys it |
| `report.py` | the results table |
| `fakes.py` | stand-in model servers, to check the lab with no GPU |
| `dump.py`, `undump.py` | a second way out for results: finished experiments into the machine's container log (Vast's API serves it), and back into files |

On your own machine, with the stack running (`./up.sh`): make the audio with `make_audio.py`, then
`python lab/caller.py --script lab/scripts/ta.json --audio <folder> --calls 3 --out results/mine`, then
`python lab/report.py results`.

Without `GH_PAT` the machine pushes nothing: each finished experiment goes into its container log, which
`lab/undump.py` turns back into files. More experiments while a run waits: add `{"id", "group", "env"}` items to `<run>/queue.json` on the `lab-results`
branch; the machine pulls the code branch first. The group decides the servers. Two settings in `env` are for the
lab, not the agent: `LAB_SCRIPT` (another script than the group's, as `en`) and `LAB_SIDECAR_STT_PORT` (the English
recognizer on that port next to the group's servers, for English calls on Maya's voice server).
