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
| `orchestrate.py` | runs the plan unattended on a GPU machine and pushes results to the `lab-results` branch |
| `vast.py` | rents a Vast.ai GPU for it, shows the cost, destroys it |
| `report.py` | the results table |
| `fakes.py` | stand-in model servers, to check the lab with no GPU |

On your own machine, with the stack running (`./up.sh`): make the audio with `make_audio.py`, then
`python lab/caller.py --script lab/scripts/ta.json --audio <folder> --calls 3 --out results/mine`, then
`python lab/report.py results`.
