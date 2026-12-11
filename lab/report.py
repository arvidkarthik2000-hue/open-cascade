"""Summarise lab results (fork, lab/): per experiment, the reply gaps the scripted caller heard (median, p90, worst),
replies missed, times the agent cut into a mid-sentence pause, and the agent's own per-stage medians from its log.
usage: python lab/report.py <results folder> [> report.md]      (a folder of experiment folders)"""
import json, re, statistics, sys
from pathlib import Path

STAGES = ("end_of_turn_delay", "transcription_delay", "llm_node_ttft", "llm_node_ttfs", "tts_node_ttfb", "e2e_latency")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, round(q * (len(v) - 1)))] if v else None


def summarize(folder):
    folder = Path(folder)
    gaps, missed, early_pause, early_other, pauses, hellos = [], 0, 0, 0, 0, []
    for f in sorted(folder.glob("call*.json")):
        call = json.loads(f.read_text())
        if call.get("hello") is not None:
            hellos.append(call["hello"])
        for t in call["turns"]:
            if t["gap"] is None:
                missed += 1
            else:
                gaps.append(t["gap"])
            pauses += t["pause"]
            if t["early"]:
                early_pause += t["pause"]
                early_other += not t["pause"]
    stages = {k: [] for k in STAGES}
    log = folder / "agent.log"
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            for k, v in re.findall(r"(\w+) ([0-9.]+)s", line):
                if k in stages:
                    stages[k].append(float(v))
    out = {"experiment": folder.name, "replies": len(gaps), "missed": missed,
           "gap_median": round(statistics.median(gaps), 3) if gaps else None,
           "gap_p90": pct(gaps, 0.9), "gap_max": max(gaps) if gaps else None,
           "cut_into_pause": f"{early_pause}/{pauses}", "cut_in_other": early_other,
           "hello_median": round(statistics.median(hellos), 2) if hellos else None,
           "stages": {k: round(statistics.median(v), 3) for k, v in stages.items() if v}}
    env = folder / "env.json"
    if env.exists():
        out["env"] = json.loads(env.read_text())
    return out


def table(rows):
    head = ("| experiment | median gap | p90 | worst | missed | cut into pauses | other cut-ins | transcript | "
            "LLM 1st token | LLM 1st sentence | voice 1st audio | agent e2e |\n|" + "---|" * 12)
    lines = [head]
    for r in rows:
        s = r["stages"]
        f = lambda x: "–" if x is None else f"{x:.2f}"
        lines.append(f"| {r['experiment']} | **{f(r['gap_median'])}** | {f(r['gap_p90'])} | {f(r['gap_max'])} | {r['missed']} | "
                     f"{r['cut_into_pause']} | {r['cut_in_other']} | {f(s.get('transcription_delay'))} | "
                     f"{f(s.get('llm_node_ttft'))} | {f(s.get('llm_node_ttfs'))} | {f(s.get('tts_node_ttfb'))} | "
                     f"{f(s.get('e2e_latency'))} |")
    return "\n".join(lines)


def main():
    root = Path(sys.argv[1])
    rows = [summarize(d) for d in sorted(root.iterdir()) if d.is_dir() and any(d.glob("call*.json"))]
    (root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("Reply gap = from the end of the caller's line to the first sound of the answer, as the caller hears it "
          "(seconds). Stage columns are the agent's own medians.\n")
    print(table(rows))


if __name__ == "__main__":
    main()
