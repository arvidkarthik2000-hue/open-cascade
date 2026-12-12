"""What the agent heard and which language it answered in, per experiment (fork, lab/).

  heard CER   character error rate of what the agent's recognizer heard against the script's text, all lines of a call
              joined, spaces and punctuation left out. English words the recognizer writes in the Indian script (कजन
              for cousin) count as errors here though they are right, so read it beside the examples.
  in-language share of the agent's lines written mostly in the call language's script (Latin for English); lines
              of only a word or two count too.

usage: python lab/quality.py <run folder> [--examples 3]"""
import argparse, json, re, statistics, unicodedata
from pathlib import Path

SCRIPTS = {"ta": "TAMIL", "hi": "DEVANAGARI", "mr": "DEVANAGARI", "te": "TELUGU", "kn": "KANNADA", "ml": "MALAYALAM",
           "bn": "BENGALI", "gu": "GUJARATI", "pa": "GURMUKHI", "or": "ORIYA", "en": "LATIN"}


def letters(text):
    return [c for c in text if unicodedata.category(c)[0] in "LM"]


def script_of(c):
    name = unicodedata.name(c, "")
    return next((s for s in set(SCRIPTS.values()) if name.startswith(s)), "OTHER")


def norm(text):
    return "".join(letters(unicodedata.normalize("NFC", text.lower())))


def cer(ref, hyp):
    """Levenshtein distance / len(ref), on characters"""
    prev = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        cur = [i]
        for j, b in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def lines_of(call, who):
    out = []
    for _, w, text in call["transcript"]:
        if w == who and (not out or out[-1] != text):
            out.append(text)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--examples", type=int, default=3)
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    rows = []
    for folder in sorted(d for d in Path(a.run).iterdir() if d.is_dir() and (d / "call1.json").exists()):
        env = json.loads((folder / "env.json").read_text()) if (folder / "env.json").exists() else {}
        code = (env.get("LAB_SCRIPT") or (env.get("LANGUAGE") or "en").split("-")[0] or "en")
        if env.get("LAB_SCRIPT") is None and not env.get("LANGUAGE"):
            code = "en"
        script = json.loads((root / "scripts" / f"{code}.json").read_text())
        ref = norm(" ".join(line["text"] for line in script["lines"]))
        want = SCRIPTS.get(code, "LATIN")
        cers, inlang, total, examples = [], 0, 0, []
        for f in sorted(folder.glob("call*.json")):
            call = json.loads(f.read_text())
            heard = lines_of(call, "caller")
            cers.append(cer(ref, norm(" ".join(heard))))
            for line in lines_of(call, "agent"):
                ls = letters(line)
                if not ls:
                    continue
                total += 1
                inlang += sum(script_of(c) == want for c in ls) >= 0.6 * len(ls)
            if f.name == "call1.json":
                examples = list(zip((l["text"] for l in script["lines"]), heard))[:a.examples]
        rows.append({"experiment": folder.name, "language": code, "heard_cer": round(statistics.median(cers), 3),
                     "in_language": f"{inlang}/{total}", "examples": examples})
    for r in rows:
        print(f"{r['experiment']:<16} {r['language']}  heard CER {r['heard_cer']:.2f}  in-language {r['in_language']}")
        for said, heard in r["examples"]:
            print(f"    said:  {said}\n    heard: {heard}")
    (Path(a.run) / "quality.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
