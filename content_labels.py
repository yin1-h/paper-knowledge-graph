"""content_labels: what each paragraph is about (problem, steps, parameters, results, ...), judged by reading its text
only. Default way: Claude reads the numbered paragraphs in a Claude Code session and gives the labels back; that
costs no API key and no quota of the LLM the program uses. No page images are needed: where a paragraph begins and
ends is decided before (GROBID + layoutsplit.py).

    python content_labels.py list                      papers that wait for labels (current project)
    python content_labels.py show <paper>              the rules and the numbered paragraphs of one paper
    python content_labels.py save <paper> <file>       check and store the labels ("from-to: class,class" per line)
    options: --project NAME, --db FILE (a copy of a knowledge base), --model NAME (who labelled; default claude-code)

LABEL_MODEL in .env (e.g. anthropic/<model>, needs that provider's key) lets the program ask that model by itself.
Empty (default): the paper waits for Claude Code, and its atoms (atoms.py) are made after the labels.
CONTENT_LABELS=off turns all of this off.

Used by steptrace.describing_sentences: among the sentences that share words with a method step, those in "steps"
and "param" paragraphs come earlier. Nothing is excluded.

These labels are not the ones of paragraphs.py (which approach and role a paragraph serves; made with the extraction).
Stored in content_labels: paper_id -> {"version", "labels": {paragraph n: [classes]}, "model", "text"}; "text" is a
fingerprint of the paragraphs: when a paper is split again, labels of the old split are not used any more.
"""
import argparse
import hashlib
import json
import os
import re
import sys

import kb

VERSION = 1
BY_HAND = "claude-code"
CLASSES = ("problem", "related", "theory", "steps", "param", "data", "split", "metric", "result", "limit", "concl",
           "none")
METHOD_FIRST = {"steps", "param"}   # RED, own choice: the classes that describe how a method is carried out
RRF_K = 60   # rank fusion constant of Cormack et al. 2009 (Reciprocal Rank Fusion, SIGIR)

RULES = """Label every numbered paragraph with one or more classes. Judge only what the paragraph itself says, not
the title of its section. Give a class only when at least one full sentence of the paragraph does this; a word in
passing is not enough. Most paragraphs have one or two classes.

class     give it when a sentence ...                        example
problem   says what is unknown, hard or wanted               "Finding transition states is still expensive."
related   says what other works did                          "Smith et al. used a string of images [4]."
theory    explains or defines a concept or model             "The free energy is a sum of three terms."
steps     says what is done or computed in the method        "The string is grown until both ends meet."
          (also an equation the method evaluates)
param     gives a setting or value that was used             "The time step was 0.5 fs."
data      names the data or test systems                     "The set holds 105 reactions."
split     says how data are divided (train / dev / test)     "10 % were held out for testing."
metric    says how quality is measured                       "We report the mean absolute deviation."
result    gives a finding, number or comparison              "The error fell to 2 kcal/mol."
limit     names a weakness or future work                    "The method fails for open shells."
concl     sums the paper up                                  "In summary, we have shown ..."
none      none of these (outline, thanks, footnote, broken text)   use alone

Not to be mixed up:
  steps / theory   steps = one could write code for it; theory = one understands it, but nothing is carried out yet
  steps / related  what ANOTHER work did is related; steps only when this paper uses it that way
  param / result   param = chosen before the run; result = came out of it
  data / result    data = what was tested on; result = how it went

Answer with lines "from-to: class,class" or "n: class", in order, every number exactly once, nothing else."""
# Sources: classes from DEO / DoCO (problem, related, theory, steps, result, limit, concl), ML-Schema (param, data,
# metric) and CoreSC. RED, no source: "split" as a class, and the wording, examples and borderline rules above.


def enabled() -> bool:
    return os.environ.get("CONTENT_LABELS", "on").strip().lower() != "off"


def model() -> str:
    """The model that labels by itself (LABEL_MODEL), or "" = Claude Code does it."""
    return os.environ.get("LABEL_MODEL", "").strip()


def init_table():
    with kb._lock, kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS content_labels (paper_id TEXT PRIMARY KEY, json TEXT)")


def _fingerprint(struct) -> str:
    text = "\n".join(f"{p['n']} {p.get('text') or ''}" for p in struct["paragraphs"] if p["kind"] == "paragraph")
    return hashlib.sha1(text.encode()).hexdigest()


def numbered(struct) -> dict:
    """The paragraphs to label: n -> text (body text; no references, front matter or captions)."""
    import steptrace
    out = {}
    for p in struct.get("paragraphs", []):
        if p["kind"] != "paragraph" or p["section"] is None or p["section"] >= len(struct["sections"]):
            continue
        if set(struct["sections"][p["section"]].get("roles") or []) & steptrace.NOT_BODY:
            continue
        if (p.get("text") or "").strip():
            out[p["n"]] = p["text"].strip()
    return out


def text_of(struct) -> str:
    """The paper as the labelling model reads it: "## section" and "[n] paragraph"."""
    todo, out, section = numbered(struct), [], None
    for p in struct["paragraphs"]:
        if p["n"] not in todo or p["kind"] != "paragraph":
            continue
        if p["section"] != section:
            section = p["section"]
            s = struct["sections"][section]
            out.append(f"## {(s.get('number', '') + ' ' + s.get('title', '')).strip()}")
        out.append(f"[{p['n']}] {todo[p['n']]}")
    return "\n".join(out)


def parse(answer, struct) -> dict:
    """The labelling answer -> {n: [classes]}. ValueError says what is wrong (unknown class, number missing or twice)."""
    todo, out, wrong = numbered(struct), {}, []
    for line in answer.splitlines():
        line = line.strip().strip("`")
        if not line:
            continue
        m = re.fullmatch(r"(\d+)(?:\s*[-–]\s*(\d+))?\s*:\s*([a-z ,]+)", line)
        if not m:
            wrong.append(f"not a label line: {line[:60]}")
            continue
        classes = [c.strip() for c in m.group(3).split(",") if c.strip()]
        bad = [c for c in classes if c not in CLASSES]
        if bad or not classes or ("none" in classes and len(classes) > 1):
            wrong.append(f"classes of '{line[:60]}'")
            continue
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        inside = [n for n in todo if a <= n <= b]   # a range may run over captions, which have no label
        if not inside or a > b:
            wrong.append(f"no paragraph in '{line[:60]}'")
        for n in inside:
            if n in out:
                wrong.append(f"[{n}] labelled twice")
            out[n] = list(dict.fromkeys(classes))
    missing = sorted(set(todo) - set(out))
    if missing:
        wrong.append(f"no label for {missing[:20]}")
    if wrong:
        raise ValueError("; ".join(wrong[:10]))
    return out


def save(pid, answer, by=BY_HAND) -> int:
    struct = kb.get_structure(pid)
    labels = parse(answer, struct)
    init_table()
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO content_labels VALUES (?,?)", (pid, json.dumps(
            {"version": VERSION, "labels": labels, "model": by, "text": _fingerprint(struct)})))
    return len(labels)


def get(pid, struct=None) -> dict:
    """{n: [classes]}; {} when the paper has none, or was split again since."""
    if not enabled():
        return {}
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT json FROM content_labels WHERE paper_id=?", (pid,)).fetchone()
    if not row:
        return {}
    d = json.loads(row[0])
    struct = struct or kb.get_structure(pid) or {"paragraphs": []}
    return {int(n): c for n, c in d["labels"].items()} if d["text"] == _fingerprint(struct) else {}


def needed(pid) -> bool:
    """Whether a paper waits for its labels: split the default way (GROBID) and not labelled. Papers read by the
    rules only because GROBID was not running are split again later, so they are not labelled before that."""
    if not enabled():
        return False
    struct = kb.get_structure(pid)
    return bool(struct) and struct.get("parser") == "grobid" and bool(numbered(struct)) and not get(pid, struct)


def waiting() -> list:
    return [p for p in kb.list_papers() if needed(p["id"])]


def label_paper(pid, on_status=lambda text: None) -> bool:
    """Ask LABEL_MODEL for the labels (one request). False when it is empty: Claude Code labels the paper."""
    name = model()
    if not name:
        return False
    import extractor
    paper = kb.get_paper(pid)
    on_status(f"Labelling the paragraphs of {paper['title'][:60]} (1 LLM request)")
    ask = RULES + "\n\n=== PAPER ===\n" + text_of(kb.get_structure(pid))
    messages = [{"role": "user", "content": ask}]
    for attempt in (1, 2):
        answer = extractor.complete(messages, "label", timeout_s=600, label=f"labels {paper['title'][:60]}")
        try:
            save(pid, answer, extractor.last_model())
            return True
        except ValueError as e:
            if attempt == 2:
                raise
            messages += [{"role": "assistant", "content": answer},
                         {"role": "user", "content": f"Not accepted: {e}. Give the complete corrected list."}]


def prefer_method(pid, struct, found) -> list:
    """Sentences found for a step (best word overlap first) in a new order: reciprocal rank fusion of that order and
    of the order "method paragraphs first". Unchanged when the paper has no labels."""
    labels = get(pid, struct)
    if not labels:
        return found
    order = sorted(range(len(found)), key=lambda j: (not METHOD_FIRST & set(labels.get(found[j]["para"], [])), j))
    second = {j: r for r, j in enumerate(order, 1)}
    return [found[j] for j in sorted(range(len(found)), key=lambda j: -(1 / (RRF_K + j + 1) + 1 / (RRF_K + second[j])))]


def _find(name) -> dict:
    hits = [p for p in kb.list_papers() if p["id"] == name] or \
        [p for p in kb.list_papers() if name.lower() in p["title"].lower()]
    if len(hits) != 1:
        sys.exit(f"{len(hits)} papers match {name!r}" + "".join(f"\n  {p['title']}" for p in hits[:10]))
    return hits[0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description="Content labels of paragraphs, made by Claude Code")
    a.add_argument("what", choices=["list", "show", "save"])
    a.add_argument("paper", nargs="?")
    a.add_argument("file", nargs="?")
    a.add_argument("--project", default="")
    a.add_argument("--db", default="")
    a.add_argument("--model", default=BY_HAND)
    a = a.parse_args()
    if a.db:
        kb.DB_PATH = a.db
    else:
        import projects
        reg = projects._load()
        name = (a.project or reg.get("current") or "").lower()
        p = next((p for p in reg["projects"] if p["name"].lower() == name), None)
        if not p:
            sys.exit(f"No project {name!r}")
        kb.DB_PATH = str(projects.db_of(p["folder"]))
    if not os.path.exists(kb.DB_PATH):
        sys.exit(f"No knowledge base at {kb.DB_PATH}")
    if a.what == "list":
        for p in waiting():
            print(p["id"], "|", p["title"])
        return
    if not a.paper or (a.what == "save" and not a.file):
        sys.exit("Name the paper" + (" and the file with the labels" if a.what == "save" else ""))
    p = _find(a.paper)
    if a.what == "show":
        print(RULES + "\n\n=== PAPER ===\n" + text_of(kb.get_structure(p["id"])))
        return
    try:
        with open(a.file, encoding="utf-8") as f:
            print(f"Stored: {save(p['id'], f.read(), a.model)} paragraphs of {p['title']}")
    except ValueError as e:
        sys.exit(f"Not stored: {e}")


if __name__ == "__main__":
    main()
