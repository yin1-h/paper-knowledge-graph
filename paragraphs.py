"""Paragraph labels: which approach each paragraph serves and which role it plays, judged from the paragraph itself.

The section labels of segments.py stay as they are (role by section type, approaches from abstracts and
introductions); these labels are finer and come from reading the full text. A new paper gets them in its
extraction request (extractor.build_schema(..., approaches=...) adds a "paragraphs" field; the paper text marks
every paragraph [¶n], see pipeline.paper_text(numbered=True)), so they cost no extra LLM request. Papers processed
before get them with label_paper (one request per paper, the knowledge graph is not touched).

PARAGRAPH_LABELS=off in .env turns this off: the extraction request and the paper text are then exactly as before.
Stored in the paragraph_labels table: paper_id -> {"version", "labels": [{"from", "to", "approaches", "roles",
"evidence"}]} (paragraph numbers of structure.py; evidence = one sentence copied from those paragraphs).
"""
import json
import os
import re

import kb
import extractor
from extractor import PAPER_ROLES

VERSION = 1
MAX_RANGES = 120   # label ranges per paper


def enabled() -> bool:
    return os.environ.get("PARAGRAPH_LABELS", "on").strip().lower() != "off"


def init_table():
    with kb._lock, kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS paragraph_labels (paper_id TEXT PRIMARY KEY, json TEXT)")


def schema(approaches: list) -> dict:
    """The "paragraphs" field of the extraction schema (and of label_paper's own request)."""
    names = [a["name"] for a in approaches]
    approach = {"type": "string", "enum": names} if names else {"type": "string"}
    return {"type": "array", "description": "Labels for the paragraphs marked [¶n], as ranges of consecutive "
                                             "paragraphs with the same labels",
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["from", "to", "approaches", "roles", "evidence"],
                      "properties": {
                          "from": {"type": "integer", "description": "first paragraph number n of the range"},
                          "to": {"type": "integer", "description": "last paragraph number n of the range"},
                          "approaches": {"type": "array", "items": approach,
                                         "description": "the approaches these paragraphs serve; empty if none"},
                          "roles": {"type": "array", "items": {"type": "string", "enum": list(PAPER_ROLES)},
                                    "description": "; ".join(f"{k} = {v}" for k, v in PAPER_ROLES.items())},
                          "evidence": {"type": "string", "description": "one sentence copied character-for-character "
                                                                       "from these paragraphs that shows the label; "
                                                                       "empty when roles and approaches are empty"}}}}


def instructions(approaches: list) -> str:
    """The part of the prompt that asks for the paragraph labels."""
    listing = "\n".join(f"  - {a['name']}: {a.get('description') or ''}" for a in approaches) or \
        "  (none defined yet: leave approaches empty)"
    roles = "; ".join(f"{k} = {v}" for k, v in PAPER_ROLES.items())
    return f"""
- In `paragraphs`, label the paragraphs marked [¶n] by what each one says, not by the section it is in (a method described in the introduction is method). Give ranges of consecutive paragraphs with the same labels (from, to = paragraph numbers), at most {MAX_RANGES} ranges, in order. Leave out paragraphs that serve no approach and play no role (affiliations, boilerplate).
  roles: what the paragraph contributes ({roles}); several are allowed. A paragraph that reports this paper's own results, test cases or comparisons with reference data is benchmark; problem is only for the question, phenomenon, limitation or open gap being studied.
  approaches: only names from this list of the project's approaches (algorithm families), the ones the paragraph helps to carry out or to judge:
{listing}
  evidence: one sentence of the range, copied character-for-character, that shows the label."""


def clean(labels, struct) -> list:
    """Model output -> valid ranges: known paragraph numbers, known roles, sorted, overlaps cut."""
    nums = sorted(p["n"] for p in (struct or {}).get("paragraphs", []))
    if not nums:
        return []
    lo, hi = nums[0], nums[-1]
    out = []
    for x in labels or []:
        try:
            a, b = int(x.get("from")), int(x.get("to"))
        except (TypeError, ValueError):
            continue
        a, b = max(lo, min(a, b)), min(hi, max(a, b))
        roles = [r for r in dict.fromkeys(x.get("roles") or []) if r in PAPER_ROLES]
        approaches = [s for s in dict.fromkeys(x.get("approaches") or []) if isinstance(s, str) and s.strip()]
        if a > b or not (roles or approaches):
            continue
        out.append({"from": a, "to": b, "approaches": approaches, "roles": roles,
                    "evidence": (x.get("evidence") or "").strip()})
    out.sort(key=lambda r: (r["from"], r["to"]))
    last = lo - 1
    for r in out:   # an overlapping range starts after the previous one
        r["from"] = max(r["from"], last + 1)
        last = max(last, r["to"])
    return [r for r in out if r["from"] <= r["to"]]


def save(pid, labels, struct, model=""):
    """model: the LLM that made the labels (the extraction model, or the one of label_paper)."""
    labels = clean(labels, struct)
    if not labels:
        return 0
    init_table()
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO paragraph_labels VALUES (?, ?)",
                     (pid, json.dumps({"version": VERSION, "labels": labels, "model": model or extractor.UNKNOWN},
                                          ensure_ascii=False)))
    return len(labels)


def get(pid) -> list:
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT json FROM paragraph_labels WHERE paper_id=?", (pid,)).fetchone()
    return json.loads(row["json"])["labels"] if row else []


def model(pid) -> str:
    """The model that made a paper's paragraph labels ("unknown" for labels stored before models were recorded)."""
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT json FROM paragraph_labels WHERE paper_id=?", (pid,)).fetchone()
    return extractor.model_of(json.loads(row["json"])) if row else extractor.UNKNOWN


def by_paragraph(pid) -> dict:
    """paragraph n -> its label (from get)."""
    out = {}
    for r in get(pid):
        for n in range(r["from"], r["to"] + 1):
            out[n] = r
    return out


def renumber(pid, old, new):
    """After a paper was split again: the label ranges with the paragraph numbers of the new split. Every new paragraph
    takes the label whose evidence sentence it holds, else the one of the old paragraph that holds most of its text."""
    from segments import _norm
    rows = get(pid)
    if not rows:
        return
    words = lambda t: re.findall(r"\w+", (t or "").lower())
    grams = lambda t: {tuple(w[i:i + 4]) for w in [words(t)] for i in range(max(1, len(w) - 3))}
    where = {}
    for p in old["paragraphs"]:
        for g in grams(p.get("text")):
            where.setdefault(g, p["n"])
    label = by_paragraph(pid)
    out = []
    for p in new["paragraphs"]:
        votes = {}
        for g in grams(p.get("text")):
            if g in where:
                votes[where[g]] = votes.get(where[g], 0) + 1
        text = _norm(p.get("text"))
        r = next((x for x in rows if x["evidence"] and _norm(x["evidence"])[:60] in text), None) or \
            (label.get(max(votes, key=votes.get)) if votes else None)
        if not r:
            continue
        if out and out[-1]["of"] is r and out[-1]["to"] == p["n"] - 1:
            out[-1]["to"] = p["n"]
        else:
            out.append({**r, "from": p["n"], "to": p["n"], "of": r})
    save(pid, [{k: v for k, v in r.items() if k != "of"} for r in out], new, model(pid))


def forget(pid):
    init_table()
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM paragraph_labels WHERE paper_id=?", (pid,))


def waiting() -> list:
    """Papers in the knowledge base with a structure but no paragraph labels yet."""
    init_table()
    with kb._connect() as conn:
        return [r[0] for r in conn.execute(
            "SELECT p.id FROM papers p JOIN structure s ON s.paper_id = p.id "
            "WHERE p.id NOT IN (SELECT paper_id FROM paragraph_labels) ORDER BY p.added_at")]


def label_paper(pid, on_status=lambda text: None) -> int:
    """Label a paper processed before (one LLM request with its full text; nothing else changes). Returns the
    number of ranges. Raises extractor.QuotaUsedUp when the quota is used up."""
    import extractor
    import pipeline
    import segments
    struct = kb.get_structure(pid)
    if not struct:
        return 0
    text = pipeline.paper_text(struct, numbered=True)
    if not text:
        return 0
    approaches = segments.approaches()
    paper = kb.get_paper(pid) or {}
    on_status(f"Labelling the paragraphs of {paper.get('title', pid)[:60]} (1 LLM request)...")
    prompt = ("Read the paper's text below. It was taken from the PDF: [Page n] marks where PDF page n begins, ## a "
              "section heading, [¶n] the start of paragraph n. Fill in the schema; do not invent anything."
              + instructions(approaches) + "\n\n=== PAPER ===\n" + text)
    body = {"type": "object", "additionalProperties": False, "required": ["paragraphs"],
            "properties": {"paragraphs": schema(approaches)}}
    out = extractor.complete([{"role": "user", "content": prompt}], "layer", body, timeout_s=600,
                             max_tokens=32000, reasoning="medium", label=paper.get("file_name", ""))
    return save(pid, json.loads(out).get("paragraphs"), struct, extractor.last_model())


def label_all(pids=None, on_status=lambda text: None, stop=lambda: False) -> dict:
    n = {"papers": 0, "ranges": 0}
    for pid in pids or waiting():
        if stop():
            break
        n["ranges"] += label_paper(pid, on_status)
        n["papers"] += 1
    return n
