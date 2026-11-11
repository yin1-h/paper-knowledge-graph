"""Pilot (experiment record, not part of the pipeline): role-based concept extraction over the segment layer,
compared with the current whole-paper extraction.

Result (6 CO2-capture papers, segment layer version 2 with sections split into parts by content): 129 entities
against 61, 92 % with an exact paragraph, but 3.5 requests per paper and 89 % of the text sent - no saving, because
the roles of a paper together cover most of it. The segment layer was therefore reduced to the section level
(version 3: titles, abstracts, introductions and section names only); content is left to the whole-paper
extraction. With version 3 the script still runs (one unit per section) for comparison.

For each paper with a labelled segment layer (segments.py), and for each of its roles, the LLM reads only the
parts that serve that role (plus Abstract / Conclusion) with a schema of the entity types of that role, and gives
every entity the paragraph it comes from and a verbatim quote. Compared with the entities the current extraction
(whole PDF, one request) stored for the same paper:

  - entities found by both / only by role-based extraction / only by the current extraction (by normalised name)
  - share of role-based entities whose quote is found in the given paragraph (an exact position)
  - LLM requests, characters sent, time

Writes a JSON result and a Markdown list for checking the "only" entities by hand (precision).

    python benchmarks/role_extraction_pilot.py <knowledge_base.db> [--papers 5] [--out folder]

Run it on a COPY of a knowledge base: it only reads, but the copy keeps the real one safe from accidents.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")
import kb  # noqa: E402
import segments  # noqa: E402
from extractor import ENTITY_TYPES, generate_text  # noqa: E402

ROLE_TYPES = {   # entity types a role is about (the predefined classes; background types are the ontology ones)
    "problem": ["task", "material", "condition", "result", "concept"],
    "theory": ["theory", "concept", "material", "result"],
    "method": ["method", "material", "condition", "dataset", "metric"],
    "benchmark": ["dataset", "metric", "result", "task"],
    "review": ["task", "theory", "method", "material", "concept"],
}
TYPE_TEXT = {"method": "method, model, technique or workflow, e.g. DFT, in-situ DRIFTS, accelerated aging test",
             **ENTITY_TYPES}


def norm(name):
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def current_entities(pid):
    """Entities the current extraction stored for this paper: the ends of the relations it states."""
    with kb._connect() as conn:
        rows = conn.execute("SELECT n.id, n.type, n.label FROM nodes n WHERE n.id IN ("
                            "SELECT source FROM edges WHERE paper_id=? UNION SELECT target FROM edges WHERE paper_id=?)",
                            (pid, pid)).fetchall()
    keep = set(ROLE_TYPES["problem"] + ROLE_TYPES["theory"] + ROLE_TYPES["method"] + ROLE_TYPES["benchmark"])
    return {norm(r["label"]): {"type": r["type"], "label": r["label"]} for r in rows if r["type"] in keep}


def schema(types):
    return {"type": "object", "additionalProperties": False, "required": ["entities"], "properties": {
        "entities": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["type", "name", "description", "paragraph", "quote"],
            "properties": {"type": {"type": "string", "enum": types}, "name": {"type": "string"},
                           "description": {"type": "string"},
                           "paragraph": {"type": "integer", "description": "the [n] of the paragraph it comes from"},
                           "quote": {"type": "string", "description": "a verbatim sentence of that paragraph"}}}}}}


def extract_role(title, role, paras):
    types = ROLE_TYPES[role]
    text = "\n".join(f"[{p['n']}] {p['text']}" for p in paras)
    prompt = (f"These are the parts of the paper \"{title}\" that matter for its role '{role}'. Extract the "
              "entities of these types that the paper itself studies, uses, measures or finds (all of them, typically "
              "5-25; leave out things only mentioned in passing, e.g. in a list of other work):\n" + "\n".join(f"- {t}: {TYPE_TEXT[t]}" for t in types) +
              "\nUse a short canonical name. For each give the number [n] of the paragraph it comes from and one "
              "verbatim sentence of that paragraph as quote.\n\n" + text)
    return json.loads(generate_text(prompt, json_schema=schema(types), timeout_ms=240_000, task="extract"))["entities"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--papers", type=int, default=5)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    kb.DB_PATH = a.db
    out_dir = Path(a.out)
    results, lines = [], ["# Role-based extraction pilot", ""]
    papers = [p for p in kb.list_papers() if (segments.get(p["id"]) or {}).get("complete")][:a.papers]
    for p in papers:
        pid, seg, st = p["id"], segments.get(p["id"]), kb.get_structure(p["id"])
        full = sum(len(q["text"]) for q in st["paragraphs"])
        found, requests, sent, t0, failed = {}, 0, 0, time.time(), []
        # every role a part of the paper serves (a modelling study's method parts count, even if its main role is
        # theory), the paper's own roles first
        part_roles = [r for u in seg["units"].values() if u["how"] != "skip" for r in u["roles"]]
        for role in dict.fromkeys(seg["roles"] + part_roles):
            if role not in ROLE_TYPES:
                continue
            paras = segments.text_for(pid, segments.units_for(pid, role=role))
            if not paras:
                continue
            sent += sum(len(q["text"]) for q in paras)
            try:
                ents = extract_role(p["title"], role, paras)
                requests += 1
            except Exception as e:
                failed.append(f"{role}: {type(e).__name__}: {str(e)[:100]}")
                continue
            by_n = {q["n"]: q["text"] for q in st["paragraphs"]}
            for e in ents:
                q = re.sub(r"\s+", " ", e["quote"]).strip()[:80]
                located = bool(q) and q in re.sub(r"\s+", " ", by_n.get(e["paragraph"], ""))
                key = norm(e["name"])
                if key and key not in found:
                    found[key] = {**e, "role": role, "located": located}
        cur = current_entities(pid)
        both = sorted(set(found) & set(cur))
        only_new = sorted(set(found) - set(cur))
        only_old = sorted(set(cur) - set(found))
        r = {"paper": p["title"], "roles": seg["roles"], "requests": requests, "failed": failed,
             "chars_sent": sent, "chars_full_text": full, "seconds": round(time.time() - t0),
             "role_based": len(found), "current": len(cur), "both": len(both),
             "only_role_based": len(only_new), "only_current": len(only_old),
             "located": sum(f["located"] for f in found.values())}
        results.append(r)
        print(json.dumps(r, ensure_ascii=False))
        lines += [f"## {p['title']}", f"roles {', '.join(seg['roles'])}; {requests} requests; "
                  f"{sent} of {full} characters sent; {r['seconds']} s", "",
                  f"**Both ({len(both)})**: " + "; ".join(cur[k]["label"] for k in both), "",
                  f"**Only role-based ({len(only_new)})** - check: correct and important?"]
        lines += [f"- [ ] {found[k]['name']} ({found[k]['type']}, {found[k]['role']}, ¶{found[k]['paragraph']}"
                  f"{'' if found[k]['located'] else ', quote not found'}): {found[k]['description'][:140]}"
                  for k in only_new]
        lines += ["", f"**Only current ({len(only_old)})** - check: did role-based extraction miss something important?"]
        lines += [f"- [ ] {cur[k]['label']} ({cur[k]['type']})" for k in only_old]
        lines.append("")
    tot = {k: sum(r[k] for r in results) for k in ("requests", "chars_sent", "chars_full_text", "seconds",
                                                    "role_based", "current", "both", "only_role_based",
                                                    "only_current", "located")}
    print("TOTAL", json.dumps(tot))
    lines[2:2] = [f"Total over {len(results)} papers: {json.dumps(tot)}", ""]
    (out_dir / "role_pilot.json").write_text(json.dumps({"papers": results, "total": tot}, indent=1,
                                                        ensure_ascii=False), encoding="utf-8")
    (out_dir / "role_pilot.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
