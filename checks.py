"""The "Checks" tab: deterministic verification of the current project, kept in <project>/.paperkg/checks/.

  evidence.json        evidence_check.audit(): is every quoted sentence in its PDF (grounded / weak / fabricated)
  kg_rules.json        kg_rules.run(): rules K1-K5 over every relation (numbers, species, evidence, names, quote)
  reproductions.json   reproduction of paper results by code (written by examples/verify_reactions.py, layer 5),
                       keyed by approach, so the Approaches tab can show which approaches are reproduced
  reactions.json       layers 1-4 of examples/verify_reactions.py for generated reactions (amine + OH)

run() is called after each processing run (pipeline.finish_when_idle) and by the "Run checks" button; it only reads
the knowledge base. apply_evidence() is the only step that changes it: it removes fabricated quotes (and relations
left with no quote) and marks weak ones; it needs the button and a confirmation in the UI.
"""
import json
import threading
import time

import evidence_check
import kg_rules

status = {"text": "", "running": False}
_lock = threading.Lock()


def _read(name: str):
    p = kg_rules.checks_dir() / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(name: str, data):
    (kg_rules.checks_dir() / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def run():
    """Evidence audit + relation rules (read-only; about 10 s for 50 papers)."""
    if not _lock.acquire(blocking=False):
        return
    status["running"] = True
    try:
        ev = evidence_check.audit(progress=lambda t: status.update(text=t))
        ev["at"] = time.strftime("%Y-%m-%d %H:%M")
        _write("evidence.json", ev)
        kg = kg_rules.run(progress=lambda t: status.update(text=t))
        kg["at"] = ev["at"]
        _write("kg_rules.json", kg)
    finally:
        status.update(text="", running=False)
        _lock.release()


def apply_evidence() -> dict:
    """Remove fabricated quotes and mark weak ones, from the last audit; then check again."""
    ev = _read("evidence.json")
    if not ev:
        raise ValueError("Run the checks first")
    done = evidence_check.purge(ev)
    run()
    return done


def summary() -> dict:
    """Everything the Checks tab shows."""
    ev = _read("evidence.json")
    if ev:
        ev = dict(ev, papers=[p for p in ev["papers"] if p.get("items") or p.get("error")])
    return {"status": status, "evidence": ev, "rules": _read("kg_rules.json"),
            "reproductions": _read("reproductions.json"), "reactions": _read("reactions.json")}


def _locate(items: list):
    """Add file_hash, title and the highlight position (locate.py) to evidence items {paper | paper_id, page, quote}."""
    import kb
    import locate
    with kb._connect() as conn:
        rows = conn.execute("SELECT p.id, p.title, p.file_hash, f.path FROM papers p JOIN files f ON f.hash = p.file_hash").fetchall()
    by_title = {r["title"]: r for r in rows}
    by_id = {r["id"]: r for r in rows}
    for e in items:
        r = by_id.get(e.get("paper_id")) or by_title.get(e.get("paper"))
        if not r:
            continue
        e.update(file_hash=r["file_hash"], paper=r["title"], paper_id=r["id"])
        page = e.get("page") or 0
        loc = None
        if e.get("quote"):
            try:
                loc = locate.index_for(r["path"]).locate(e["quote"], page + 1)
            except Exception:
                loc = None
        e["loc"] = loc or {"page": page, "approx": True, "paragraph": [], "sentence": []}


def approach_validations(name: str) -> dict:
    """Every validation the approach went through, each with its evidence in the papers (for the Approaches tab):
    reproduction of its papers' results, the evidence-sentence check and the relation rules of its papers."""
    import segments
    m = segments.matrix()
    a = next((x for x in m["approaches"] if x["name"] == name), None)
    if a is None:
        raise ValueError(f"No approach {name!r}")
    papers = {}
    for role, ps in a["papers"].items():
        for p in ps:
            papers.setdefault(p["id"], {"id": p["id"], "title": p["title"], "roles": []})["roles"].append(role)
    nodes = {n for n, apps in segments.approach_nodes()["nodes"].items() if name in apps}
    out = {"approach": name, "papers": list(papers.values())}

    # 1. reproduction by code
    rep = _read("reproductions.json") or {}
    items = [r for r in rep.get("items", []) if name in r.get("approaches", [])]
    nr = next((x for x in rep.get("not_reproducible", []) if x["approach"] == name), None)
    ev = [e for r in items for c in r["checks"] for e in c.get("evidence", [])]
    ev += [e for r in items for st in (r.get("process") or {}).get("steps", []) for e in st.get("evidence", [])]
    _locate(ev)
    out["reproduction"] = {"items": items, "not_reproducible": nr["reason"] if nr else None, "at": rep.get("at")}

    # 2. evidence sentences of its papers
    evj = _read("evidence.json") or {"papers": []}
    mine = [p for p in evj["papers"] if p["paper_id"] in papers]
    flagged = [dict(b, paper_id=p["paper_id"], page=b["page"] - 1) for p in mine for b in p.get("items", [])]
    _locate(flagged)
    out["evidence"] = {"papers": len(mine), "quotes": sum(p.get("quotes", 0) for p in mine),
                       "weak": sum(b["grade"] == "weak" for b in flagged),
                       "fabricated": sum(b["grade"] == "fabricated" for b in flagged), "flagged": flagged,
                       "at": evj.get("at")}

    # 3. relation rules: relations of its papers that touch one of its nodes
    kg = _read("kg_rules.json") or {"rows": [], "claims_by_paper": {}}
    rows = [r for r in kg["rows"] if r["paper_id"] in papers and (r["source"] in nodes or r["target"] in nodes or not nodes)]
    rows = [dict(r, issues=[i for i in r["issues"] if i["severity"] != "Info"]) for r in rows]
    rows = [r for r in rows if r["issues"]]
    _locate(rows)
    out["rules"] = {"relations": sum(kg.get("claims_by_paper", {}).get(pid, 0) for pid in papers),
                    "violations": sum(any(i["severity"] == "Violation" for i in r["issues"]) for r in rows),
                    "warnings": sum(all(i["severity"] == "Warning" for i in r["issues"]) for r in rows),
                    "rows": rows, "at": kg.get("at"),
                    # K7: names of this approach's nodes that are used for two disjoint entity types
                    "clashes": [c for c in kg.get("type_clashes", [])
                                if any(i in nodes for ids in c["types"].values() for i in ids)]}
    return out


def by_approach() -> dict:
    """approach name -> its reproductions (for the Approaches tab)."""
    rep = _read("reproductions.json") or {}
    out = {}
    for r in rep.get("items", []):
        for a in r.get("approaches", []):
            out.setdefault(a, []).append(r)
    return out
