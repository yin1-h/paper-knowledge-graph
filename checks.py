"""The "Checks" tab: deterministic verification of the current project, kept in <project>/.paperkg/checks/.

  evidence.json        evidence_check.audit(): is every quoted sentence in its PDF (grounded / weak / fabricated)
  kg_rules.json        kg_rules.run(): rules K1-K10 over every relation (numbers, species, evidence, names, quote,
                       relation types, type clashes, relation words, NLI, wrong chemical synonyms)
  opsin_cache.json, nli_cache.json   caches of textcheck.py (chemical names, NLI scores)
  rates.json           rates.run(): every rate constant, Arrhenius parameter and energy written in the papers, with
                       temperature, species, method and sentence; k values of one species + OH compared across papers
  reproductions.json   reproduction of paper results by code (written by examples/verify_reactions.py, layer 5),
                       keyed by approach, so the Approaches tab can show which approaches are reproduced
  reactions.json       layers 1-4 of examples/verify_reactions.py for generated reactions (amine + OH)
  atoms.json           atomcheck.run(): rules A1-A4 over every atom of the methodology layer and the ranked list an
                       expert reviews (atom_reviews.json: the verdicts; atom_llm.json: cached A5 verdicts of the LLM)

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


def _repro():
    """reproductions.json (paper results recomputed locally, examples/verify_reactions.py) merged with
    reproductions_cluster.json (full reruns on the cluster, benchmark/repro_kg/update_kg.py). An approach with a cluster
    reproduction is no longer listed as not reproducible."""
    rep = dict(_read("reproductions.json") or {"items": [], "not_reproducible": []})
    cl = _read("reproductions_cluster.json")
    if cl and cl.get("items"):
        covered = {a for it in cl["items"] for a in it.get("approaches", [])}
        rep["items"] = list(rep.get("items", [])) + cl["items"]
        rep["not_reproducible"] = [x for x in rep.get("not_reproducible", []) if x["approach"] not in covered]
        rep["cluster_at"] = cl.get("at")
    return rep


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
        import rates
        rd = rates.run(progress=lambda t: status.update(text=t))
        status.update(text="Locating the rate values in the PDFs...")
        _locate(rd["records"])
        rd["at"] = ev["at"]
        _write("rates.json", rd)
        import atomcheck
        atomcheck.run(progress=lambda t: status.update(text=t))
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
            "reproductions": _repro(), "reactions": _read("reactions.json"),
            "rates": _read("rates.json"), "atoms": atoms_summary()}


def atoms_summary() -> dict | None:
    """The atom checks without the full table: counts, the review list and the audit sample (atomcheck.py)."""
    a = _read("atoms.json")
    if not a:
        return None
    rows = {r["key"]: r for r in a["rows"]}
    flagged = [r for r in a["rows"] if any(i["severity"] == "Violation" for i in r["issues"])]
    return {**{k: v for k, v in a.items() if k not in ("rows", "review", "audit")},
            "review": [rows[k] for k in a["review"] if k in rows], "audit": [rows[k] for k in a["audit"] if k in rows],
            "violations": flagged}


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
    rep = _repro() or {}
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


FEED = {"uses", "uses_method", "uses_theory", "uses_dataset", "based_on", "improves_on", "grounded_in", "part_of"}
REPRO_ORDER = ["reproduced", "inconsistent", "partial", "formula only"]


def approach_status(name: str, rep: dict) -> dict:
    """Reproduction status of one approach (as approachRepro in the UI)."""
    its = [r for r in rep.get("items", []) if name in r.get("approaches", [])]
    for st in REPRO_ORDER:
        if any(r["status"] == st for r in its):
            return {"status": st, "items": len(its)}
    nr = next((x for x in rep.get("not_reproducible", []) if x["approach"] == name), None)
    return {"status": "not reproducible", "reason": nr["reason"], "items": 0} if nr else {"status": None, "items": 0}


METHODS_SHOWN = 8   # methods of an approach's algorithm pool shown in the graph's approach layer (most-mentioned first)


def approach_graph(per_approach: int = 3) -> dict:
    """The approach layer of the main graph: stages in order; each approach with all stages it serves (many-to-many),
    its reproduction status and the method nodes of its algorithm pool; an arrow A -> B
    when B builds on A in the knowledge graph: B's papers cite A's papers, or B's methods use / are based on /
    are grounded in A's (relations uses, based_on, improves_on, grounded_in, part_of, uses_method ...). A node shared
    by several approaches counts 1 / (n_A * n_B). Only the net direction of a pair and each approach's strongest
    links are kept."""
    import segments
    from collections import defaultdict
    m = segments.matrix()
    nodes_of = segments.approach_nodes()["nodes"]
    app_of_paper = defaultdict(set)
    for a in m["approaches"]:
        for ps in a["papers"].values():
            for p in ps:
                app_of_paper[p["id"]].add(a["name"])
    w = defaultdict(float)
    why = defaultdict(lambda: defaultdict(int))
    with kb_connect() as conn:
        for e in conn.execute("SELECT source, target, relation FROM edges"):
            s, t, r = e["source"], e["target"], e["relation"]
            if r == "cites":
                A, B = app_of_paper.get(t, set()), app_of_paper.get(s, set())
            elif r in FEED:
                A, B = set(nodes_of.get(t, [])), set(nodes_of.get(s, []))
            else:
                continue
            for a in A:
                for b in B:
                    if a != b:
                        w[(a, b)] += 1.0 / (len(A) * len(B))
                        why[(a, b)][r] += 1
    pairs = {}
    for (a, b), x in w.items():
        y = w.get((b, a), 0.0)
        if x > y or (x == y and a < b):
            pairs[(a, b)] = {"from": a, "to": b, "weight": round(x + y, 2), "net": round(x - y, 2),
                             "both": y > 0 and x / y < 1.5,
                             "why": dict(why[(a, b)]), "why_back": dict(why.get((b, a), {}))}
    keep = set()
    for a in {n["name"] for n in m["approaches"]}:
        mine = sorted((p for p in pairs.values() if a in (p["from"], p["to"])), key=lambda p: -p["weight"])
        keep |= {(p["from"], p["to"]) for p in mine[:per_approach]}
    rep = _repro() or {}
    apps = [{"name": a["name"], "description": a.get("description", ""), "stage": a.get("stage"),
             "stages": a.get("stages", []), "pool": a.get("methods", [])[:METHODS_SHOWN],
             "papers": len({p["id"] for ps in a["papers"].values() for p in ps}),
             "methods": len(a["papers"].get("method", [])), **approach_status(a["name"], rep)} for a in m["approaches"]]
    return {"approaches": apps, "stages": m.get("stages", []),
            "edges": sorted((pairs[k] for k in keep), key=lambda p: -p["weight"]), "at": rep.get("at")}


def kb_connect():
    import kb
    return kb._connect()


def by_approach() -> dict:
    """approach name -> its reproductions (for the Approaches tab)."""
    rep = _repro() or {}
    out = {}
    for r in rep.get("items", []):
        for a in r.get("approaches", []):
            out.setdefault(a, []).append(r)
    return out
