"""MCP server: lets an AI assistant (Claude Code, Claude Desktop or any MCP client) use the knowledge bases of
your projects as tools, e.g. to suggest new research tasks with evidence from your own papers.

The tools only READ. They open a project's knowledge base directly (<project folder>/.paperkg), so they work
whether or not the program is running, and they never change which project the program has open.

Connect (see README, "Connect an AI assistant (MCP)"):
    claude mcp add paper-kg -- python "<this folder>\\mcp_server.py"
"""
import contextlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # projects.json, .env and models are found relative to the program folder
sys.path.insert(0, str(HERE))

from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

import embed  # noqa: E402
import graphrag  # noqa: E402
import kb  # noqa: E402
import projects  # noqa: E402
import structure  # noqa: E402

mcp = MCPServer(
    "paper-kg",
    instructions=(
        "Tools over the user's private research library (Paper Knowledge Graph). Each project is a separate "
        "folder of PDFs with its own knowledge graph. Start with list_projects. Ground every claim in the tools' "
        "output and cite papers by title (and page for passages); say so when the library has nothing on a point. "
        "To suggest new research tasks, combine: research_gaps (stated limitations / open problems), "
        "method_coverage (which methods were tried on which tasks and datasets, and what is missing), "
        "problem_method_map (which method addresses which problem and which theory it rests on), list_approaches, "
        "and find_passages to back each idea with evidence. Fields named model, llm_model, cito_model or "
        "extracted_by give the exact LLM that generated that content (\"unknown\" = made before models were "
        "recorded); find_passages returns the papers' own text, not generated content."),
)

STRUCTURAL = {"authored", "affiliated_with", "published_in", "in_field", "has_keyword", "cites"}


# ---------- Opening a project (read-only, without touching the program's current project) ----------

def _open(project: str = ""):
    reg = projects._load()
    names = [p["name"] for p in reg["projects"]]
    if not names:
        raise ToolError("There are no projects yet; create one in the Paper Knowledge Graph program first")
    name = project or reg.get("current") or names[0]
    p = next((p for p in reg["projects"] if p["name"].lower() == name.lower()), None)
    if p is None:
        raise ToolError(f"No project named {name!r}. Projects: {', '.join(names)}")
    db = projects.db_of(p["folder"])
    if not db.exists():
        raise ToolError(f"Project {p['name']!r} has no knowledge base yet (no paper processed)")
    if kb.DB_PATH != str(db):
        kb.DB_PATH, kb.PAPERS_DIR = str(db), Path(p["folder"])
        kb.changes["n"] += 1  # in-memory caches belong to the previous project
    return p["name"]


@contextlib.contextmanager
def _quiet():
    """The MCP protocol runs over stdout: anything the program prints goes to stderr instead."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _papers():
    """Papers of the open project whose PDF is still in the folder, with their stored results."""
    active = kb.active_paper_ids()
    out = []
    for row in kb.list_papers():
        if row["id"] in active:
            out.append({**row, "meta": kb.get_paper(row["id"])["metadata"]})
    return out


def _models_of(paper_ids, models) -> list:
    """The extraction models of the papers that state something, most frequent first (provenance)."""
    count = Counter(models.get(p, kb.UNKNOWN) for p in paper_ids)
    return [m for m, _ in count.most_common()]


def _find_paper(paper: str):
    papers = _papers()
    q = paper.lower().strip()
    hit = next((p for p in papers if p["id"] == paper or p["title"].lower() == q), None) or \
        next((p for p in papers if q in p["title"].lower() or q in (p["file_name"] or "").lower()), None)
    if hit is None:
        raise ToolError(f"No paper matching {paper!r}; use list_papers")
    return hit


# ---------- Tools ----------

@mcp.tool()
def list_projects() -> dict:
    """The user's projects (each one folder of PDFs with its own knowledge base), the current one, and how many
    papers each has."""
    reg = projects._load()
    out = []
    for p in reg["projects"]:
        db = projects.db_of(p["folder"])
        n = 0
        if db.exists():
            import sqlite3
            with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as conn:
                n = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        out.append({"name": p["name"], "folder": p["folder"], "papers": n})
    return {"projects": out, "current": reg.get("current")}


@mcp.tool()
def list_papers(project: str = "") -> dict:
    """All papers of a project (default: the program's current project): title, year, venue, citations, the
    roles the paper plays (problem / theory / method / benchmark / review, one or more), the research problem,
    a short summary, and llm_model: the LLM that extracted the roles, problem and summary."""
    with _quiet():
        name = _open(project)
        rows = [{"title": p["title"], "year": p["year"], "venue": p["venue"], "citations": p["citation_count"],
                 "roles": [r["role"] for r in p["meta"].get("roles", [])],
                 "problem": p["meta"].get("problem", ""), "summary": p["meta"].get("summary", ""),
                 "llm_model": p["llm_model"]}
                for p in _papers()]
    return {"project": name, "papers": sorted(rows, key=lambda r: str(r["year"] or ""), reverse=True)}


@mcp.tool()
def trace_method_steps(paper: str, method: str, project: str = "", add_missing: bool = False) -> dict:
    """Where the details of each step of a paper's method are: for every step, the paper's sentences that describe
    it (page, section), the works those sentences cite (CiTO type, e.g. usesMethodIn) and, for cited works in the
    library, their sentences on the step - up to two citation hops. Use it before writing code for a step that the
    paper describes only briefly. Cited works missing from the library are listed; add_missing=True puts them on
    the project's download list (picked up from Zotero or downloaded when free)."""
    import steptrace
    with _quiet():
        name = _open(project)
        p = _find_paper(paper)
        out = steptrace.trace_method(p["id"], method, add_missing=add_missing)
    return {"project": name, **out}


@mcp.tool()
def method_atoms(paper: str = "", method: str = "", project: str = "") -> dict:
    """The atomic layer of a method: each step broken into operations small enough for one line of Python, with
    their inputs and outputs (named data items; each operation is a hyperedge from its inputs to its outputs), a
    one-line code sketch, and whether the evidence sentences describe it ("described", with the sentences and
    papers) or the model had to add it ("inferred", with the missing detail); model: the LLM that made the layer.
    Without paper and method: the list of methods that have an atomic layer. Built in the app (method details:
    "Atomic steps")."""
    import atoms
    with _quiet():
        name = _open(project)
        if not paper:
            return {"project": name, "methods": atoms.listing()}
        p = _find_paper(paper)
        d = atoms.get(p["id"], method)
    if not d:
        return {"project": name, "error": f"no atomic layer for {method!r} in {p['title']!r} yet"}
    ev = {e["id"]: e for e in d["evidence"]}
    return {"project": name, "paper": d["paper"], "method": d["method"], "model": d["model"], "data": d["data"],
            "steps": [{"step": s["text"], "atoms": [
                {**{k: a[k] for k in ("id", "action", "code", "inputs", "outputs", "basis", "missing")},
                 "evidence": [{"sentence": ev[x]["text"], "paper": ev[x]["paper"], "page": ev[x]["page"]}
                              for x in a["evidence"]]} for a in s["atoms"]]} for s in d["steps"]],
            "missing_works": d["missing"]}


@mcp.tool()
def atom_review_list(project: str = "", top: int = 20, rerun: bool = False) -> dict:
    """Which atoms of the methodology layer an expert should check first, and how well the atoms follow from the
    sentences they cite (atomcheck.py, no LLM): rules A1 (numbers of the code / action in the cited sentences), A2
    (names: levels of theory, formulas), A3 (sentences only from cited works or scans), A4 (NLI entailment), A5
    (cached LLM verdicts). priority = risk x impact x weight; impact = share of the method's later atoms that depend
    on the atom; weight = how many papers use the method. Also the random audit sample and its error-rate estimate.
    rerun: check again first (a few seconds; otherwise the last result of the Checks tab)."""
    import atomcheck
    import checks
    with _quiet():
        name = _open(project)
        if rerun or not checks.atoms_summary():
            atomcheck.run()
        a = checks.atoms_summary()
    keep = ("key", "paper", "method", "step", "atom", "action", "code", "basis", "missing", "issues", "downstream",
            "risk", "impact", "weight", "priority", "review", "llm")
    slim = lambda r: {**{k: r[k] for k in keep if k in r},  # noqa: E731
                      "evidence": [{"sentence": e["text"], "paper": e["paper"], "page": e["page"]} for e in r["evidence"]]}
    return {"project": name, **{k: a[k] for k in ("at", "atoms", "methods", "described", "inferred", "with_violation",
                                                  "with_warning", "by_rule", "nli", "llm_checked", "reviewed",
                                                  "audit_estimate")},
            "review_first": [slim(r) for r in a["review"][:top]], "violations": [slim(r) for r in a["violations"]]}


@mcp.tool()
def get_paper(paper: str, project: str = "") -> dict:
    """Everything stored about one paper (match by title or part of it): summary, problem, methods with key idea
    and steps, contributions, key findings, limitations, its type (FaBiO) and the version of the PDF, its outline
    (sections with their rhetorical roles), and the key references: why they matter, how often the
    paper cites each in its text, its citation types (CiTO, e.g. usesMethodIn) and a sentence that cites it.
    Provenance: llm_model (the extracted content), cito_model (the citation types), layer_model (its approaches
    and section labels)."""
    import segments
    with _quiet():
        name = _open(project)
        p = _find_paper(paper)
        m = p["meta"]
        seg = segments.for_paper(p["id"])
    return {
        "project": name, "title": p["title"], "year": p["year"], "venue": p["venue"], "doi": m.get("doi"),
        "llm_model": p["llm_model"], "cito_model": m.get("cito_model") or kb.UNKNOWN,
        "layer_model": seg["model"] if seg else None,
        "type": m.get("fabio_type"), "pdf_version": (m.get("version") or {}).get("label"),
        "outline": [f"{'  ' * (s['level'] - 1)}{(s['number'] + ' ' + s['title']).strip()}"
                    + (f" [{', '.join(r.split(':')[1] for r in s['roles'])}]" if s["roles"] else "")
                    for s in structure.outline(kb.get_structure(p["id"]) or {})],
        "citations": p["citation_count"], "file": p["file_name"],
        **{k: m.get(k) for k in ("summary", "research_field", "problem", "contributions", "key_findings",
                                 "limitations", "keywords")},
        "roles": [{k: r.get(k) for k in ("role", "reason", "evidence", "page")} for r in m.get("roles", [])],
        "methods": [{k: x.get(k) for k in ("name", "emphasis", "key_idea", "steps")} for x in m.get("methods", [])],
        "entities": [f"{e['name']} ({e['type']})" for e in m.get("entities", [])],
        "key_references": [{"title": r["title"], "importance": r.get("importance"), "reason": r.get("reason"),
                            "cited_in_text": r.get("in_text"), "cito": r.get("cito") or [],
                            "cited_in": (r.get("contexts") or [{}])[0].get("text")}
                           for r in sorted(m.get("references", []), key=lambda r: -(r.get("in_text") or 0))
                           if r.get("importance", "normal") != "normal" or (r.get("in_text") or 0) >= 3][:25],
    }


@mcp.tool()
def find_passages(question: str, project: str = "", k: int = 8) -> dict:
    """Search the PDFs of a project for the paragraphs that answer a question (graph + vector + keyword
    retrieval, local, no LLM). Returns ranked passages with paper title, page, position in the paper (section and its
    rhetorical role, paragraph number) and text. Questions in English."""
    with _quiet():
        name = _open(project)
        r = graphrag.retrieve(question.strip(), k_chunks=max(1, min(k, 20)))
    return {
        "project": name,
        "passages": [{"n": i + 1, "paper": c["title"], "page": c["page"] + 1,
                      "position": (c.get("pos") or {}).get("label"), "text": c["text"],
                      "best_sentence": c.get("focus", ""), "similarity": round(c.get("similarity", 0), 2)}
                     for i, c in enumerate(r["chunks"])],
        "related_entities": [a["label"] for a in r["anchors"]],
        "note": "" if r["chunks"] else
        f"No passage matches well (best similarity {r['best_similarity']:.2f}, needed {graphrag.RELEVANCE_MIN})",
    }


@mcp.tool()
def explore_entity(name: str, project: str = "") -> dict:
    """A method, task, dataset, metric, material or concept in the knowledge graph: its description, every relation
    to other entities with the papers that state it, and where the papers mention it (sentence, position in the
    paper such as "2 Methods > paragraph 3 > sentence 2" or "Figure 3 > caption", page, and whether the sentence
    names it or only refers to it). extracted_by: the LLMs that extracted it (from the papers that state its
    relations); also_written_as gives each merged name with the model that decided the merge."""
    import canon
    with _quiet():
        pname = _open(project)
        graph = kb.get_graph()
    nodes = {n["id"]: n for n in graph["nodes"]}
    q = name.lower().strip()
    cands = [n for n in graph["nodes"] if n["type"] not in ("author", "institution", "venue")]
    node = next((n for n in cands if n["label"].lower() == q), None) or \
        next((n for n in cands if q in n["label"].lower()), None)
    if node is None:
        with _quiet():  # closest by meaning
            hits = embed.nearest("node", embed.encode_query(name), 1, min_score=0.6)
        node = nodes.get(hits[0][0]) if hits else None
    if node is None:
        return {"project": pname, "error": f"No entity like {name!r} in this project"}
    titles = {n["id"]: n["label"] for n in graph["nodes"] if n["type"] == "paper"}
    aliases = canon.aliases_with_models(node["type"], node["label"])
    rel, stated = [], set()
    for e in graph["edges"]:
        if e["relation"] in STRUCTURAL or node["id"] not in (e["source"], e["target"]):
            continue
        rel.append({"source": nodes[e["source"]]["label"], "relation": e["relation"],
                    "target": nodes[e["target"]]["label"],
                    "papers": [titles.get(p, p) for p in e["papers"]],
                    "extracted_by": _models_of(e["papers"], graph["models"])})
        stated.update(e["papers"])
    mentioned = [{"paper": m["title"], "sentence": m["quote"], "position": (m["loc"].get("pos") or {}).get("label"),
                  "page": m["loc"].get("page", 0) + 1, "names_it": m["loc"].get("mito") != "implicit"}
                 for m in kb.get_mentions(node["id"])]
    return {"project": pname, "name": node["label"], "type": node["type"],
            "description": node.get("description", ""), "extracted_by": _models_of(stated, graph["models"]),
            "also_written_as": aliases,
            "relations": rel[:80], "mentioned_in": mentioned[:20]}


@mcp.tool()
def list_approaches(project: str = "") -> dict:
    """The research approaches of a project (from the literature layer: what the papers try in order to solve the
    project's problem, e.g. stabilizing additives, molecular modelling), each with its description, the papers per
    role (problem, theory, method, benchmark, review) and the methods, datasets and metrics used in it: an
    overview of the research directions the library covers and which of them few papers address. model: the LLM
    that named the approach (and, per evidence sentence, the one that chose it); stages: the pipeline stages."""
    import segments
    with _quiet():
        name = _open(project)
        m = segments.matrix()
        ev = segments.evidence()
    by = {}
    for e in ev:   # the sentences each approach comes from, with the works they cite
        by.setdefault(e["approach"], []).append(
            {"kind": e["kind"], "paper": e["paper"], "page": e["page"], "section": e["section"], "sentence": e["text"],
             "cites": [c["title"] for c in e["cites"]], "model": e["model"]})
    stages = [{k: s[k] for k in ("position", "name", "description", "model")} for s in m.get("stages", [])]
    return {"project": name, "stages": stages, "approaches": [
        {"name": a["name"], "description": a["description"], "stage": a.get("stage"), "stages": a.get("stages", []), "model": a["model"],
         "evidence": sorted(by.get(a["name"], []), key=lambda x: x["kind"] != "defines")[:8],
         "papers": {role: [p["title"] for p in ps] for role, ps in a["papers"].items() if ps},
         **{k: [x["label"] for x in a.get(k, [])][:15] for k in ("methods", "datasets", "metrics")}}
        for a in m["approaches"]]}


@mcp.tool()
def research_gaps(project: str = "") -> dict:
    """Open problems across a project: the limitations every paper states (grouped by paper), the problems the
    papers address, and what they found. Good input for proposing new research tasks."""
    with _quiet():
        name = _open(project)
        papers = _papers()
    return {"project": name, "papers": [
        {"title": p["title"], "year": p["year"], "problem": p["meta"].get("problem", ""),
         "limitations": p["meta"].get("limitations", []), "key_findings": p["meta"].get("key_findings", []),
         "llm_model": p["llm_model"]}
        for p in papers if p["meta"].get("limitations")]}


@mcp.tool()
def method_coverage(project: str = "") -> dict:
    """Which methods were applied to / evaluated on which tasks and datasets, and compared with which other
    methods, according to the papers. Methods used for some tasks but never for related ones point to untried
    combinations (possible new tasks). extracted_by per method: the LLMs that extracted its relations."""
    with _quiet():
        name = _open(project)
        graph = kb.get_graph()
    nodes = {n["id"]: n for n in graph["nodes"]}
    cover = defaultdict(lambda: defaultdict(set))
    used = Counter()
    stated = defaultdict(set)
    for e in graph["edges"]:
        s, t = nodes.get(e["source"]), nodes.get(e["target"])
        if not s or not t or s["type"] != "method":
            continue
        if e["relation"] in ("applied_to", "evaluated_on", "measured_by", "compared_with", "outperforms",
                             "improves_on", "based_on", "addresses_problem", "grounded_in"):
            cover[s["label"]][e["relation"]].add(t["label"])
            used[s["label"]] += len(e["papers"])
            stated[s["label"]].update(e["papers"])
    methods = [{"method": m, **{rel: sorted(v) for rel, v in cover[m].items()},
                "extracted_by": _models_of(stated[m], graph["models"])} for m, _ in used.most_common(60)]
    tasks = sorted({n["label"] for n in graph["nodes"] if n["type"] == "task"})
    datasets = sorted({n["label"] for n in graph["nodes"] if n["type"] == "dataset"})
    return {"project": name, "methods": methods, "all_tasks": tasks, "all_datasets": datasets}


PROBLEM_RELATIONS = ("addresses_problem", "grounded_in", "explains")


@mcp.tool()
def problem_method_map(project: str = "") -> dict:
    """Which method addresses which problem, which theory a method is grounded in, and which theory explains
    which problem, with the papers that state each link, the verbatim evidence sentences (paper, page) and the
    cited works a link rests on (none = the stating paper's own claim), and extracted_by: the LLMs that extracted
    the link. Also the papers grouped by role."""
    with _quiet():
        name = _open(project)
        graph = kb.get_graph()
        nodes = {n["id"]: n for n in graph["nodes"]}
        label = lambda i: nodes.get(i, {}).get("label", i)
        links = []
        for e in graph["edges"]:
            if e["relation"] not in PROBLEM_RELATIONS:
                continue
            quotes = kb.get_mentions(f"{e['source']}|{e['relation']}|{e['target']}")
            links.append({
                "source": label(e["source"]), "relation": e["relation"], "target": label(e["target"]),
                "stated_by": [label(p) for p in e["papers"]],
                "extracted_by": _models_of(e["papers"], graph["models"]),
                "rests_on": [{"cited_work": label(r["reference"]), "cited_by": label(r["paper"])}
                             for r in e.get("references", [])],
                "evidence": [{"paper": q["title"], "page": q["loc"]["page"] + 1, "sentence": q["quote"]}
                             for q in quotes][:5]})
        by_role = defaultdict(list)
        for n in graph["nodes"]:
            if n["type"] == "paper" and n.get("in_kb"):
                for role in n.get("roles", []):
                    by_role[role].append(n["label"])
    return {"project": name, "links": links, "papers_by_role": dict(by_role),
            "note": "" if links else "No such links yet: papers processed before this feature need Reprocess"}


@mcp.prompt()
def suggest_research_tasks(goal: str = "", project: str = "") -> str:
    """Suggest new research tasks grounded in the papers of a project."""
    return (f"Using the paper-kg tools on project {project or '(the current one)'}, suggest 5 concrete new "
            f"research tasks{' for this goal: ' + goal if goal else ''}.\n"
            "1. Get an overview: list_papers, list_approaches.\n"
            "2. Find openings: research_gaps (shared or unsolved limitations), method_coverage (untried "
            "method x task / dataset combinations, missing comparisons).\n"
            "3. For each idea, check it with find_passages and get_paper.\n"
            "For every task give: the idea in one sentence, why it is open (cite papers and pages), a first "
            "experiment (data, baseline, metric), and the risk. Do not invent results that the papers do not show.")


if __name__ == "__main__":
    mcp.run("stdio")
