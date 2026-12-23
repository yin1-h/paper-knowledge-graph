"""atoms: the atomic layer of a method. Every step of a paper's method (extractor: methods[].steps) is broken into
atomic operations, each small enough for one line of Python, and every atom keeps the sentence it comes from.
It is part of processing a paper: after the extraction, the paper's key methods (emphasis proposed / core, with
steps) are atomized together in one LLM request (task "layer"); papers processed before are done in the
background (pipeline.atomize_methods), and a used-up quota pauses it like the extraction.

Structure (one subgraph per method):
  supernode   the method, and inside it one supernode per step; a step supernode contains its atoms
  atom        one operation: what it does, a one-line Python sketch, its inputs and outputs (named data items)
  hyperedge   an atom joins ALL its inputs to ALL its outputs at once (n inputs -> m outputs), so it is a hyperedge
              over the data items, not a set of pairwise edges; the view draws it as a small node with the inputs
              pointing in and the outputs pointing out (the usual incidence drawing of a hypergraph)
  data item   a named value that flows between atoms (shared by name across the steps of one method)

Where the details come from: the evidence for a step is the sentences steptrace.py finds for it in the paper and,
following the citations of those sentences, in cited works of the knowledge base (up to two hops). The model may
only use these sentences. An atom the sentences describe is "described" and cites them ([E3]); an atom the model
had to add to make the step runnable is "inferred" and says which detail is missing, so the gap is visible and
can be closed by adding the cited work (missing works are listed).
"""
import json
import re

import content_labels
import kb
import steptrace

VERSION = 1
KEY = ("proposed", "core")   # the methods that get an atomic layer when a paper is processed
MAX_EVIDENCE = 14     # sentences per step given to the model
MAX_PAPER_EVIDENCE = 160   # sentences per request (a paper with many methods)
PER_STEP = 8          # sentences per paper and hop (steptrace keeps 3 for its overview)
MIN_SCORE = 0.2       # looser than steptrace: the formulas and parameters of a step share few words with it

ATOM = {"type": "object", "additionalProperties": False,
        "required": ["action", "code", "inputs", "outputs", "basis", "evidence", "missing"], "properties": {
            "action": {"type": "string", "description": "one sentence: what this operation does"},
            "code": {"type": "string", "description": "one line of Python that performs it with the named inputs and "
                                                      "outputs (functions of standard libraries or of the tools the "
                                                      "evidence names)"},
            "inputs": {"type": "array", "items": {"type": "string"}, "description": "data item names read"},
            "outputs": {"type": "array", "items": {"type": "string"}, "description": "data item names written"},
            "basis": {"type": "string", "enum": ["described", "inferred"]},
            "evidence": {"type": "array", "items": {"type": "string"},
                         "description": "ids of the evidence sentences, tables and pages, e.g. E3, T1, P2"},
            "missing": {"type": "string", "description": "for an inferred atom: the detail the evidence does not "
                                                         "give; else empty"}}}
METHOD = {"type": "object", "additionalProperties": False, "required": ["method", "data", "steps"], "properties": {
    "method": {"type": "integer", "description": "the method number as given"},
    "data": {"type": "array", "description": "Every data item the atoms of this method read or write", "items": {
        "type": "object", "additionalProperties": False, "required": ["name", "description"], "properties": {
            "name": {"type": "string", "description": "snake_case identifier"},
            "description": {"type": "string", "description": "what the value is, with its type or unit"}}}},
    "steps": {"type": "array", "description": "One entry per step, in the given order", "items": {
        "type": "object", "additionalProperties": False, "required": ["step", "atoms"], "properties": {
            "step": {"type": "integer", "description": "the step number as given"},
            "atoms": {"type": "array", "items": ATOM}}}}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["methods"], "properties": {
    "methods": {"type": "array", "description": "One entry per method, in the given order", "items": METHOD}}}

PROMPT = """Break the steps of each method below into atomic operations.

From the paper: {paper}

{methods}

Evidence sentences (from the paper and from works it cites for these steps; T-ids are tables of the paper, P-ids are whole pages; text marked "read from the scan" was read from the page image, else rows are separated by |):
{evidence}

Rules:
- An atomic operation is small enough that one line of Python performs it, given its inputs.
- Take the operations, their order, formulas, parameters and tools only from the evidence sentences, not from your own knowledge of the method.
- When a step cannot run without a detail the evidence does not give, still add the operation it needs, set basis "inferred", leave evidence empty or cite what is related, and name the missing detail in "missing". Do not invent values.
- basis "described": the cited evidence sentences describe this operation.
- Data items are shared by name within a method: an output of one operation that a later one reads keeps the same name.
- Keep the method and step numbers as given; every step gets at least one operation.
"""


def init_table():
    with kb._lock, kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS method_atoms (paper_id TEXT, method TEXT, json TEXT, "
                     "created_at TEXT, PRIMARY KEY (paper_id, method))")
        # papers whose key methods were atomized (also those without any), at which VERSION
        conn.execute("CREATE TABLE IF NOT EXISTS atoms_done (paper_id TEXT PRIMARY KEY, version INTEGER)")


def key_methods(paper) -> list:
    return [m for m in paper["metadata"].get("methods") or [] if m.get("steps") and m.get("emphasis") in KEY]


def _method(pid, method):
    paper = kb.get_paper(pid)
    if not paper:
        raise ValueError(f"no paper {pid}")
    methods = paper["metadata"].get("methods") or []
    m = next((x for x in methods if (x.get("name") or "").lower() == method.lower()), None) or \
        next((x for x in methods if method.lower() in (x.get("name") or "").lower()), None)
    if not m:
        raise ValueError(f"no method {method!r} in {paper['title']!r}")
    return paper, m


def _flatten(node, hop=0, out=None):
    """The sentences of a steptrace tree, hop by hop: [(hop, paper title, paper id, sentence dict)]."""
    out = [] if out is None else out
    for s in node["sentences"]:
        out.append((hop, node["paper"], node["paper_id"], s))
    for c in node["cites"]:
        if c.get("next"):
            _flatten(c["next"], hop + 1, out)
    return out


TABLE_REF = re.compile(r"\bTables?\s+([IVXL1]{1,6}|\d{1,2})\b")
TABLE_HEAD = re.compile(r"^\s*TABLE\s+([IVXL1]{1,6}|\d{1,2})\b", re.I)
MAX_TABLE = 3000   # characters of one table (with its continued parts)


def _table_key(num):
    """Table numbers as OCR reads them: "I1" / "11" / "111" are II / II / III in a scan with Roman numbers."""
    return num.upper() if num.isdigit() and not set(num) <= {"1"} else num.upper().replace("1", "I")


def tables(pid) -> dict:
    """The tables of a paper as text: {"VI": {"text", "para", "page"}}. A table is the paragraph that starts with
    "TABLE n" and the short paragraphs (rows, cells) after it; its "(continued)" parts are joined. Formulas and
    parameter values often stand only there, and a sentence refers to them ("given in Table VI")."""
    st = kb.get_structure(pid) or {}
    P = st.get("paragraphs") or []
    out = {}
    for i, p in enumerate(P):
        m = TABLE_HEAD.match(p["text"])
        if not m:
            continue
        key = _table_key(m.group(1))
        rows = [p["text"]]
        for q in P[i + 1:]:
            if TABLE_HEAD.match(q["text"]) or (len(q["text"]) > 160 and q["kind"] == "paragraph") or                     re.match(r"\s*Fig(ure)?\.?\s*\d", q["text"]):
                break
            rows.append(q["text"])
        t = out.setdefault(key, {"text": "", "para": p["n"], "pages": [],
                                 "page": (min(x["page"] for x in p["parts"]) + 1) if p.get("parts") else None})
        for q in P[i:i + len(rows)]:   # the pages the table (and its continued parts) stand on, 1-based
            for x in q.get("parts") or []:
                if x["page"] + 1 not in t["pages"]:
                    t["pages"].append(x["page"] + 1)
        t["text"] = (t["text"] + " | " if t["text"] else "") + " | ".join(r.strip() for r in rows)
        t["text"] = t["text"][:MAX_TABLE]
    return out


MAX_EQUATION_PAGES = 8   # pages of a scanned paper read again for the equations of its evidence sentences


def _read_scans(evidence, ids, on_status):
    """Scanned papers: the OCR layer garbles numbers, exponents and equations, so pages are read again from their
    images (transcribe.py, stored once): the pages the tables stand on (the table evidence gets that text), and
    the pages of evidence sentences with an equation ("="), added as page evidence (P-ids) for the same steps."""
    import structure
    import transcribe
    by_paper = {}
    for e in evidence:
        if e["paper_id"] not in by_paper:
            by_paper[e["paper_id"]] = []
        by_paper[e["paper_id"]].append(e)
    for pid, evs in by_paper.items():
        paper = kb.get_paper(pid)
        path = kb.pdf_path(paper["file_hash"]) if paper else None
        if not path or not path.exists() or not structure.has_ocr_layer(path):
            continue
        tabs = [e for e in evs if e.get("table") and e.get("pages")]
        eq = {}   # page -> the steps its equation sentences serve
        for e in evs:
            if not e.get("table") and e.get("page") and "=" in e["text"]:
                eq.setdefault(e["page"], set()).update(e["for"])
        eq_pages = sorted(eq)[:MAX_EQUATION_PAGES]
        text = transcribe.pages(pid, sorted({p for t in tabs for p in t["pages"]} | set(eq_pages)), on_status)
        for t in tabs:
            if all(p in text for p in t["pages"]):
                t["text"] = "\n".join(f"[page {p}, read from the scan] {text[p]}" for p in t["pages"])
                t["scan"] = True
        table_pages = {p for t in tabs if t.get("scan") for p in t["pages"]}
        for p in eq_pages:
            if p in text and p not in table_pages:
                key = (pid, "page", p)
                ids[key] = f"P{sum(1 for x in ids if x[1] == 'page') + 1}"
                evidence.append({"id": ids[key], "paper": paper["title"], "paper_id": pid, "para": 0, "sent": 0,
                                 "page": p, "section": f"Page {p} (read from the scan)", "text": text[p],
                                 "hop": 0, "for": sorted(eq[p]), "scan": True})


def _tables_by_title(pid, methods, k, evidence, ids):
    """Tables of the paper whose title shares words with a method and its steps ("Substituent factors ... for
    amines" for a nitrogen-group method), also when no evidence sentence names them."""
    words = steptrace._words(" ".join([methods[k - 1]["name"]] + _steps(methods[k - 1])))
    out = []
    for num, t in tables(pid).items():
        title = t["text"].split(" | ")[0][:300]
        if len(words & steptrace._words(title)) >= 3:
            out.append((num, t))
    return out


def _steps(m):
    return m.get("steps") or [m.get("key_idea") or m.get("description") or m["name"]]


def _atomize(pid, paper, methods, on_status=lambda text: None) -> list:
    """Atomize the given methods of a paper in one LLM request and store each; returns the stored results."""
    from extractor import complete, last_model
    init_table()
    evidence, ids, missing = [], {}, [{} for _ in methods]
    for k, m in enumerate(methods):
        on_status(f"Tracing the steps of {m['name']} through the citations")
        for i, step in enumerate(_steps(m), 1):
            t = steptrace.trace_step(pid, step, m["name"], k=PER_STEP, min_score=MIN_SCORE)
            stack = [t]
            while stack:
                n = stack.pop()
                for w in n["missing"]:
                    missing[k].setdefault((w["doi"] or w["title"] or "").lower(), {**w, "step": i})
                stack += [c["next"] for c in n["cites"] if c.get("next")]
            for hop, title, spid, s in _flatten(t)[:MAX_EVIDENCE]:
                key = (spid, s["para"], s["sent"])
                if key not in ids:
                    if len(evidence) >= MAX_PAPER_EVIDENCE:
                        continue
                    ids[key] = f"E{len(ids) + 1}"
                    evidence.append({"id": ids[key], "paper": title, "paper_id": spid, "para": s["para"],
                                     "sent": s["sent"], "page": s.get("page"), "section": s.get("section"),
                                     "text": s["text"], "hop": hop, "for": []})
                e = next(e for e in evidence if e["id"] == ids[key])
                if (k + 1, i) not in e["for"]:
                    e["for"].append((k + 1, i))
    # the tables the evidence sentences of a method refer to, for all steps of that method (like a citation: the
    # sentence says where the values are)
    tabs = {}

    def add_table(spid, title, hop, num, t, a):
        key = (spid, "table", num)
        if key not in ids:
            ids[key] = f"T{sum(1 for x in ids if x[1] == 'table') + 1}"
            evidence.append({"id": ids[key], "paper": title, "paper_id": spid, "para": t["para"], "sent": 0,
                             "page": t["page"], "pages": t["pages"], "section": f"Table {num}", "text": t["text"],
                             "hop": hop, "for": [], "table": True})
        tab = next(x for x in evidence if x["id"] == ids[key])
        for i in range(1, len(_steps(methods[a - 1])) + 1):
            if (a, i) not in tab["for"]:
                tab["for"].append((a, i))

    for e in list(evidence):
        for num in TABLE_REF.findall(e["text"]):
            if e["paper_id"] not in tabs:
                tabs[e["paper_id"]] = tables(e["paper_id"])
            t = tabs[e["paper_id"]].get(_table_key(num))
            if t:
                for a in {a for a, _ in e["for"]}:
                    add_table(e["paper_id"], e["paper"], e["hop"], _table_key(num), t, a)
    for k in range(1, len(methods) + 1):
        for num, t in _tables_by_title(pid, methods, k, evidence, ids):
            add_table(pid, paper["title"], 0, num, t, k)
    _read_scans(evidence, ids, on_status)
    blocks = []
    for k, m in enumerate(methods, 1):
        about = "\n".join(x for x in (m.get("description") and f"Description: {m['description']}",
                                      m.get("key_idea") and f"Key idea: {m['key_idea']}") if x)
        blocks.append(f"Method {k}: {m['name']}\n{about}\nSteps:\n" +
                      "\n".join(f"{i}. {s}" for i, s in enumerate(_steps(m), 1)))
    prompt = PROMPT.format(
        paper=paper["title"], methods="\n\n".join(blocks),
        evidence="\n".join(f"[{e['id']}] (for {', '.join(f'method {a} step {b}' for a, b in e['for'])}; "
                           f"{e['paper']}{'' if e['hop'] == 0 else ', cited work'}) {e['text']}"
                           for e in evidence) or "(none)")
    on_status(f"Atomizing {len(methods)} method(s) of {paper['title'][:50]} ({len(evidence)} evidence sentences)")
    out = json.loads(complete([{"role": "user", "content": prompt}], "layer", SCHEMA, timeout_s=600,
                              reasoning="medium", label=f"atoms {paper['title'][:60]}"))
    model = last_model()   # provenance of the operations (atoms) and data items
    known = {e["id"]: e for e in evidence}
    got = {x["method"]: x for x in out["methods"]}
    results = []
    for k, m in enumerate(methods, 1):
        o = got.get(k) or {"data": [], "steps": []}
        by_step = {s["step"]: s["atoms"] for s in o["steps"]}
        used = set()
        res = {"version": VERSION, "paper_id": pid, "paper": paper["title"], "method": m["name"], "model": model,
               "data": list(o["data"]), "missing": list(missing[k - 1].values()), "steps": []}
        for i, step in enumerate(_steps(m), 1):
            atoms = []
            for j, a in enumerate(by_step.get(i, []), 1):
                ev = [x for x in (re.sub(r"[^\dETP]", "", e.upper()) for e in a["evidence"]) if x in known]
                used |= set(ev)
                atoms.append({"id": f"s{i}a{j}", **a, "evidence": ev,
                              "basis": a["basis"] if ev else "inferred"})   # "described" needs a sentence behind it
            res["steps"].append({"n": i, "text": step, "atoms": atoms})
        # the evidence this method's steps were given (cited or not), so every atom's sentences are at hand
        res["evidence"] = [{**e, "for": [b for a, b in e["for"] if a == k]} for e in evidence
                           if any(a == k for a, _ in e["for"]) or e["id"] in used]
        named = {d["name"] for d in res["data"]}   # data items the atoms use but the model did not list
        for s in res["steps"]:
            for a in s["atoms"]:
                for x in a["inputs"] + a["outputs"]:
                    if x not in named:
                        named.add(x)
                        res["data"].append({"name": x, "description": ""})
        with kb._lock, kb._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO method_atoms VALUES (?,?,?,?)",
                         (pid, m["name"], json.dumps(res), kb.now()))
        results.append(res)
    return results


def build(pid, method, on_status=lambda text: None) -> dict:
    """Atomize one method of a paper again ("Rebuild" in the view)."""
    paper, m = _method(pid, method)
    return _atomize(pid, paper, [m], on_status)[0]


def atomize_paper(pid, on_status=lambda text: None) -> int:
    """The key methods of a paper, one request (none when it has no key method with steps). Returns the count."""
    init_table()
    paper = kb.get_paper(pid)
    methods = key_methods(paper) if paper else []
    if methods and content_labels.needed(pid) and not content_labels.label_paper(pid, on_status):
        print(f"Atomic steps wait for paragraph labels (python content_labels.py list): {paper['title'][:60]}")
        return 0
    if methods:
        _atomize(pid, paper, methods, on_status)
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO atoms_done VALUES (?,?)", (pid, VERSION))
    return len(methods)


def waiting() -> list:
    """Papers whose key methods are not atomized yet (at this VERSION)."""
    init_table()
    with kb._connect() as conn:
        done = {r[0] for r in conn.execute("SELECT paper_id FROM atoms_done WHERE version=?", (VERSION,))}
    return [p["id"] for p in kb.list_papers() if p["id"] not in done and
            (content_labels.model() or not content_labels.needed(p["id"]))]   # else: first its labels (Claude Code)


def atomize_all(on_status=lambda text: None, stop=lambda: False) -> dict:
    """Every paper still waiting (pipeline.atomize_methods). A used-up quota (extractor.QuotaUsedUp) is raised."""
    n = {"papers": 0, "methods": 0}
    for pid in waiting():
        if stop():
            break
        n["methods"] += atomize_paper(pid, on_status)
        n["papers"] += 1
    return n


def renumber(pid, struct) -> int:
    """After a paper was split again: the evidence sentences of all atoms that come from it point at the paragraph and
    sentence numbers of the new split, found by their text. The atoms do not change. Returns how many were not found
    (they keep their old numbers and get "moved": False)."""
    import segments
    init_table()
    sents = [(p["n"], i, t, segments._norm(t)) for p in struct["paragraphs"]
             for i, t in enumerate(segments._para_sentences(p), 1)]
    tabs = tables(pid)
    lost = 0
    with kb._lock, kb._connect() as conn:
        for row in conn.execute("SELECT paper_id, method, json FROM method_atoms WHERE instr(json, ?) > 0",
                                (json.dumps(pid),)).fetchall():   # as JSON writes it (Greek letters are escaped)
            d = json.loads(row[2])
            for e in d["evidence"]:
                if e.get("paper_id") != pid:
                    continue
                if e.get("table"):
                    t = tabs.get(e["section"].removeprefix("Table "))
                    if t:
                        e["para"] = t["para"]
                    continue
                if not e.get("sent"):
                    continue
                key = segments._norm(e["text"])
                hit = next(((n, i) for n, i, _, t in sents if t == key), None) or \
                    next(((n, i) for n, i, t, _ in sents if segments._same_sentence(e["text"], t)), None)
                if hit:
                    e["para"], e["sent"] = hit
                    e.pop("moved", None)
                else:
                    e["moved"] = False
                    lost += 1
            conn.execute("UPDATE method_atoms SET json=? WHERE paper_id=? AND method=?",
                         (json.dumps(d), row[0], row[1]))
    return lost


def forget(pid):
    """A paper removed or read again: its atoms go (they are made again after its extraction)."""
    init_table()
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM method_atoms WHERE paper_id=?", (pid,))
        conn.execute("DELETE FROM atoms_done WHERE paper_id=?", (pid,))


def get(pid, method):
    init_table()
    with kb._connect() as conn:
        # a layer that covers the whole paper answers for the methods it replaced ("covers", import_atoms.py)
        whole = next((r for r in conn.execute("SELECT json FROM method_atoms WHERE paper_id=? AND instr(json, '\"covers\"') > 0",
                                              (pid,)) if method.lower() in (m.lower() for m in json.loads(r[0]).get("covers") or [])), None)
        row = conn.execute("SELECT json FROM method_atoms WHERE paper_id=? AND lower(method)=lower(?)",
                           (pid, method)).fetchone() or whole or \
            conn.execute("SELECT json FROM method_atoms WHERE paper_id=? AND instr(lower(method), lower(?)) > 0",
                         (pid, method)).fetchone()   # part of the name (MCP clients)
    if not row:
        return None
    d = json.loads(row[0])
    d["model"] = d.get("model") or "unknown"   # atoms built before models were recorded
    return d


def listing() -> list:
    """Which methods have an atomic layer: [{"paper_id", "paper", "method", "atoms", "inferred", "created_at",
    "model"}]."""
    init_table()
    with kb._connect() as conn:
        rows = conn.execute("SELECT json, created_at FROM method_atoms ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = json.loads(r[0])
        atoms = [a for s in d["steps"] for a in s["atoms"]]
        out.append({"paper_id": d["paper_id"], "paper": d["paper"], "method": d["method"], "atoms": len(atoms),
                    "inferred": sum(a["basis"] == "inferred" for a in atoms), "created_at": r[1],
                    "model": d.get("model") or "unknown"})
    return out


def subgraph(d) -> dict:
    """The atomic layer as a hypergraph for the view: supernodes (method, steps), atoms (= hyperedges), data items,
    and the incidences (data -> atom for inputs, atom -> data for outputs)."""
    nodes = [{"id": "method", "kind": "method", "label": d["method"]}]
    edges = []
    for s in d["steps"]:
        nodes.append({"id": f"step{s['n']}", "kind": "step", "label": f"Step {s['n']}", "text": s["text"]})
        for a in s["atoms"]:
            nodes.append({"id": a["id"], "kind": "atom", "step": s["n"], **a})
            for x in a["inputs"]:
                edges.append({"from": f"data:{x}", "to": a["id"], "kind": "in"})
            for x in a["outputs"]:
                edges.append({"from": a["id"], "to": f"data:{x}", "kind": "out"})
    for x in d["data"]:
        nodes.append({"id": f"data:{x['name']}", "kind": "data", "label": x["name"], "description": x["description"]})
    return {"nodes": nodes, "edges": edges}
