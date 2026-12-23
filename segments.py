"""Literature layer: the approaches of a project, what each paper offers each approach, and which sections of a
paper serve which approach and role. This layer reads no content beyond abstracts and introductions.

Approach: an ALGORITHM family that produces what the project's goal asks for (e.g. for proposing candidate
reactions that a transition-state search confirms: reactive MD with event detection, enumeration of bond changes on
the molecular graph, reaction templates / rule families, structure-activity ranking of reaction sites, LLM
proposals). The goal is the project's research question (question.py, stored in the questions table); without
one, the problem the papers share. Papers that contribute knowledge (mechanisms, barriers, measured kinetics) are
not approaches of their own: they serve approaches as theory, benchmark or problem. The project's goal is an
algorithm pool that covers ALL approaches, so no approach is left out. A paper may serve several
approaches, and for each one it plays one or more roles (extractor.PAPER_ROLES): method = a usable method or
algorithm for it, benchmark = a usable dataset, benchmark or test protocol, theory = the mechanism or model it rests
on, problem = observations and measurements of the problem it addresses, review = an overview. That gives the
approach x role table (matrix()): which papers offer usable methods, datasets, theory ... for each approach.

structure.py splits a paper into sections (DEO / DoCO rhetorical roles). Per section this module stores:

  1. skip      References, acknowledgements, author information, funding, front matter ... (by the rhetorical
               role or the title, no LLM)
  2. rhetoric  roles from the rhetorical role (Methods -> method, Introduction -> problem, Abstract / Conclusion
               -> every role); approaches from the LLM
  3. llm       Results, Discussion, Appendix and sections without a known role: roles and approaches from the LLM
  4. unneeded  sections whose TITLE clearly shows content that no approach needs (proofs, derivations of known
               results, instrument lists, raw data tables, long surveys of other work); the LLM decides, and when
               unsure keeps the section
All from one LLM request per group of up to GROUP_SIZE papers: titles, abstracts, full introductions, outlines
(section names only) and the citation statements between them (about 1.5 pages per paper).

The concept extraction reads every section that is not skip or unneeded (pipeline.paper_text, when the model gets
text: Claude, OpenAI). New papers are labelled BEFORE their extraction (label_files, stored by file hash until the
paper is in the knowledge base, then adopt()); papers labelled before are labelled again on start (label_all).
Afterwards concept_labels() puts every entity into the approaches of the sections it is mentioned in, so the
methods of each approach form its part of the algorithm pool.

Approaches are added, not replaced: a later group sees the list and adds one only when none fits.
Stored per paper in the segments table: {"version", "complete", "roles", "approaches": {name: [roles]}, "units":
{section n: {"section", "paras": [first, last paragraph n], "roles", "approaches", "how"}}}; the approaches in
segment_approaches.
"""
import json
import re
from collections import Counter

import kb
import structure
from extractor import PAPER_ROLES, UNKNOWN, last_model, model_of

VERSION = 7            # 7: approaches are families, at most 25; 6: neutral prompt (no domain examples), basis described / inferred; 5: approaches are algorithm families for the project's goal (its research question);
                       # 4: approaches (with roles per approach) and unneeded sections; 3 had topics
GROUP_SIZE = 15        # papers per LLM request
INTRO_CHARS = 12000    # an introduction is sent in full up to this length (median about 4500 characters)
# no limit on the approaches of a project: a limit (15, then 25) was filled by the first papers, and approaches later
# papers describe or mention found no room; the algorithm pool should hold all of them. The prompt keeps them families
ROLE_LIST = list(PAPER_ROLES)
RULES = "rules (no LLM)"   # "model" of labels made by rules only

SKIP = {"doco:Bibliography", "doco:FrontMatter", "doco:BackMatter", "deo:Acknowledgements",
        "deo:AuthorContribution", "deo:ExternalResourceDescription", "deo:SupplementaryInformationDescription"}
SKIP_TITLES = re.compile(r"acknowledg|funding|conflicts? of interest|competing interest|author (information|"
                         r"contributions?)|corresponding author|orcid|abbreviations|notes? and references|"
                         r"associated content|declaration of interests?|^(title|authors?|to be cited as|"
                         r"link to (the )?vor|cite this( article)?|how to cite|article information)$", re.I)
ALL = "all"            # summaries: usable by every role
RHETORIC = {           # rhetorical role -> paper roles; None: the LLM decides
    "doco:Abstract": [ALL], "deo:Conclusion": [ALL], "deo:Contribution": [ALL],
    "deo:Introduction": ["problem"], "deo:Motivation": ["problem"], "deo:ProblemStatement": ["problem"],
    "deo:FutureWork": ["problem"], "deo:RelatedWork": ["problem", "review"], "deo:Background": ["problem", "theory"],
    "deo:Materials": ["method"], "deo:Methods": ["method"], "deo:Model": ["method", "theory"],
    "deo:Evaluation": ["benchmark"], "deo:DatasetDescription": ["benchmark"],
    "deo:Results": None, "deo:Discussion": None, "doco:Appendix": None,
}
LABEL_TITLES = re.compile(r"key ?words|graphical abstract|highlights|table of contents", re.I)
KEEP_ALWAYS = {"doco:Abstract", "deo:Introduction", "deo:Conclusion"}   # never "unneeded": they frame the paper


def init_table():
    with kb._lock, kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS segments (paper_id TEXT PRIMARY KEY, json TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS segment_approaches (name TEXT PRIMARY KEY, description TEXT)")
        # the pipeline that reaches the project's goal: ordered stages (assign_stages). An approach can serve
        # several stages (e.g. one that both generates and screens candidates, or a method reused in a later stage):
        # approach <-> stage is many-to-many (segment_approach_stages); approaches of one stage are alternatives
        conn.execute("CREATE TABLE IF NOT EXISTS segment_stages (name TEXT PRIMARY KEY, description TEXT, "
                     "position INTEGER)")
        conn.execute("CREATE TABLE IF NOT EXISTS segment_approach_stages (approach TEXT, stage TEXT, "
                     "PRIMARY KEY (approach, stage))")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(segment_approaches)")}
        if "stage" not in cols:
            conn.execute("ALTER TABLE segment_approaches ADD COLUMN stage TEXT")
        if not conn.execute("SELECT 1 FROM segment_approach_stages LIMIT 1").fetchone():   # from the old 1:1 column
            conn.execute("INSERT OR IGNORE INTO segment_approach_stages (approach, stage) "
                         "SELECT name, stage FROM segment_approaches WHERE stage IS NOT NULL AND stage != ''")
        if "basis" not in cols:   # "described": a library sentence describes the procedure; "inferred": the model
            conn.execute("ALTER TABLE segment_approaches ADD COLUMN basis TEXT")   # inferred it from mechanisms etc.
        # provenance: the exact LLM that named an approach / a stage / chose an evidence sentence (NULL: stored
        # before models were recorded, shown as "unknown")
        for table in ("segment_approaches", "segment_stages"):
            if "model" not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN model TEXT")
        conn.execute("CREATE TABLE IF NOT EXISTS segments_pending (file_hash TEXT PRIMARY KEY, json TEXT)")
        # the sentences an approach comes from: kind "defines" (a sentence that describes or names the algorithm)
        # or "serves" (a sentence of a paper that shows how the paper serves the approach); paper_key is the paper
        # id, or the file hash while the paper is not in the knowledge base yet; para = paragraph n, sent = 1-based
        # sentence number in it (structure.py)
        conn.execute("CREATE TABLE IF NOT EXISTS approach_evidence (approach TEXT, paper_key TEXT, kind TEXT, "
                     "para INTEGER, sent INTEGER, text TEXT, PRIMARY KEY (approach, paper_key, kind, para, sent))")
        if "model" not in {r[1] for r in conn.execute("PRAGMA table_info(approach_evidence)")}:
            conn.execute("ALTER TABLE approach_evidence ADD COLUMN model TEXT")


def get(pid):
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT json FROM segments WHERE paper_id=?", (pid,)).fetchone()
    seg = json.loads(row["json"]) if row else None
    return seg if seg and seg.get("version") == VERSION else None


def approaches():
    """[{"name", "description", "stages" (all stages it serves, in pipeline order), "stage" (the first of them),
    "basis", "model"}]."""
    init_table()
    with kb._connect() as conn:
        links = {}
        for r in conn.execute("SELECT l.approach, l.stage FROM segment_approach_stages l "
                              "JOIN segment_stages s ON s.name = l.stage ORDER BY s.position"):
            links.setdefault(r["approach"], []).append(r["stage"])
        rows = conn.execute("SELECT name, description, basis, model FROM segment_approaches ORDER BY rowid").fetchall()
    return [{**dict(r), "stages": links.get(r["name"], []), "stage": (links.get(r["name"]) or [None])[0],
             "model": r["model"] or UNKNOWN} for r in rows]


def stages():
    """The pipeline stages of the project in order: [{"name", "description", "position", "model"}]."""
    init_table()
    with kb._connect() as conn:
        return [{**dict(r), "model": r["model"] or UNKNOWN} for r in conn.execute(
            "SELECT name, description, position, model FROM segment_stages ORDER BY position")]


STAGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["stages", "assign"], "properties": {
    "stages": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                          "required": ["name", "description"],
                                          "properties": {"name": {"type": "string"}, "description": {"type": "string"}}}},
    "assign": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                                          "required": ["approach", "stages"],
                                          "properties": {"approach": {"type": "string"},
                                                         "stages": {"type": "array", "items": {"type": "string"}}}}}}}


def assign_stages(on_status=lambda text: None, redo=False) -> int:
    """Give every approach without a stage the stages it serves (1 LLM request, LAYER_MODEL; nothing when all have
    one): the ordered stages of the pipeline that reaches the project's goal (e.g. generate candidates -> screen ->
    validate -> derive rates -> compare with experiments), existing stages kept, new ones only when none fits. An
    approach may serve one stage or several; approaches of one stage are parallel alternatives. redo: assign all
    approaches again (existing stage names kept). Returns the number of approaches assigned."""
    from extractor import generate_text
    apps, old = approaches(), stages()
    names = {s["name"] for s in old}
    todo = apps if redo else [a for a in apps if not a["stages"]]
    if not todo:
        return 0
    goal = project_goal()
    prompt = (
        "A research project builds an algorithm pool to reach its goal. " +
        (f"Goal (research question):\n{goal}\n\n" if goal else "") +
        "Its approaches (algorithm families found in the literature) are listed below. Arrange them as a PIPELINE: "
        "the ordered stages one runs to reach the goal, as the goal and the approaches' descriptions imply (as many as "
        "needed, usually 3-6), each with a short name and a one-sentence description, in execution order. Derive the "
        "stages from the goal and the approaches only, not from a standard scheme. Approaches that are alternatives to "
        "each other (one could "
        "use one instead of the other) belong to the SAME stage; an approach that consumes another's output belongs "
        "to a later stage. Assign every approach to EVERY stage it serves, by the stages' exact names: usually one, "
        "but an approach that does the work of two stages, or that is used again in a later stage, gets all of them; "
        "do not add a stage to an approach only because it is related to that stage.\n" +
        ("Keep these existing stages with their exact names and order; add a stage only if an approach fits none:\n" +
         "\n".join(f"{s['position']}. {s['name']}: {s['description']}" for s in old) + "\n" if old else "") +
        "\nApproaches:\n" + "\n".join(f"- {a['name']}: {a['description']}" +
                                       (f" [stages: {', '.join(a['stages'])}]" if a["stages"] and not redo else "")
                                       for a in apps))
    on_status(f"Arranging {len(apps)} approaches into pipeline stages (1 LLM request)...")
    out = json.loads(generate_text(prompt, json_schema=STAGE_SCHEMA, timeout_ms=180_000, task="layer"))
    used = last_model()
    # existing stages keep the model that named them; a stored "unknown" stays NULL
    old_model = {s["name"]: (s["model"] if s["model"] != UNKNOWN else None) for s in old}
    new_stages = [s for s in out["stages"] if s["name"].strip()]
    order = [s["name"] for s in old] + [s["name"] for s in new_stages if s["name"] not in names]
    desc = {s["name"]: s["description"] for s in old} | {s["name"]: s["description"] for s in new_stages
                                                         if s["name"] not in names}
    valid = set(order)
    n = 0
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM segment_stages")
        conn.executemany("INSERT INTO segment_stages (name, description, position, model) VALUES (?,?,?,?)",
                         [(name, desc.get(name, ""), i + 1, old_model[name] if name in old_model else used)
                          for i, name in enumerate(order)])
        todo_names = {t["name"] for t in todo}
        for a in out["assign"]:
            got = [st for st in a["stages"] if st in valid]
            if got and a["approach"] in todo_names:
                conn.execute("DELETE FROM segment_approach_stages WHERE approach=?", (a["approach"],))
                conn.executemany("INSERT OR IGNORE INTO segment_approach_stages (approach, stage) VALUES (?,?)",
                                 [(a["approach"], st) for st in got])
                conn.execute("UPDATE segment_approaches SET stage=? WHERE name=?", (got[0], a["approach"]))
                n += 1
        conn.execute("DELETE FROM segment_approach_stages WHERE stage NOT IN (SELECT name FROM segment_stages)")
    kb.changes["n"] += 1
    return n


def _store(pid, seg):
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO segments VALUES (?,?)", (pid, json.dumps(seg, ensure_ascii=False)))
    kb.changes["n"] += 1


def pending(file_hash):
    """The labels of a paper that is being processed (labelled before its extraction), or None."""
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT json FROM segments_pending WHERE file_hash=?", (file_hash,)).fetchone()
    seg = json.loads(row["json"]) if row else None
    return seg if seg and seg.get("version") == VERSION else None


def adopt(file_hash, pid):
    """The paper is in the knowledge base now: its labels move from segments_pending to segments."""
    seg = pending(file_hash)
    if seg:
        _store(pid, seg)
        with kb._lock, kb._connect() as conn:
            conn.execute("DELETE FROM segments_pending WHERE file_hash=?", (file_hash,))
            conn.execute("DELETE FROM approach_evidence WHERE paper_key=?", (pid,))
            conn.execute("UPDATE approach_evidence SET paper_key=? WHERE paper_key=?", (pid, file_hash))


def _reset_outdated():
    """Labels of an older VERSION are redone from scratch: their approaches (and the sentences behind them) were
    defined by other rules, so they are not offered to the new labelling as existing approaches."""
    with kb._connect() as conn:
        versions = {json.loads(r[0]).get("version") for r in conn.execute("SELECT json FROM segments")} | \
                   {json.loads(r[0]).get("version") for r in conn.execute("SELECT json FROM segments_pending")}
    if versions and VERSION not in versions:
        with kb._lock, kb._connect() as conn:
            conn.execute("DELETE FROM segment_approaches")
            conn.execute("DELETE FROM approach_evidence")
            conn.execute("DELETE FROM segment_stages")
            conn.execute("DELETE FROM segment_approach_stages")


# ---------- Steps 1 and 2: by rule ----------

def by_rule(struct) -> dict:
    """{section n: {"section", "paras", "roles", "approaches", "how"}} for every section with text; "how" is skip /
    rhetoric / llm (the LLM still has to give it roles)."""
    paras = {}
    for p in struct.get("paragraphs", []):
        paras.setdefault(p["section"], []).append((p["n"], len(p.get("text") or "")))
    out = {}
    for s in struct.get("sections", []):
        ps = paras.get(s["n"])
        if not ps or not sum(c for _, c in ps):
            continue
        whole = {"section": s["n"], "paras": [ps[0][0], ps[-1][0]], "approaches": []}
        roles = s.get("roles") or []
        if any(r in SKIP for r in roles) or SKIP_TITLES.search(s["title"]):
            out[str(s["n"])] = {**whole, "roles": [], "how": "skip"}
            continue
        mapped = [RHETORIC.get(r) for r in roles if r in RHETORIC]
        if mapped and all(m is not None for m in mapped):
            out[str(s["n"])] = {**whole, "roles": list(dict.fromkeys(x for m in mapped for x in m)), "how": "rhetoric"}
            continue
        out[str(s["n"])] = {**whole, "roles": [], "how": "llm"}   # Results / Discussion / unknown: the LLM decides
    return out


# ---------- Step 3: one LLM request per group of related papers (titles, abstracts, introductions, outlines) ----------

def _chars(struct, unit):
    a, b = unit["paras"]
    return sum(len(p.get("text") or "") for p in struct["paragraphs"]
               if a <= p["n"] <= b and p["section"] == unit["section"])


def _text_of(struct, role, limit):
    secs = {s["n"] for s in struct["sections"] if role in (s.get("roles") or [])}
    text = " ".join(p["text"] for p in struct["paragraphs"] if p["section"] in secs and p["kind"] == "paragraph")
    return text[:limit]


FRAMING = ("doco:Abstract", "deo:Introduction", "deo:RelatedWork", "deo:Background")   # where approaches are named


def _numbered(struct, i, limit):
    """The sentences of the abstract, introduction, related work and background, each with an id [Pi.n.k]
    (paragraph n, sentence k): what the LLM reads and cites as evidence. Returns (lines, {id: (n, k, text)})."""
    secs = {s["n"]: s for s in struct["sections"] if set(s.get("roles") or []) & set(FRAMING)}
    order = lambda p: (0 if "doco:Abstract" in (secs[p["section"]].get("roles") or []) else 1, p["n"])
    paras = sorted((p for p in struct["paragraphs"] if p["section"] in secs and p["kind"] == "paragraph"), key=order)
    lines, ids, size = [], {}, 0
    for p in paras:
        for k, (a, b) in enumerate(p.get("sentences") or [(0, len(p["text"]))], 1):
            text = re.sub(r"\s+", " ", p["text"][a:b]).strip()
            if len(text) < 15:
                continue
            if size + len(text) > limit:
                return lines, ids
            sid = f"P{i}.{p['n']}.{k}"
            ids[sid] = (p["n"], k, text)
            lines.append(f"    [{sid}] {text}")
            size += len(text)
    return lines, ids


def paper_groups(pids):
    """Groups of at most GROUP_SIZE papers that belong together: Louvain over the citations between them and the
    works they both cite (bibliographic coupling); small groups are merged so one request can compare papers."""
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(pids)
    cites = {}
    for e in kb.get_graph()["edges"]:
        if e["relation"] == "cites":
            cites.setdefault(e["source"], set()).add(e["target"])
    for a in pids:
        for b in pids:
            if a < b:
                w = (b in cites.get(a, ())) + (a in cites.get(b, ())) + \
                    0.3 * len(cites.get(a, set()) & cites.get(b, set()))
                if w:
                    g.add_edge(a, b, weight=w)
    groups = []
    for c in nx.community.louvain_communities(g, seed=42, weight="weight"):
        c = sorted(c)
        groups += [c[i:i + GROUP_SIZE] for i in range(0, len(c), GROUP_SIZE)]
    groups.sort(key=len)
    merged = []
    for grp in groups:
        if merged and len(merged[-1]) + len(grp) <= GROUP_SIZE:
            merged[-1] += grp
        else:
            merged.append(list(grp))
    return merged


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["new_approaches", "papers", "sections"],
          "properties": {
              "new_approaches": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False,
                  "required": ["name", "description", "evidence", "basis"],
                  "properties": {"name": {"type": "string"}, "description": {"type": "string"},
                                 "basis": {"type": "string", "enum": ["described", "inferred"]},
                                 "evidence": {"type": "array", "items": {"type": "string"},
                                              "description": "ids Pn.a.b of the sentences that describe or name "
                                                             "this algorithm"}}}},
              "papers": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["p", "roles", "approaches"],
                  "properties": {
                      "p": {"type": "integer"},
                      "roles": {"type": "array", "items": {"type": "string", "enum": ROLE_LIST}},
                      "approaches": {"type": "array", "items": {
                          "type": "object", "additionalProperties": False,
                          "required": ["approach", "roles", "evidence"],
                          "properties": {"approach": {"type": "string"},
                                         "roles": {"type": "array",
                                                   "items": {"type": "string", "enum": ROLE_LIST}},
                                         "evidence": {"type": "array", "items": {"type": "string"},
                                                      "description": "ids Pn.a.b of this paper's sentences that "
                                                                     "show how it serves the approach"}}}}}}},
              "sections": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False,
                  "required": ["p", "s", "roles", "approaches", "unneeded"],
                  "properties": {"p": {"type": "integer"},
                                 "s": {"type": "integer", "description": "the N of sN in the outline"},
                                 "roles": {"type": "array", "items": {"type": "string", "enum": ROLE_LIST}},
                                 "approaches": {"type": "array", "items": {"type": "string"}},
                                 "unneeded": {"type": "boolean"}}}}}}


def _statements(group):
    """Citation statements between the papers of a group (paper ids in the knowledge base): 'P2 -> P5: ...'."""
    index = {pid: i for i, pid in enumerate(group)}
    out = []
    for n in kb.get_graph()["nodes"]:
        if n["id"] not in index:
            continue
        for src, note in (n.get("ref_notes") or {}).items():
            if src in index:
                types = Counter(t for c in note.get("contexts") or [] for t in c.get("cito") or [])
                if types:
                    out.append(f"P{index[src]} -> P{index[n['id']]}: " +
                               ", ".join(f"{t} ({k})" for t, k in types.most_common(3)))
    return out


def project_goal() -> str:
    """The project's research question(s) (question.py stores them in the questions table): the goal the approaches
    serve. Empty when the project has none."""
    try:
        with kb._connect() as conn:
            rows = conn.execute("SELECT text FROM questions ORDER BY id").fetchall()
    except Exception:   # no questions table yet
        return ""
    return "\n".join(f"- {r['text'].strip()}" for r in rows if (r["text"] or "").strip())


def label_group(group, structs, rules, title_of, on_status=lambda text: None, statements=True):
    """One LLM request: the approaches, and per paper its roles and what it offers each approach, per section its
    approaches, roles and whether it is needed, from titles, abstracts, introductions and section names.
    group: keys (paper ids, or file hashes of papers not in the knowledge base yet). Returns
    {key: {"roles", "approaches": {name: [roles]}, "units": {section n: {...}}}} and stores new approaches."""
    from extractor import generate_text
    vocab = approaches()
    lines, sids = [], {}   # sentence id -> (paper key, paragraph n, sentence k, text)
    for i, key in enumerate(group):
        st = structs[key]
        lines.append(f"\n[P{i}] {title_of(key)}")
        numbered, ids = _numbered(st, i, INTRO_CHARS + 3000)
        sids.update({sid: (key, *v) for sid, v in ids.items()})
        lines.append("  Abstract, introduction, related work (sentence ids [Pn.a.b]):")
        lines += numbered or ["    (none found)"]
        lines.append("  Outline:")
        for n, r in rules[key].items():
            if r["how"] == "skip":
                continue
            s = st["sections"][r["section"]]
            names = ", ".join(structure.ROLE_NAMES.get(x, x) for x in s.get("roles") or []) or "no known role"
            lines.append(f"    s{n} {s['number']} {s['title']} [{names}; {_chars(st, r)} characters]")
    stmts = _statements(group) if statements else []
    roles = "; ".join(f"{k} = {v}" for k, v in PAPER_ROLES.items())
    goal = project_goal()
    prompt = (
        "Below are related papers of one research project: titles, abstracts, introductions and outlines (section "
        "names sN with their rhetorical roles). The project builds an algorithm pool: the algorithms that can "
        "produce what its goal asks for.\n\n" +
        (f"Goal of the project (its research question):\n{goal}\n\n" if goal else
         "The project has no stated goal: take the research problem these papers share as the goal.\n\n") +
        "1. Approaches: the different ALGORITHM families that produce what the goal asks for - procedures one could "
        "run to reach the goal, as THESE papers describe or name them. Take them only from the sentences below, not "
        "from your own knowledge of the field. An approach is a procedure (inputs, steps, output), NOT a research "
        "field, a mechanism or a kind of knowledge: papers that only measure or compute mechanisms, properties or "
        "rates are not approaches of their own - they serve the approaches that use their knowledge (as theory) or "
        "that can be tested against their data (as benchmark). Include algorithm families the papers only review or "
        "mention as alternatives. Use the existing approaches below where they fit; add one (new_approaches: short "
        "name, one-sentence description of the procedure) only when none fits. An approach is a FAMILY: variants of "
        "the same procedure (other parameters, levels of theory, input data or target property) belong to one "
        "approach, not to one each. There is no limit on the number: every algorithm family these papers describe "
        "or mention belongs in the pool. For every new approach give as evidence the ids [Pn.a.b] of 1-4 sentences below "
        "that describe or name this procedure (prefer sentences that cite the works using it); an approach without "
        "such a sentence is not added. basis: \"described\" when at least one of these sentences describes the "
        "procedure being run (what it takes, what it does, what it yields), \"inferred\" when the sentences only "
        "describe a mechanism, a result or a property from which you inferred the procedure.\n"
        "2. papers: for every paper Pn its roles (one or more, the main role first; " + roles + ") and, for every "
        "approach it serves (several are common), the roles it plays FOR THAT approach: method = it offers a usable "
        "method, algorithm or procedure for it; benchmark = a usable dataset, benchmark or test protocol; theory = "
        "the mechanism or model the approach rests on; problem = observations and measurements of the problem it "
        "addresses; review = an overview of it. A mechanism study usually serves several approaches with theory "
        "and problem. Judge the papers against each other: the paper that proposes a method has the method role, a "
        "paper that only applies it does not. For every approach a paper serves give as evidence the ids of 1-3 of "
        "THAT paper's sentences that show it (e.g. \"we use reactive MD to ...\", \"rate constants were "
        "measured ...\"); only ids that appear below.\n"
        "3. sections: for every section sN of every paper (s = N): the approaches it is about (empty if it is about "
        "the whole paper), the roles it serves (problem = observations and measurements, theory = mechanism or "
        "model, method = how something is made, measured or computed, benchmark = data or comparisons meant for "
        "reuse, review = overview of other work; a general title such as \"Results and Discussion\" serves the "
        "paper's own roles), and unneeded = true ONLY when its title clearly shows content that no approach needs "
        "for building the algorithm pool: proofs of theorems or lemmas, derivations of known results, lists of "
        "instruments and suppliers, raw data tables, notation, long surveys of other work. Sections that define a "
        "method, its equations or steps, the materials used, data, experiments or results are always needed; when "
        "unsure, unneeded = false. A data or code availability statement is needed (it says where datasets are). "
        "A short label such as Keywords or Graphical abstract over thousands of characters is a mis-detected "
        "heading with body text under it: needed.\n"
        "Use approach names exactly as listed or as you add them.\n\n"
        "Existing approaches:\n" + ("\n".join(f"- {t['name']}: {t['description']}" for t in vocab) or "(none yet)") +
        ("\n\nCitation statements between these papers:\n" + "\n".join(stmts) if stmts else "") +
        "\n" + "\n".join(lines))
    on_status(f"Finding the approaches and labelling the sections of {len(group)} papers (1 LLM request)...")
    out = json.loads(generate_text(prompt, json_schema=SCHEMA, timeout_ms=300_000, task="layer"))
    used = last_model()   # provenance of the approaches, labels and evidence sentences of this request
    names = {t["name"] for t in vocab}
    valid = lambda ids: [sids[x.strip(" []")] for x in ids if x.strip(" []") in sids]
    # a new approach needs at least one real sentence behind it
    new = [t for t in out["new_approaches"] if t["name"] and t["name"] not in names and valid(t.get("evidence", []))]
    if new:
        with kb._lock, kb._connect() as conn:
            conn.executemany("INSERT OR IGNORE INTO segment_approaches (name, description, basis, model) "
                             "VALUES (?,?,?,?)",
                             [(t["name"], t["description"], t.get("basis") or "inferred", used) for t in new])
    known = names | {t["name"] for t in new}
    keep = lambda xs: [x for x in dict.fromkeys(xs) if x in known]
    result = {key: {"roles": [], "approaches": {}, "units": {}, "model": used} for key in group}
    rows = [(t["name"], key, "defines", n, k, text, used) for t in new for key, n, k, text in valid(t["evidence"])]
    for p in out["papers"]:
        if 0 <= p["p"] < len(group):
            paper = result[group[p["p"]]]
            paper["roles"] = list(dict.fromkeys(p["roles"]))
            for a in p["approaches"]:
                if a["approach"] in known:
                    paper["approaches"].setdefault(a["approach"], [])
                    paper["approaches"][a["approach"]] = list(dict.fromkeys(paper["approaches"][a["approach"]] + a["roles"]))
                    rows += [(a["approach"], key, "serves", n, k, text, used)
                             for key, n, k, text in valid(a.get("evidence", []))
                             if key == group[p["p"]]]   # only the paper's own sentences
    # the papers of this group were labelled again: their "serves" sentences too. "defines" sentences stay: they
    # define approaches that stay in the vocabulary (and discover.recommended reads the works they cite)
    with kb._lock, kb._connect() as conn:
        conn.executemany("DELETE FROM approach_evidence WHERE paper_key=? AND kind='serves'", [(key,) for key in group])
        conn.executemany("INSERT OR IGNORE INTO approach_evidence (approach, paper_key, kind, para, sent, text, model) "
                         "VALUES (?,?,?,?,?,?,?)", rows)
    for s in out["sections"]:
        if not 0 <= s["p"] < len(group):
            continue
        key, n = group[s["p"]], str(s["s"])
        rule = rules[key].get(n)
        if not rule or rule["how"] == "skip":
            continue
        sec_roles = set(structs[key]["sections"][rule["section"]].get("roles") or [])
        # never for the abstract, introduction or conclusion, nor for a long section under a label-like title (a
        # mis-detected heading: "Keywords" over pages of body text)
        unneeded = bool(s["unneeded"]) and not sec_roles & KEEP_ALWAYS and not (
            LABEL_TITLES.search(structs[key]["sections"][rule["section"]]["title"]) and _chars(structs[key], rule) > 1500)
        result[key]["units"][n] = {
            # rule roles stay; the LLM gives roles where the rhetorical role says nothing
            "roles": rule["roles"] if rule["how"] == "rhetoric" else list(dict.fromkeys(s["roles"])),
            "approaches": keep(s["approaches"]),
            "how": "unneeded" if unneeded else rule["how"]}
    for paper in result.values():   # a section without roles serves the roles of its paper
        for u in paper["units"].values():
            u["roles"] = u["roles"] or paper["roles"]
    return result


def _merge(rules, got):
    """Rule labels of a paper plus what the LLM gave (got may be None: rule labels only)."""
    units = {k: dict(r) for k, r in rules.items()}
    for k, r in (got or {}).get("units", {}).items():
        if k in units:
            units[k].update(r)
    for r in units.values():   # a section the LLM left out serves the paper's roles
        if got and r["how"] == "llm" and not r["roles"]:
            r["roles"] = got["roles"]
    # model: the LLM that labelled the paper; RULES when only the rule labels are there (no LLM answer yet)
    return {"version": VERSION, "complete": bool(got), "roles": (got or {}).get("roles", []),
            "approaches": (got or {}).get("approaches", {}), "units": units,
            "model": ((got or {}).get("model") or UNKNOWN) if got else RULES}


def _run(groups, structs, rules, title_of, on_status, statements):
    labelled, counts = {}, {"requests": 0, "failed": 0}
    for group in groups:
        try:
            labelled.update(label_group(group, structs, rules, title_of, on_status, statements))
            counts["requests"] += 1
        except Exception as e:
            print(f"Sections not labelled ({type(e).__name__}: {str(e)[:150]})")
            counts["failed"] += 1
            if counts["failed"] >= 2:
                break
    return labelled, counts


def label_all(on_status=lambda text: None, llm=True) -> dict:
    """Label the papers of the knowledge base without a current literature layer: rules for all of them, then one
    LLM request per group. Returns counts. Papers whose LLM step failed keep the rule labels and are tried again
    on the next run."""
    init_table()
    _reset_outdated()
    todo, structs, rules, old = [], {}, {}, {}
    for p in kb.list_papers():
        seg = get(p["id"])
        if seg and (seg.get("complete") or not llm):
            continue
        old[p["id"]] = seg
        st = kb.get_structure(p["id"])
        if not st or not st.get("sections"):
            continue
        todo.append(p["id"])
        structs[p["id"]] = st
        rules[p["id"]] = by_rule(st)
    counts = {"papers": len(todo), "requests": 0, "failed": 0}
    if not todo:
        return counts
    titles = {p["id"]: p["title"] for p in kb.list_papers()}
    labelled = {}
    if llm:
        labelled, c = _run(paper_groups(todo), structs, rules, titles.get, on_status, True)
        counts.update(c)
    for pid in todo:
        if pid not in labelled and (old.get(pid) or {}).get("approaches"):
            continue   # labelled before, asked again (relabel_all) and the request failed: the labels stay
        _store(pid, _merge(rules[pid], labelled.get(pid)))
    if llm and labelled:
        _stages_quietly(on_status)
    return counts


def _stages_quietly(on_status):
    """New approaches get their pipeline stage; a failed request is tried again on the next run."""
    try:
        assign_stages(on_status)
    except Exception as e:
        print(f"Approach stages not assigned ({type(e).__name__}: {str(e)[:150]})")


def relabel_all() -> int:
    """Have label_all read every paper again, with the current approaches as the vocabulary (for example after
    the limit on approaches was dropped: approaches the papers mention that found no room before). The labels stay until
    their new request succeeds. Returns the number of papers marked."""
    init_table()
    n = 0
    for p in kb.list_papers():
        seg = get(p["id"])
        if seg and seg.get("complete"):
            seg["complete"] = False
            _store(p["id"], seg)
            n += 1
    return n


def without_method() -> list:
    """Approaches no paper of the project offers a method for (no paper has the role "method" for them): the
    algorithm pool knows of them from the papers' sentences, but has nothing to run yet."""
    has = set()
    for p in kb.list_papers():
        for name, roles in ((get(p["id"]) or {}).get("approaches") or {}).items():
            if "method" in roles:
                has.add(name)
    return [a["name"] for a in approaches() if a["name"] not in has]


def label_files(items, on_status=lambda text: None) -> dict:
    """Label papers that are not in the knowledge base yet, before their extraction: items {file hash: {"title",
    "struct"}}. Stored in segments_pending (adopt() moves them once the paper is stored). Returns {hash: labels}."""
    init_table()
    _reset_outdated()
    keys = [h for h, it in items.items() if it.get("struct") and it["struct"].get("sections")]
    structs = {h: items[h]["struct"] for h in keys}
    rules = {h: by_rule(structs[h]) for h in keys}
    groups = [keys[i:i + GROUP_SIZE] for i in range(0, len(keys), GROUP_SIZE)]
    labelled, _ = _run(groups, structs, rules, lambda h: items[h].get("title") or "", on_status, False)
    out = {}
    with kb._lock, kb._connect() as conn:
        for h in keys:
            out[h] = _merge(rules[h], labelled.get(h))
            conn.execute("INSERT OR REPLACE INTO segments_pending VALUES (?,?)",
                         (h, json.dumps(out[h], ensure_ascii=False)))
    if labelled:
        _stages_quietly(on_status)
    return out


# ---------- Reading ----------

def _norm(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _words(text):
    return set(re.findall(r"[a-z0-9]{3,}", (text or "").lower()))


def _same_sentence(a, b) -> bool:
    """The same sentence read by two parsers (structure.py and citations.py differ in spaces, hyphens, markers):
    one contains the start of the other, or they share most of their words."""
    ka, kb_ = _norm(a), _norm(b)
    if not ka or not kb_:
        return False
    if ka[:60] in kb_ or kb_[:60] in ka:
        return True
    wa, wb = _words(a), _words(b)
    return len(wa) >= 5 and len(wb) >= 5 and len(wa & wb) / min(len(wa), len(wb)) >= 0.8


def renumber_evidence(pid, struct) -> int:
    """After a paper was parsed again: point its evidence sentences (approach_evidence) at the paragraph and
    sentence numbers of the new structure, found by their text. Sentences not found keep their old numbers."""
    init_table()
    sents = [(p["n"], i, t) for p in struct.get("paragraphs", []) for i, t in enumerate(_para_sentences(p), 1)]
    moved = 0
    with kb._lock, kb._connect() as conn:
        rows = conn.execute("SELECT rowid, para, sent, text FROM approach_evidence WHERE paper_key=?", (pid,)).fetchall()
        for rowid, para, sent, text in rows:
            hit = next(((n, i) for n, i, t in sents if _same_sentence(text, t)), None)
            if hit and hit != (para, sent):
                conn.execute("UPDATE OR IGNORE approach_evidence SET para=?, sent=? WHERE rowid=?", (*hit, rowid))
                moved += 1
    return moved


def carry(pid, seg, old, new) -> dict:
    """After a paper was split again (kb.set_structure drops its section labels): the labels seg of the old split on the
    sections of the new one, no LLM. The labels of the whole paper stay. A new section gets the labels of the old
    sections its text comes from (those with at least a quarter of it, the largest first: the quarter is our own value,
    no source); what the rules say from its title stays."""
    if not seg:
        return {}
    grams = lambda t: {tuple(w[i:i + 4]) for w in [re.findall(r"\w+", (t or "").lower())] for i in range(max(1, len(w) - 3))}
    where = {}
    for p in old["paragraphs"]:
        if str(p["section"]) in seg.get("units", {}):
            for g in grams(p.get("text")):
                where.setdefault(g, str(p["section"]))
    votes = {}
    for p in new["paragraphs"]:
        for g in grams(p.get("text")):
            if g in where:
                votes.setdefault(str(p["section"]), Counter())[where[g]] += 1
    units = by_rule(new)
    for n, u in units.items():
        got = votes.get(n) or Counter()
        total = sum(got.values())
        olds = [seg["units"][o] for o, c in got.most_common() if c >= total / 4 and seg["units"][o]["how"] != "skip"]
        if u["how"] == "skip" or not olds:
            if u["how"] == "llm":
                u["roles"] = seg["roles"]   # as in _merge: a section without its own labels serves the paper's roles
            continue
        u["approaches"] = list(dict.fromkeys(a for o in olds for a in o["approaches"]))
        if u["how"] == "llm":
            u["roles"] = list(dict.fromkeys(r for o in olds for r in o["roles"]))
            u["how"] = olds[0]["how"]
    out = {**seg, "units": units}
    _store(pid, out)
    return out


def _para_sentences(para) -> list:
    return [re.sub(r"\s+", " ", para["text"][a:b]).strip() for a, b in para.get("sentences") or []]


def evidence(approach=None) -> list:
    """The sentences behind the approaches - a citation graph whose nodes are sentences: per sentence its approach,
    kind (defines / serves), paper, page, position, text, and the works it cites (from the paper's citation
    contexts, citations.py: title, whether that work is in the knowledge base). Papers not stored yet are left out."""
    init_table()
    with kb._connect() as conn:
        q = "SELECT * FROM approach_evidence" + (" WHERE approach=?" if approach else "") + \
            " ORDER BY approach, kind, paper_key, para, sent"
        rows = [dict(r) for r in conn.execute(q, (approach,) if approach else ())]
        in_kb = {r["id"]: r["title"] for r in conn.execute("SELECT id, title FROM papers")}
    out, papers = [], {}
    for r in rows:
        if r["paper_key"] not in in_kb:
            continue
        if r["paper_key"] not in papers:
            paper = kb.get_paper(r["paper_key"])
            papers[r["paper_key"]] = (paper["metadata"].get("references") or [], kb.get_structure(r["paper_key"]) or {})
        refs, st = papers[r["paper_key"]]
        para = next((p for p in st.get("paragraphs", []) if p["n"] == r["para"]), None)
        # the sentence itself, and its neighbours in the paragraph: a sentence that names an algorithm often has
        # its citation in the next or previous sentence ("X explores ... . It was applied to Y [12].")
        sents = [p_text for p_text in _para_sentences(para)] if para else []
        own = r["text"]
        k = r["sent"] - 1
        near = [sents[j] for j in (k - 1, k + 1) if 0 <= j < len(sents)] if sents else []
        cites, seen = [], set()
        for text, how in [(own, "sentence")] + [(t, "nearby") for t in near]:
            for ref in refs:   # this paper's citing sentences (citation contexts) that are this sentence
                if ref.get("title") in seen:
                    continue
                if any(_same_sentence(text, c.get("text")) for c in ref.get("contexts") or []):
                    seen.add(ref.get("title"))
                    cites.append({"title": ref.get("title"), "year": ref.get("year"), "doi": ref.get("doi"),
                                  "in_kb": kb.node_id("paper", ref.get("title") or "") in in_kb, "via": how})
        sec = st["sections"][para["section"]] if para and para["section"] is not None else None
        out.append({"approach": r["approach"], "kind": r["kind"], "paper_id": r["paper_key"],
                    "paper": in_kb[r["paper_key"]], "section": (sec or {}).get("title", ""),
                    "page": (min(x["page"] for x in para["parts"]) + 1) if para and para.get("parts") else None,
                    "paragraph": r["para"], "sentence": r["sent"], "text": r["text"], "cites": cites,
                    "model": r.get("model") or UNKNOWN})
    return out


def needed(seg) -> set:
    """Section numbers whose text the concept extraction reads: everything but skip and unneeded."""
    return {r["section"] for r in seg["units"].values() if r["how"] not in ("skip", "unneeded")}


def units_for(pid, role=None, approach=None) -> list:
    """The sections of a paper that serve a role and / or an approach (summaries serve every role): [unit dict]."""
    seg = get(pid)
    if not seg:
        return []
    out = []
    for key, r in seg["units"].items():
        if r["how"] in ("skip", "unneeded"):
            continue
        if role and not (role in r["roles"] or ALL in r["roles"]):
            continue
        if approach and r["approaches"] and approach not in r["approaches"]:
            continue
        out.append({"key": key, **r})
    return sorted(out, key=lambda u: u["paras"][0])


def text_for(pid, units, captions=True) -> list:
    """The paragraphs (and figure captions) of these sections: [paragraph dict] in reading order."""
    st = kb.get_structure(pid) or {"paragraphs": []}
    keep = {}
    for u in units:
        keep.update((n, u["section"]) for n in range(u["paras"][0], u["paras"][1] + 1))
    return [p for p in st["paragraphs"] if p["n"] in keep and (
        p["kind"] == "paragraph" and p["section"] == keep[p["n"]] or captions and p["kind"] == "caption")]


def for_paper(pid) -> dict | None:
    """The literature layer of a paper for the UI: its roles, what it offers each approach, and the labels of
    every section."""
    seg = get(pid)
    if not seg:
        return None
    by_section = {}
    for key, r in seg["units"].items():
        by_section.setdefault(r["section"], []).append({"key": key, "roles": r["roles"], "approaches": r["approaches"],
                                                        "how": r["how"], "paras": r["paras"]})
    return {"roles": seg["roles"], "approaches": seg["approaches"], "complete": seg.get("complete", False),
            "sections": by_section, "model": model_of(seg)}


def concept_labels(pid) -> dict:
    """Roles and approaches of the entities of a paper, from the sections they are mentioned in (extract first,
    sort afterwards): {entity id: {"roles": [...], "approaches": [...]}}. Mentions in skipped sections add nothing;
    in the abstract, conclusion or a section about the whole paper they add the paper's roles and approaches."""
    seg = get(pid)
    if not seg:
        return {}
    with kb._connect() as conn:
        rows = conn.execute("SELECT ref, loc_json FROM mentions WHERE paper_id=?", (pid,)).fetchall()
    out = {}
    for r in rows:
        sec = ((json.loads(r["loc_json"] or "{}").get("pos") or {}).get("section"))
        u = seg["units"].get(str(sec))
        if not u or u["how"] == "skip":
            continue
        d = out.setdefault(r["ref"], {"roles": Counter(), "approaches": Counter()})
        summary = ALL in u["roles"]   # abstract / conclusion: what the paper as a whole is about
        d["roles"].update(seg["roles"] if summary else u["roles"])
        d["approaches"].update(u["approaches"] if u["approaches"] and not summary else list(seg["approaches"]))
    return {ref: {"roles": [x for x, _ in d["roles"].most_common()],
                  "approaches": [x for x, _ in d["approaches"].most_common()]} for ref, d in out.items()}


POOL_TYPES = {"method": "methods", "dataset": "datasets", "metric": "metrics"}


def matrix() -> dict:
    """The approach x role table and the algorithm pool: per approach its description, per role the papers that
    play it for this approach, and the methods, datasets and metrics whose mentions lie in its sections."""
    rows = {a["name"]: {"name": a["name"], "description": a["description"], "stage": a.get("stage"),
                        "stages": a["stages"],
                        "basis": a.get("basis") or "inferred", "model": a["model"], "papers": {r: [] for r in ROLE_LIST},
                        **{v: Counter() for v in POOL_TYPES.values()}} for a in approaches()}
    with kb._connect() as conn:
        types = {r["id"]: (r["type"], r["label"]) for r in conn.execute("SELECT id, type, label FROM nodes")}
    for p in kb.list_papers():
        seg = get(p["id"])
        if not seg:
            continue
        for name, roles in seg["approaches"].items():
            for role in roles:
                if name in rows and role in rows[name]["papers"]:
                    rows[name]["papers"][role].append({"id": p["id"], "title": p["title"], "model": model_of(seg)})
        for ref, lab in concept_labels(p["id"]).items():
            kind, label = types.get(ref, (None, None))
            if kind in POOL_TYPES:
                for name in lab["approaches"]:
                    if name in rows:
                        rows[name][POOL_TYPES[kind]][(ref, label)] += 1
    out = []
    for row in rows.values():
        for v in POOL_TYPES.values():
            row[v] = [{"id": ref, "label": label, "papers": k} for (ref, label), k in row[v].most_common()]
        out.append(row)
    st = stages()
    pos = {s["name"]: s["position"] for s in st}
    out.sort(key=lambda r: pos.get(r["stage"], 999))   # in pipeline order; approaches without a stage last
    return {"roles": ROLE_LIST, "stages": st, "approaches": out}


def approach_nodes() -> dict:
    """Which graph nodes belong to which approach (for colouring and filtering the graph): papers by the approaches
    they serve, concepts (methods, materials, ...) by the approaches of the sections they are mentioned in.
    {"approaches": [{"name", "stage", "basis"}] in pipeline order, "nodes": {node id: [approach names]}}."""
    pos = {s["name"]: s["position"] for s in stages()}
    apps = sorted(approaches(), key=lambda a: pos.get(a.get("stage"), 999))
    names = {a["name"] for a in apps}
    nodes = {}
    for p in kb.list_papers():
        seg = get(p["id"])
        if not seg:
            continue
        for name in seg.get("approaches") or {}:
            if name in names:
                nodes.setdefault(p["id"], set()).add(name)
        for ref, lab in concept_labels(p["id"]).items():
            if "|" in ref:   # relations, not nodes
                continue
            for name in lab.get("approaches") or []:
                if name in names:
                    nodes.setdefault(ref, set()).add(name)
    order = {a["name"]: i for i, a in enumerate(apps)}
    return {"stages": [s["name"] for s in stages()],
            "approaches": [{"name": a["name"], "stage": a.get("stage"), "stages": a["stages"],
                            "basis": a.get("basis") or "inferred",
                            "model": a["model"]} for a in apps],
            "nodes": {k: sorted(v, key=order.get) for k, v in nodes.items()}}


def stats() -> dict:
    """How the text splits: the share of characters skipped / labelled by rule / by the LLM / unneeded."""
    init_table()
    chars = Counter()
    for p in kb.list_papers():
        seg, st = get(p["id"]), kb.get_structure(p["id"])
        if not seg or not st:
            continue
        size = {q["n"]: len(q.get("text") or "") for q in st["paragraphs"]}
        for r in seg["units"].values():
            chars[r["how"]] += sum(size.get(n, 0) for n in range(r["paras"][0], r["paras"][1] + 1))
    total = sum(chars.values()) or 1
    return {"share": {k: round(v / total, 3) for k, v in chars.items()}}
