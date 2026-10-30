"""Ontology alignment: link graph entities to terms of standard chemistry ontologies (Ontologies4Chem /
NFDI4Chem), looked up in the TIB Terminology Service (https://api.terminology.tib.eu, OLS API, free, no key).

The ontologies use different upper-level frameworks (BFO/OBO, EMMO, Gainesville Core, SKOS vocabularies), so
they are NOT merged. Entities are only aligned to them:
  - every entity gets at most one primary ontology term, chosen by a fixed priority (PRIORITY, limited to the
    ontologies that fit its type, TYPE_ONTOLOGIES); exact matches in other ontologies are kept as cross-references
  - a label or synonym that equals one of the entity's names (canonical name, merged spellings, acronym) links
    automatically; other close candidates and very short synonyms (often ambiguous abbreviations) are checked by
    one LLM request per run (cached, so each candidate is asked about once)
  - is_a parents come only from the ontology of the primary term; the top classes of an ontology (no parents)
    are too generic and left out; deeper ancestors are kept only when two or more entities share them
  - the RDF export (export_turtle) writes skos:exactMatch / skos:closeMatch, never owl:sameAs

The ontology layer of the graph (class nodes, is_a edges with paper_id ONTOLOGY_PAPER, props["ontology"]) is
rebuilt from the cached lookups after every run, so it always follows the current entities.
ONTOLOGY_LINKING=off in .env switches the lookups off.
"""
import difflib
import json
import os
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests

import kb

API = "https://api.terminology.tib.eu/api"
TS_PAGE = "https://terminology.tib.eu/ts/ontologies/{onto}/terms?iri={iri}"
ONTOLOGY_PAPER = "ontology"  # paper_id of is_a edges: they come from the ontologies, not from a paper

# Highest priority first: substances, reactions, reaction classes, units, computational chemistry
PRIORITY = ["chebi", "rxno", "mop", "uo", "atomistic", "gc", "voc4cat"]
NAMES = {"chebi": "ChEBI", "rxno": "RXNO", "mop": "MOP", "uo": "UO", "atomistic": "EMMO Atomistic",
         "gc": "Gainesville Core", "voc4cat": "VOC4CAT"}
TYPE_ONTOLOGIES = {  # which ontologies can describe which entity type
    "material": ["chebi"],
    "method": ["atomistic", "gc", "voc4cat"],
    "task": ["rxno", "mop", "atomistic", "gc", "voc4cat"],
    "concept": ["chebi", "rxno", "mop", "uo", "atomistic", "gc", "voc4cat"],
    "metric": ["uo", "atomistic", "gc", "voc4cat"],
    "condition": ["uo"],
}
SHORT = 5           # synonyms this short (DFT, PES, MAE ...) are often ambiguous: checked by the LLM
CLOSE_RATIO = 0.8   # string similarity for "close" candidates (checked by the LLM)
MAX_DEPTH = 3       # is_a levels above the primary term
FIELDS = "iri,label,synonym,obo_id,short_form,ontology_name,description,type"


def enabled() -> bool:
    return os.environ.get("ONTOLOGY_LINKING", "on").lower() not in ("off", "0", "false", "no")


def init_tables():
    with kb._connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS ontology_lookup (
            type TEXT, name_norm TEXT, result_json TEXT, PRIMARY KEY (type, name_norm)
        );
        CREATE TABLE IF NOT EXISTS ontology_terms (iri TEXT PRIMARY KEY, term_json TEXT);
        """)


# ---------- Terminology Service ----------

def _term(doc) -> dict:
    desc = doc.get("description") or []
    return {"iri": doc["iri"], "id": doc.get("obo_id") or doc.get("short_form") or doc["iri"],
            "label": doc.get("label", ""), "ontology": doc["ontology_name"],
            "synonyms": sorted(set(doc.get("synonym") or [])),
            "description": (desc[0] if isinstance(desc, list) and desc else str(desc or ""))[:300]}


def _home(term) -> str:
    """The ontology a term belongs to by its id (RXNO re-uses MOP terms: those count as MOP)."""
    prefix = re.split(r"[:_]", term["id"], 1)[0].lower()
    return prefix if prefix in NAMES else term["ontology"]


def search(text: str, ontologies: list) -> list:
    r = requests.get(f"{API}/search", timeout=30, params={
        "q": text, "ontology": ",".join(ontologies), "queryFields": "label,synonym", "rows": 15,
        "fieldList": FIELDS})
    r.raise_for_status()
    terms, seen = [], set()
    for doc in r.json()["response"]["docs"]:
        if doc.get("type") not in ("class", "individual"):
            continue  # properties (e.g. ChEBI's "smiles" annotation) are not things an entity can be
        t = _term(doc)
        if t["iri"] in seen or _home(t) != t["ontology"] and _home(t) in ontologies:
            continue  # the same term imported into another ontology: keep it under its own ontology
        seen.add(t["iri"])
        terms.append(t)
    return terms


def _encoded(iri):
    return urllib.parse.quote(urllib.parse.quote(iri, safe=""), safe="")


def parents(term: dict) -> list:
    """Direct is_a parents inside the term's own ontology (cached in the knowledge base)."""
    with kb._connect() as conn:
        row = conn.execute("SELECT term_json FROM ontology_terms WHERE iri=?", (term["iri"],)).fetchone()
    if row:
        cached = json.loads(row["term_json"])
        if "parents" in cached:
            return cached["parents"]
    r = requests.get(f"{API}/ontologies/{term['ontology']}/terms/{_encoded(term['iri'])}/parents", timeout=30)
    found = []
    if r.ok:
        for doc in r.json().get("_embedded", {}).get("terms", []):
            p = {"iri": doc["iri"], "id": doc.get("obo_id") or doc.get("short_form") or doc["iri"],
                 "label": doc.get("label", ""), "ontology": term["ontology"]}
            if _home(p) == _home(term):  # parents from imported upper ontologies (BFO, ...) are not followed
                found.append(p)
    elif r.status_code != 404:
        r.raise_for_status()
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO ontology_terms VALUES (?,?)",
                     (term["iri"], json.dumps({**term, "parents": found}, ensure_ascii=False)))
    return found


# ---------- Matching one entity ----------

def _names(label: str, aliases: list) -> set:
    """All names of an entity: canonical name, merged spellings, and both parts of 'Full Name (ACR)'."""
    out = set()
    for n in [label, *aliases]:
        out.add(n)
        m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", n)
        if m:
            out.update([m.group(1), m.group(2)])
    return {kb.norm(n) for n in out if kb.norm(n)}


def match(node_type: str, label: str, aliases=()) -> dict:
    """Look one entity up: {"exact": [(term, how)], "unsure": [term]} (sorted by priority)."""
    ontologies = TYPE_ONTOLOGIES[node_type]
    names = _names(label, aliases)
    query = re.sub(r"\s*\([^()]*\)\s*$", "", label) or label
    terms = search(query, ontologies)
    exact, unsure = [], []
    for t in terms:
        if _home(t) not in ontologies:
            continue
        if kb.norm(t["label"]) in names:
            exact.append((t, "label"))
            continue
        hits = [s for s in t["synonyms"] if kb.norm(s) in names]
        if hits and min(len(kb.norm(s)) for s in hits) > SHORT:
            exact.append((t, "synonym"))
        elif hits or any(difflib.SequenceMatcher(None, kb.norm(t["label"]), n).ratio() >= CLOSE_RATIO
                         and re.findall(r"\d+", kb.norm(t["label"])) == re.findall(r"\d+", n)  # Task 1 is not Task
                         for n in names):
            unsure.append(t)
    rank = lambda t: PRIORITY.index(_home(t))
    exact.sort(key=lambda x: (rank(x[0]), x[1] != "label"))
    return {"exact": [{"term": t, "how": how} for t, how in exact],
            "unsure": sorted(unsure, key=rank)[:3]}


# ---------- LLM check of uncertain candidates ----------

CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
    "type": "array", "items": {"type": "object", "additionalProperties": False,
                               "required": ["item", "candidate", "relation"],
                               "properties": {"item": {"type": "integer"}, "candidate": {"type": "integer"},
                                              "relation": {"type": "string", "enum": ["exact", "close", "none"]}}}}}}


def _check(items: list) -> dict:
    """items: [(entity type, label, description, [candidate terms])]. One request; returns
    {item number: (candidate number, "exact" | "close")}."""
    from extractor import generate_text
    lines = []
    for k, (t, label, desc, cands) in enumerate(items):
        lines.append(f"{k}. [{t}] {label}: {desc[:150]}")
        for c, term in enumerate(cands):
            lines.append(f"   {c}) {term['id']} {term['label']} ({NAMES[_home(term)]}): {term['description'][:150]}")
    prompt = ("Each numbered entity below comes from research papers in chemistry; under it are candidate terms from "
              "standard ontologies. For each entity give the candidate number and relation=exact only if the term "
              "denotes exactly the same thing (synonym, abbreviation, formula vs name). Use relation=close only if the "
              "term is the same specific concept in a slightly broader, narrower or variant form (e.g. 'alpha-pinene "
              "ozonolysis' vs 'alkene ozonolysis', 'vibrational frequency analysis' vs 'vibrational analysis'). Use "
              "relation=none with candidate=-1 if no candidate fits: a different thing, an abbreviation that means "
              "something else, a generic upper-level class (Task, Process, Entity, Method, Research), or a term "
              "that only shares a word (e.g. 'Literature Reader', an agent role, vs 'literature research'). "
              "Be conservative.\n\n" + "\n".join(lines))
    answers = json.loads(generate_text(prompt, json_schema=CHECK_SCHEMA, timeout_ms=120_000, task="canon"))["answers"]
    return {a["item"]: (a["candidate"], a["relation"]) for a in answers
            if a["relation"] != "none" and 0 <= a["item"] < len(items)
            and 0 <= a["candidate"] < len(items[a["item"]][3])}


# ---------- Linking all entities ----------

def _entities():
    with kb._connect() as conn:
        rows = conn.execute("SELECT id, type, label, props_json FROM nodes WHERE type IN (%s)" %
                            ",".join("?" * len(TYPE_ONTOLOGIES)), list(TYPE_ONTOLOGIES)).fetchall()
        aliases = {}
        for r in conn.execute("SELECT type, alias, canonical FROM aliases"):
            aliases.setdefault((r["type"], r["canonical"]), []).append(r["alias"])
    return [{"id": r["id"], "type": r["type"], "label": r["label"],
             "description": json.loads(r["props_json"]).get("description") or "",
             "aliases": aliases.get((r["type"], r["label"]), [])} for r in rows]


def _cached(conn, node_type, label):
    row = conn.execute("SELECT result_json FROM ontology_lookup WHERE type=? AND name_norm=?",
                       (node_type, kb.norm(label))).fetchone()
    return json.loads(row["result_json"]) if row else None


def _store(node_type, label, result):
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO ontology_lookup VALUES (?,?,?)",
                     (node_type, kb.norm(label), json.dumps(result, ensure_ascii=False)))


def link_all(on_status=lambda text: None, stop=lambda: False) -> dict:
    """Look up entities that were not looked up yet, check uncertain candidates with the LLM, then rebuild the
    ontology layer of the graph. Returns counts for the log."""
    init_tables()
    if not enabled():
        return {}
    entities = _entities()
    with kb._connect() as conn:
        todo = [e for e in entities if _cached(conn, e["type"], e["label"]) is None]

    def lookup(e):
        try:
            return e, match(e["type"], e["label"], e["aliases"])
        except requests.RequestException:
            return e, None  # network problem: try again next run

    failed = 0
    with ThreadPoolExecutor(4) as pool:  # the service is free: a few requests at a time
        for k, (e, result) in enumerate(pool.map(lookup, todo), 1):
            if stop():
                break
            on_status(f"Looking up ontology terms ({k}/{len(todo)}): {e['label'][:50]}")
            if result is None:
                failed += 1
                continue
            result["checked"] = bool(result["exact"]) or not result["unsure"]  # an exact match needs no check
            _store(e["type"], e["label"], result)

    # Uncertain candidates: one LLM request for all of them (only when there is no exact match)
    with kb._connect() as conn:
        pending = [(e, r) for e in entities if (r := _cached(conn, e["type"], e["label"])) and not r.get("checked")]
    if pending and not stop():
        on_status(f"Checking {len(pending)} uncertain ontology matches (1 LLM request)...")
        try:
            pending = pending[:120]
            decided = _check([(e["type"], e["label"], e["description"], r["unsure"]) for e, r in pending])
            for k, (e, r) in enumerate(pending):
                if k in decided:
                    c, relation = decided[k]
                    r["exact" if relation == "exact" else "close"] = [{"term": r["unsure"][c], "how": "LLM"}]
                r["checked"] = True
                _store(e["type"], e["label"], r)
        except Exception as ex:  # no model / quota: exact matches still work; asked again next run
            on_status(f"Uncertain ontology matches not checked ({type(ex).__name__})")
    counts = rebuild(on_status, stop)
    counts["lookup_failed"] = failed
    return counts


def rebuild(on_status=lambda text: None, stop=lambda: False) -> dict:
    """Write the ontology layer from the cached lookups: props["ontology"] on entities, class nodes, is_a edges."""
    entities = _entities()
    with kb._connect() as conn:
        results = {e["id"]: _cached(conn, e["type"], e["label"]) for e in entities}
    linked = {}  # entity id -> its ontology props
    for e in entities:
        r = results[e["id"]]
        if not r or not (r["exact"] or r.get("close")):
            continue
        info = {}
        if r["exact"]:
            primary = r["exact"][0]
            info["primary"] = {**_brief(primary["term"]), "how": primary["how"]}
            info["xrefs"] = [_brief(x["term"]) for x in r["exact"][1:] if _home(x["term"]) != _home(primary["term"])]
        info["close"] = [_brief(x["term"]) for x in r.get("close", [])]
        linked[e["id"]] = info

    # is_a ancestors of every primary term (own ontology only, up to MAX_DEPTH levels)
    ancestors = {}  # entity id -> {class iri: depth}
    classes, parent_of = {}, {}  # iri -> brief term; iri -> [parent iri]
    for k, (eid, info) in enumerate(linked.items()):
        if "primary" not in info or stop():
            continue
        on_status(f"Ontology hierarchy ({k + 1}/{len(linked)})")
        seen, frontier = {}, [(info["primary"], 0)]
        while frontier:
            term, depth = frontier.pop(0)
            if depth >= MAX_DEPTH:
                continue
            try:
                ps = parents(term)
            except requests.RequestException:
                ps = []
            parent_of[term["iri"]] = [p["iri"] for p in ps]
            for p in ps:
                classes.setdefault(p["iri"], _brief(p))
                if p["iri"] not in seen:
                    seen[p["iri"]] = depth + 1
                    frontier.append((p, depth + 1))
        ancestors[eid] = seen
    # Top classes (no parents in their ontology) are too generic; deeper ancestors stay only if shared
    roots = {iri for iri in classes if iri in parent_of and not parent_of[iri]}
    shared = {}
    for seen in ancestors.values():
        for iri in seen:
            shared[iri] = shared.get(iri, 0) + 1
    keep = {iri for seen in ancestors.values() for iri, d in seen.items()
            if iri not in roots and (d == 1 or shared[iri] >= 2)}

    def nearest_kept(iri, visited=None):
        visited = visited or set()
        out = []
        for p in parent_of.get(iri, []):
            if p in visited:
                continue
            visited.add(p)
            out += [p] if p in keep else nearest_kept(p, visited)
        return out

    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM edges WHERE paper_id=?", (ONTOLOGY_PAPER,))
        conn.execute("DELETE FROM nodes WHERE type='class'")
        for row in conn.execute("SELECT id, props_json FROM nodes WHERE props_json LIKE '%\"ontology\"%'").fetchall():
            props = json.loads(row["props_json"])
            props.pop("ontology", None)
            conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), row["id"]))
        for eid, info in linked.items():
            row = conn.execute("SELECT props_json FROM nodes WHERE id=?", (eid,)).fetchone()
            props = {**json.loads(row["props_json"]), "ontology": info}
            conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), eid))
        cid = lambda iri: "class:" + classes[iri]["id"].lower()
        for iri in keep:
            c = classes[iri]
            conn.execute("INSERT OR REPLACE INTO nodes VALUES (?,?,?,?)", (cid(iri), "class", c["label"], json.dumps(
                {"description": f"{NAMES[_home(c)]} class {c['id']}", "ontology": {"primary": c}},
                ensure_ascii=False)))
        for eid, info in linked.items():
            if "primary" in info:
                for p in nearest_kept(info["primary"]["iri"]):
                    kb._edge(conn, eid, cid(p), "is_a", ONTOLOGY_PAPER)
        for iri in keep:
            for p in nearest_kept(iri):
                kb._edge(conn, cid(iri), cid(p), "is_a", ONTOLOGY_PAPER)
    kb.changes["n"] += 1
    n_primary = sum("primary" in i for i in linked.values())
    return {"entities": len(entities), "linked": n_primary, "close_only": len(linked) - n_primary,
            "classes": len(keep)}


def _brief(term) -> dict:
    return {"id": term["id"], "label": term["label"], "iri": term["iri"], "ontology": _home(term),
            "url": TS_PAGE.format(onto=term["ontology"], iri=urllib.parse.quote(term["iri"], safe=""))}


# ---------- RDF export ----------

def _lit(text) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ") + '"'


def export_turtle(project: str) -> str:
    """The knowledge graph as RDF Turtle: entities with their type and label, the relations between them, and
    their ontology alignment as skos:exactMatch / skos:closeMatch (ontology class nodes are not exported as
    entities; their hierarchy belongs to the ontologies)."""
    graph = kb.get_graph()
    base = f"urn:paperkg:{urllib.parse.quote(project)}:"
    iri = lambda nid: f"<{base}{urllib.parse.quote(nid, safe='')}>"
    out = ["@prefix kg: <https://paperkg.local/schema#> .",
           "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
           "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .",
           "@prefix dcterms: <http://purl.org/dc/terms/> .", ""]
    kinds = {}
    for n in graph["nodes"]:
        kinds[n["id"]] = n["type"]
        if n["type"] == "class":
            continue
        lines = [f"{iri(n['id'])} a kg:{n['type'].capitalize()} ;", f"    rdfs:label {_lit(n['label'])}"]
        if n.get("description"):
            lines.append(f"    dcterms:description {_lit(n['description'])}")
        if n.get("doi"):
            lines.append(f"    dcterms:identifier {_lit('doi:' + n['doi'])}")
        onto = n.get("ontology") or {}
        if onto.get("primary"):
            lines.append(f"    skos:exactMatch <{onto['primary']['iri']}>")
        lines += [f"    skos:exactMatch <{x['iri']}>" for x in onto.get("xrefs", [])]
        lines += [f"    skos:closeMatch <{x['iri']}>" for x in onto.get("close", [])]
        out.append(" ;\n".join(lines) + " .")
    for e in graph["edges"]:
        if kinds.get(e["source"]) == "class" or kinds.get(e["target"]) == "class":
            continue
        out.append(f"{iri(e['source'])} kg:{e['relation']} {iri(e['target'])} .")
    return "\n".join(out) + "\n"
