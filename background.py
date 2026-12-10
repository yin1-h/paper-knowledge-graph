"""Background-knowledge schema of a project, taken from its research questions (question.py).

The knowledge graph has fixed, predefined types for methods, tasks, datasets, metrics, results and theories
(extractor.ENTITY_TYPES). Only the background knowledge - materials / systems, concepts and conditions - gets
types from ontologies, and only the ontology classes the project's questions are about:

  classes()   the union of the ontology classes the questions' concepts are linked to (directly, through their
              parts, or through a broader term), each placed under a core type (material, concept, condition)
  version()   changes when a question adds or removes a class, so entities are classified again only then
  classify()  puts every material / concept / condition entity of the knowledge graph into one of these classes:
              by name or synonym (no LLM), else one LLM request per 120 entities, "same" (the entity is that
              class, e.g. PEI = polyethylenimine) or "kind_of" (an instance or subclass, e.g. branched PEI 800 is a
              kind of polyethylenimine). Stored on the entity as props["background"] with the class IRI, so
              entities are linked to ontologies when they enter the graph and need no alignment afterwards.

Old papers are not read again: their entities are classified from their names and descriptions.
"""
import hashlib
import json
import re

import kb
import question
from extractor import last_model

BACKGROUND_TYPES = ("material", "concept", "condition")
BATCH = 120          # entities per LLM request
MAX_PER_RUN = 600    # entities classified per run (the rest on the next run)
MATERIAL_HINT = re.compile(r"compound|molecul|material|polymer|substance|chemical|element|mineral|oxide|salt|"
                           r"acid|gas|solvent|sorbent|catalyst|electrode|alloy|crystal|cell|organism|tissue", re.I)
CONDITION_HINT = re.compile(r"temperature|pressure|humidity|concentration|atmosphere|ph\b|time|duration|rate of "
                            r"flow|flow rate|voltage|current|irradiation|dose", re.I)


def _core_type(slot_name, g):
    text = f"{g.get('label', '')} {g.get('description', '')} {' '.join(g.get('parents', []))}"
    if CONDITION_HINT.search(text) and slot_name in ("factor", "matrix"):
        return "condition"
    if slot_name == "property" or g.get("source") in ("RXNO", "GO", "MOP", "CSO", "PHYSH"):
        return "concept"  # properties, processes, reactions, topics
    if g.get("source") in ("CHEBI", "BATTINFO", "EMMO") or MATERIAL_HINT.search(text):
        return "material"
    return "concept"


def classes() -> list:
    """The project's background classes: [{iri, label, source, synonyms, description, core, questions}]."""
    out = {}
    for qid, t in question.all_saved():
        for s in ("object_of_interest", "property", "matrix", "factor"):
            slot = t.get(s) or {}
            if not slot.get("term"):
                continue
            found = ([slot["ground"]] if slot.get("ground") else []) + list(slot.get("parts") or []) + \
                ([slot["anchor"]] if slot.get("anchor") else [])
            for g in found:
                if not g.get("iri"):
                    continue
                c = out.setdefault(g["iri"], {
                    "iri": g["iri"], "label": g["label"], "source": g["source"], "url": g.get("url", ""),
                    "synonyms": [n for n in g.get("synonyms", []) if question.good_name(n, g["label"], g["label"])],
                    "description": g.get("description", ""), "core": _core_type(s, g), "questions": []})
                if qid not in c["questions"]:
                    c["questions"].append(qid)
    return sorted(out.values(), key=lambda c: c["label"].lower())


def version(cls=None) -> str:
    cls = classes() if cls is None else cls
    return hashlib.sha1("|".join(sorted(c["iri"] for c in cls)).encode()).hexdigest()[:8] if cls else ""


CLASSIFY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {
    "answers": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["e", "c", "relation"],
        "properties": {"e": {"type": "integer"}, "c": {"type": "integer"},
                       "relation": {"type": "string", "enum": ["same", "kind_of", "none"]}}}}}}


def _ask(cls, entities):
    """One LLM request: {entity number: (class number, relation)}."""
    from extractor import generate_text
    lines_c = [f"C{k}. {c['label']} ({c['source']}{', ' + c['description'][:90] if c['description'] else ''})"
               for k, c in enumerate(cls)]
    lines_e = [f"E{k}. [{e['type']}] {e['label']}: {e['description'][:110]}" for k, e in enumerate(entities)]
    prompt = ("Below are ontology classes (C) and entities from research papers (E). For each entity, give the class "
              "it belongs to: relation=same if the entity IS that class (another name for it), relation=kind_of if "
              "it is an instance, variant or subclass of it (e.g. 'branched PEI 800' is a kind of "
              "'polyethylenimine', 'MCM-41 silica' a kind of 'silicon dioxide'). Use c=-1 and relation=none if no "
              "class fits; do not force a match, and do not match an entity that only involves the class (e.g. "
              "'CO2 uptake' is not a kind of 'carbon dioxide').\n\nClasses:\n" + "\n".join(lines_c) +
              "\n\nEntities:\n" + "\n".join(lines_e))
    out = json.loads(generate_text(prompt, json_schema=CLASSIFY_SCHEMA, timeout_ms=120_000, task="canon"))
    return {a["e"]: (a["c"], a["relation"]) for a in out["answers"]
            if 0 <= a["e"] < len(entities) and a["relation"] != "none" and 0 <= a["c"] < len(cls)}


def classify(on_status=lambda text: None) -> dict:
    """Classify the entities that were not classified for the current schema version. Returns counts."""
    question.init_table()
    cls = classes()
    ver = version(cls)
    if not cls:
        return {}
    with kb._connect() as conn:
        rows = conn.execute("SELECT id, type, label, props_json FROM nodes WHERE type IN (%s)" %
                            ",".join("?" * len(BACKGROUND_TYPES)), BACKGROUND_TYPES).fetchall()
        aliases = {}
        for r in conn.execute("SELECT type, alias, canonical FROM aliases"):
            aliases.setdefault((r["type"], r["canonical"]), []).append(r["alias"])
    todo = []
    for r in rows:
        props = json.loads(r["props_json"])
        if (props.get("background") or {}).get("version") != ver:
            todo.append({"id": r["id"], "type": r["type"], "label": r["label"],
                         "description": props.get("description") or "",
                         "names": [r["label"]] + aliases.get((r["type"], r["label"]), [])})
    if not todo:
        return {"classes": len(cls), "entities": 0}
    by_name = {}
    for c in cls:
        for n in [c["label"]] + c["synonyms"]:
            by_name.setdefault(question._compact(n), c)
    found, rest = {}, []
    for e in todo:
        c = next((by_name[question._compact(n)] for n in e["names"] if question._compact(n) in by_name), None)
        if c:
            found[e["id"]] = (c, "same", "name", "")
        else:
            rest.append(e)
    asked, failed = 0, None
    for k in range(0, min(len(rest), MAX_PER_RUN), BATCH):
        batch = rest[k:k + BATCH]
        on_status(f"Placing entities into the background classes of your questions "
                  f"({k + len(batch)}/{min(len(rest), MAX_PER_RUN)}, 1 LLM request)...")
        try:
            for n, (ci, relation) in _ask(cls, batch).items():
                found[batch[n]["id"]] = (cls[ci], relation, "LLM", last_model())
            asked += len(batch)
        except Exception as e:  # no LLM now: these entities are tried again on the next run
            failed = f"{type(e).__name__}: {str(e)[:120]}"
            break
    decided = set(found) | {e["id"] for e in rest[:asked]}  # the others are asked on the next run
    with kb._lock, kb._connect() as conn:
        for e in todo:
            if e["id"] not in decided:
                continue
            row = conn.execute("SELECT props_json FROM nodes WHERE id=?", (e["id"],)).fetchone()
            if row is None:
                continue
            props = json.loads(row["props_json"])
            if e["id"] in found:
                c, relation, how, model = found[e["id"]]
                props["background"] = {"iri": c["iri"], "label": c["label"], "source": c["source"],
                                       "url": c["url"], "relation": relation, "how": how, "version": ver,
                                       **({"model": model} if how == "LLM" else {})}   # provenance
            else:
                props["background"] = {"iri": None, "version": ver}
            conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), e["id"]))
    kb.changes["n"] += 1
    return {"classes": len(cls), "entities": len(todo), "by_name": sum(1 for v in found.values() if v[2] == "name"),
            "by_llm": sum(1 for v in found.values() if v[2] == "LLM"), "asked": asked, "failed": failed}
