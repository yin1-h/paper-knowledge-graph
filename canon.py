"""Entity canonicalization: before the graph is built, different spellings of the same thing are merged into
one canonical name. NetworkX then links the synonym pairs; every connected component becomes one node, so the
result is one truly connected global graph.

Examples: "LSTM" / "Long Short-Term Memory" / "LSTM network", "NMC811" / "LiNi0.8Mn0.1Co0.1O2".

Why not just a vector-similarity threshold (e.g. 0.88): measured on real pairs (see README), abbreviations and
full names are often far apart (PINN <-> Physics-informed neural network 0.68 with BGE) while different things
are close (GPT-4 <-> GPT-3.5 0.88). A threshold either merges almost nothing or merges wrong pairs first.
So there are three steps:
  1. Acronym rule (local, precise): initials of the full name = abbreviation (LSTM, PINN, RMSE, DFT, GPR, ...)
  2. Vectors only *propose* candidates: same type and similarity >= CANDIDATE_THRESHOLD
  3. One LLM request for a global canonical-name mapping: all de-duplicated names (with their descriptions from
     the papers) plus the candidates; the LLM decides what is really the same and what the canonical name is.
     Groups that are not clearly the same (low similarity and no acronym) are checked once more with a second
     request ("exactly the same, not a subtype / part / related concept?").
     (CANON_MODE=rules in .env skips the LLM; then only the acronym rule merges.)
Guards: names with different numbers (NMC811 / NMC622, GPT-3 / GPT-4) are never merged; only names of the
same type are merged.
"""
import json
import os
import re
from collections import Counter

import networkx as nx

import embed
import kb

TYPE_TEXT = {  # type descriptions given to the embedding model and the LLM
    "method": "method or model", "task": "research task", "dataset": "dataset", "metric": "evaluation metric",
    "result": "experimental result", "material": "material or chemical system", "condition": "experimental condition",
    "concept": "scientific concept", "theory": "theory, mechanism or physical model", "keyword": "keyword",
}
CANDIDATE_THRESHOLD = 0.75  # only proposes candidates (calibrated for BGE); the LLM decides
SURE_THRESHOLD = 0.92       # LLM groups whose pairs are all above this (or acronyms) merge without a second check
MAX_CANDIDATES = 400


def use_llm() -> bool:
    return os.environ.get("CANON_MODE", "llm").lower() != "rules"


def _digits(name: str) -> tuple:
    return tuple(re.findall(r"\d+(?:\.\d+)?", name))


def _key(t, name):
    return (t, kb.norm(name))


# ---------- 1. Acronym rule ----------

STOP = {"of", "and", "for", "the", "a", "an", "in", "on", "with", "to", "via", "based"}
SUFFIX = {"model", "models", "network", "networks", "method", "algorithm", "dataset", "data", "estimation",
          "prediction", "approach", "framework"}


def _core(name: str):
    """Strip suffixes like "model / network / prediction"; returns (main words, suffix)."""
    words = [w for w in re.split(r"[\s\-_/]+", name) if w]
    tail = []
    while len(words) > 1 and words[-1].lower() in SUFFIX:
        tail.insert(0, words.pop().lower())
    return words, tuple(tail)


def is_acronym_of(short: str, long: str) -> bool:
    """Whether short abbreviates long, e.g. PINN / Physics-informed neural network,
    RUL prediction / remaining useful life prediction."""
    s_words, s_tail = _core(short)
    if s_tail:  # strip the suffix only when both names end with the same one ("... prediction")
        l_words, l_tail = _core(long)
        if s_tail != l_tail:
            return False
    else:
        l_words = [w for w in re.split(r"[\s\-_/]+", long) if w]
    if len(s_words) != 1 or len(l_words) < 2:
        return False
    acro = re.sub(r"[^A-Za-z]", "", s_words[0]).lower()
    if not (2 <= len(acro) <= 8) or not s_words[0][:1].isupper():
        return False
    letters = [w[0].lower() for w in l_words if w[0].isalpha()]
    content = [w[0].lower() for w in l_words if w[0].isalpha() and w.lower() not in STOP]
    # some acronyms include of / and (SOH = State Of Health), others do not (DFT = Density Functional Theory)
    return any(acro in (x, x + "s") or acro.rstrip("s") == x for x in ("".join(letters), "".join(content)))


# ---------- Collecting / renaming entity names in an extraction result ----------

def _iter_names(meta):
    for m in meta.get("methods", []):
        yield "method", m["name"]
    for e in meta.get("entities", []):
        yield e["type"], e["name"]
    for kw in meta.get("keywords", []):
        yield "keyword", kw
    for r in meta.get("relations", []):
        yield r["source_type"], r["source"]
        yield r["target_type"], r["target"]
    for m in meta.get("entity_mentions", []):
        yield m["entity_type"], m["entity"]


def _rename(meta, mapping):
    get = lambda t, name: mapping.get(_key(t, name), name)
    for m in meta.get("methods", []):
        m["name"] = get("method", m["name"])
    for e in meta.get("entities", []):
        e["name"] = get(e["type"], e["name"])
    meta["keywords"] = list(dict.fromkeys(get("keyword", k) for k in meta.get("keywords", [])))
    for r in meta.get("relations", []):
        r["source"] = get(r["source_type"], r["source"])
        r["target"] = get(r["target_type"], r["target"])
    for m in meta.get("entity_mentions", []):
        m["entity"] = get(m["entity_type"], m["entity"])


# ---------- 2. Vector candidates + 3. global LLM mapping ----------

def _candidates(names):
    """Pairs of the same type with vector similarity >= CANDIDATE_THRESHOLD (candidates only)."""
    if len(names) < 2:
        return []
    vecs = embed.encode([f"{n} ({TYPE_TEXT.get(t, t)})" for t, n in names])
    by_type = {}
    for i, (t, _) in enumerate(names):
        by_type.setdefault(t, []).append(i)
    pairs = []
    for idx in by_type.values():
        if len(idx) < 2:
            continue
        sims = vecs[idx] @ vecs[idx].T
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if sims[a, b] >= CANDIDATE_THRESHOLD:
                    pairs.append((idx[a], idx[b], float(sims[a, b])))
    return sorted(pairs, key=lambda p: -p[2])[:MAX_CANDIDATES]


UNKNOWN = "unknown"         # model of merges stored before models were recorded
RULE = "acronym rule (no LLM)"

LLM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["groups"], "properties": {"groups": {
    "type": "array", "description": "Only groups of 2 or more names that refer to exactly the same thing",
    "items": {"type": "object", "additionalProperties": False, "required": ["type", "canonical", "names"],
              "properties": {"type": {"type": "string"}, "canonical": {"type": "string"},
                             "names": {"type": "array", "items": {"type": "string"}}}}}}}


def _llm_groups(names, hint_pairs, descriptions):
    """One request: all de-duplicated names + candidates from the rule / vectors -> global canonical mapping."""
    from extractor import generate_text
    listing = "\n".join(f"{t}\t{n}\t{descriptions.get(_key(t, n), '')[:120]}" for t, n in names)
    hints = "\n".join(f"{names[i][1]}  ~  {names[j][1]}   ({why})" for i, j, why in hint_pairs[:250]) or "(none)"
    prompt = ("Below is the de-duplicated list of entities (type<TAB>name<TAB>description from the paper) extracted from "
              "many research papers.\n"
              "Find names that refer to exactly the same thing: synonyms, abbreviation vs full name, chemical "
              "formula vs common name, spelling variants. Do NOT group related-but-different things "
              "(LSTM vs BiLSTM, NMC811 vs NMC622, GPT-3.5 vs GPT-4, RMSE vs MAE, SOH estimation vs RUL prediction, "
              "GAN (generative adversarial network) vs graph attention network). "
              "Use the descriptions: names that are related, or one is a part / stage / consequence of the other "
              "(e.g. knee point vs end of life, capacity estimation vs SOH estimation), are NOT the same. "
              "Be conservative: when in doubt, do not group. "
              "Only group names of the same type. For each group give the best canonical name: the most common full "
              "form, with a well-known acronym in parentheses if one exists, e.g. 'Long Short-Term Memory (LSTM)'.\n\n"
              "Candidate pairs (hints only, may be wrong):\n" + hints + "\n\nAll names:\n" + listing)
    from extractor import last_model
    groups = json.loads(generate_text(prompt, json_schema=LLM_SCHEMA, timeout_ms=180_000, task="canon"))["groups"]
    for grp in groups:
        grp["model"] = last_model()   # provenance of the merge
    return groups


VERIFY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"], "properties": {"answers": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["group", "same"],
                               "properties": {"group": {"type": "integer"}, "same": {"type": "boolean"}}}}}}


def _verify(groups, descriptions):
    """Second request (only for uncertain groups): are all names exactly the same entity
    (not a subtype, part or related concept)?"""
    from extractor import generate_text
    lines = []
    for k, grp in enumerate(groups):
        items = "; ".join(f"{n} ({descriptions.get(_key(grp['type'], n), '')[:80]})" for n in grp["names"])
        lines.append(f"{k}. [{grp['type']}] {items}")
    prompt = ("For each group below, answer same=true only if ALL names denote exactly the same entity "
              "(synonym, abbreviation, spelling variant, formula vs name). Answer same=false if any name is a "
              "subtype, a specific variant, a part, a stage or just a related concept of another "
              "(e.g. 'LFP/graphite cells' is a subtype of 'lithium-ion batteries' -> false).\n\n" + "\n".join(lines))
    answers = json.loads(generate_text(prompt, json_schema=VERIFY_SCHEMA, timeout_ms=120_000, task="canon"))["answers"]
    return {a["group"] for a in answers if a["same"]}


def _synonym_graph(names, counts, log, descriptions):
    """NetworkX graph: node = index into names, edge = "is the same thing"."""
    pos = {_key(t, n): i for i, (t, n) in enumerate(names)}
    g = nx.Graph()
    g.add_nodes_from(range(len(names)))
    by_type = {}
    for i, (t, _) in enumerate(names):
        by_type.setdefault(t, []).append(i)
    acronyms = [(a, b, "acronym") for idx in by_type.values() for a in idx for b in idx
                if a != b and is_acronym_of(names[a][1], names[b][1])]
    decided = False
    if use_llm() and len(names) >= 2:
        try:
            hints = acronyms + [(i, j, f"similar {s:.2f}") for i, j, s in _candidates(names)]
            groups = [grp for grp in _llm_groups(names, hints, descriptions)
                      if sum(_key(grp["type"], n) in pos for n in grp["names"]) >= 2]
            # Clear groups merge directly; uncertain ones (low similarity, no acronym) are checked again,
            # so a subtype is not merged into its parent
            acro = {(a, b) for a, b, _ in acronyms}

            def sure(grp):
                ids = [pos[_key(grp["type"], n)] for n in grp["names"] if _key(grp["type"], n) in pos]
                vecs = embed.encode([f"{names[i][1]} ({TYPE_TEXT.get(names[i][0])})" for i in ids])
                sims = vecs @ vecs.T
                return all((ids[x], ids[y]) in acro or (ids[y], ids[x]) in acro or sims[x, y] >= SURE_THRESHOLD
                           for x in range(len(ids)) for y in range(x + 1, len(ids)))

            unsure = [grp for grp in groups if not sure(grp)]
            confirmed = _verify(unsure, descriptions) if unsure else set()
            for k, grp in enumerate(unsure):
                if k not in confirmed:
                    log(f"Not merged (checked: not the same thing): {', '.join(grp['names'])}")
            keep = [grp for grp in groups if grp not in unsure] + [grp for k, grp in enumerate(unsure) if k in confirmed]
            for grp in keep:
                ids = [pos[_key(grp["type"], n)] for n in grp["names"] if _key(grp["type"], n) in pos]
                for a, b in zip(ids, ids[1:]):
                    g.add_edge(a, b, how="LLM", canonical=grp["canonical"], model=grp.get("model") or "")
            decided = True
        except Exception as e:
            log(f"LLM canonical mapping not available ({type(e).__name__}); merged by the acronym rule only")
    if not decided:  # without the LLM, the acronym rule merges on its own (may occasionally be wrong, e.g. GAN)
        g.add_edges_from((a, b, {"how": "acronym rule"}) for a, b, _ in acronyms)
    # Guard: never merge names with different numbers
    g.remove_edges_from([(a, b) for a, b in g.edges if _digits(names[a][1]) != _digits(names[b][1])])
    return g


def _pick_canonical(members, g, comp, counts, existing_keys):
    """Canonical name: the LLM's canonical name (if it is one of the spellings) > a name already in the graph >
    the most frequent spelling > the longer full form."""
    llm_names = {d.get("canonical") for _, _, d in g.subgraph(comp).edges(data=True) if d.get("canonical")}
    for m in members:
        if m[1] in llm_names:
            return m
    old = [m for m in members if _key(*m) in existing_keys]
    return max(old or members, key=lambda m: (counts.get(m, 0), len(m[1])))


def _existing_entities(descriptions=None):
    with kb._connect() as conn:
        rows = conn.execute("SELECT type, label, props_json FROM nodes WHERE type IN (%s)" %
                            ",".join("?" * len(TYPE_TEXT)), list(TYPE_TEXT)).fetchall()
    if descriptions is not None:
        for r in rows:
            desc = json.loads(r["props_json"]).get("description")
            if desc:
                descriptions.setdefault(_key(r["type"], r["label"]), desc)
    return [(r["type"], r["label"]) for r in rows]


def _descriptions(metas):
    out = {}
    for meta in metas:
        for m in meta.get("methods", []):
            out.setdefault(_key("method", m["name"]), m.get("description") or m.get("key_idea", ""))
        for e in meta.get("entities", []):
            out.setdefault(_key(e["type"], e["name"]), e.get("description", ""))
    return out


def canonicalize(metas: list, log=print) -> list:
    """Call before building the graph (one paper, or a whole Batch). Renames entities inside metas in place
    and returns the merges [{type, canonical, aliases}]."""
    counts = Counter()
    for meta in metas:
        for t, n in _iter_names(meta):
            if n and t in TYPE_TEXT:
                counts[(t, n.strip())] += 1
    descriptions = _descriptions(metas)
    existing = _existing_entities(descriptions)
    seen, names = set(), []
    for t, n in existing + list(counts):  # spellings that differ only in case / punctuation are already one node
        if _key(t, n) not in seen:
            seen.add(_key(t, n))
            names.append((t, n))
    g = _synonym_graph(names, counts, log, descriptions)
    existing_keys = {_key(t, n) for t, n in existing}

    mapping, merges = {}, []
    for comp in nx.connected_components(g):
        if len(comp) < 2:
            continue
        members = [names[i] for i in comp]
        canonical = _pick_canonical(members, g, comp, counts, existing_keys)
        for t, n in members:
            mapping[_key(t, n)] = canonical[1]
        # provenance: the LLM that decided the merge (the verifying request may have used another model only on
        # a fallback; the grouping request is recorded), or RULE for the acronym rule alone
        models = {d.get("model") or UNKNOWN for _, _, d in g.subgraph(comp).edges(data=True) if d.get("how") == "LLM"}
        merges.append({"type": canonical[0], "canonical": canonical[1],
                       "aliases": [m[1] for m in members if m != canonical],
                       "model": ", ".join(sorted(models)) if models else RULE})
        # Spellings that are already nodes in the graph are merged into the canonical node
        for m in members:
            if m != canonical and _key(*m) in existing_keys:
                kb.merge_nodes(kb.node_id(*m), kb.node_id(*canonical), canonical[1])
    for meta in metas:
        _rename(meta, mapping)
    _save_aliases(merges)
    return merges


def merge_existing(log=print) -> list:
    """Canonicalize all entities already in the knowledge base (e.g. papers added by an older version)."""
    return canonicalize([], log)


def init_table():
    """Provenance column of the aliases table (older knowledge bases: NULL = merged before models were recorded)."""
    with kb._lock, kb._connect() as conn:
        if "model" not in {r[1] for r in conn.execute("PRAGMA table_info(aliases)")}:
            conn.execute("ALTER TABLE aliases ADD COLUMN model TEXT")


def _save_aliases(merges):
    init_table()
    with kb._lock, kb._connect() as conn:
        for m in merges:
            for a in m["aliases"]:
                conn.execute("INSERT OR REPLACE INTO aliases (type, alias_norm, alias, canonical, model) "
                             "VALUES (?,?,?,?,?)", (m["type"], kb.norm(a), a, m["canonical"], m.get("model")))


def aliases_of(node_type: str, label: str) -> list:
    with kb._connect() as conn:
        return [r["alias"] for r in conn.execute(
            "SELECT alias FROM aliases WHERE type=? AND canonical=?", (node_type, label))]


def aliases_with_models(node_type: str, label: str) -> list:
    """[{"alias", "model"}]: the names merged into this node and the model that decided each merge."""
    cols = {r[1] for r in kb._connect().execute("PRAGMA table_info(aliases)")}
    model = "model" if "model" in cols else "NULL AS model"   # an older knowledge base opened read-only (MCP)
    with kb._connect() as conn:
        return [{"alias": r["alias"], "model": r["model"] or UNKNOWN} for r in conn.execute(
            f"SELECT alias, {model} FROM aliases WHERE type=? AND canonical=?", (node_type, label))]
