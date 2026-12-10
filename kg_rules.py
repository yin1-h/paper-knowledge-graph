"""Deterministic rules over every relation of the knowledge graph (no LLM): is the claim backed by its own quote?

Each relation of a paper (edge source -relation-> target, with the quoted sentence of the extraction) becomes an RDF
"claim" with features read from the text by fixed rules; SHACL shapes (shapes/kg_claims.ttl) then judge them:

  K1 numbers    every number in a result / condition / metric endpoint ("RMSE 0.8%", "300-2000 K") must be written
                in the relation's quote or in a quote of that node from the same paper          (violation)
  K2 species    every chemical formula in an endpoint (OH, HO2, CH3NH2 ...) must be written in those quotes; when a
                look-alike formula is written instead (HO2 for OH, NO2 for NO) it is a mix-up     (violation)
  K3 evidence   the quote's match with the PDF (evidence_check): weak                             (warning)
  K4 names      the quote names neither end of the relation (often fine: labels are paraphrased)  (info)
  K5 quote      a semantic relation without any quote                                            (warning)
  K6 types      the entity types at both ends must be allowed for the relation (domain / range of each relation
                type in shapes/kg_relations.ttl, e.g. explains: theory | concept -> task | concept | result) (warning)
  K7 type clash the same name is used for two disjoint entity types (method and theory, material and task ...;
                "concept" and "keyword" overlap with everything and are not counted)                (warning)
  K8 relation   both ends are written in one quoted sentence, but no word on the spaCy dependency path between them
                expresses the relation (uses: use / employ / with ..., outperforms: better / than ...), and the NLI
                model does not find the relation entailed either                                 (warning)
  K9 NLI        the NLI model reads the quote as contradicting "<source> <relation> <target>" (p >= 0.9); only
                a hint: on scientific sentences with abbreviations the model often misreads    (info)
  K10 synonym   two names merged as synonyms of a material are different molecules (OPSIN + RDKit InChIKey, or the
                atoms of a formula), e.g. "NO" merged into "n-Octane"                             (violation)

Names (K4, K8): besides the label, the abbreviations the paper defines ("monoethanolamine (MEA)", Schwartz-Hearst)
and chemical names of the same molecule (same InChIKey) count. textcheck.py holds these tools.

The features are deterministic, so a passing claim is "supported by its sentence", not "true"; failing ones are
listed with the reason in the "Checks" tab. Results: <project>/.paperkg/checks/kg_rules.json.
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import kb
from extractor import RELATION_TYPES
from locate import _tokens

EX = "urn:paperkg:check#"
SHAPES = Path(__file__).resolve().parent / "shapes" / "kg_claims.ttl"
ONTOLOGY = Path(__file__).resolve().parent / "shapes" / "kg_relations.ttl"     # domain / range of the relations
DISJOINT_TYPES = {"method", "theory", "task", "dataset", "metric", "result", "material", "condition"}
NUMERIC_TYPES = {"result", "condition", "metric"}
# K9 is only information: measured on the amine project, most "contradictions" of the NLI models (xsmall and base)
# were relations the sentence states in other words (abbreviations, paraphrased labels), not real contradictions
NLI_CONTRA = 0.9
DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
# chemical formulas: element symbols with counts, at least two symbols or one with a count (OH, HO2, O2, CH3NH2)
ELEMENT = r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Fe|Cu|Zn|Br|Pt|C|H|N|O|F|P|S|K|I)"
FORMULA = re.compile(rf"(?<![A-Za-z0-9])(?<![A-Za-z0-9]-)((?:{ELEMENT}\d*){{2,}}|{ELEMENT}\d+)(?![A-Za-z0-9])")
NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")


def _norm(s: str) -> str:
    s = (s or "").translate(DASHES).replace("•", "").replace("·", "")
    return re.sub(r"\b([A-Z][a-z]?) (\d)\b", r"\1\2", s)          # "HO 2" (PDF subscript) -> "HO2"


def numbers(s: str) -> set:
    s = re.sub(r"\d+(?:,\d+)*-(?=[A-Za-z])", " ", _norm(s))     # locants of chemical names: 1,4-pentadiene
    return {float(x) for x in NUMBER.findall(s)}


def formulas(s: str) -> set:
    """Formulas with H, C or N ("OO" in "OOH-OO" is peroxy notation, "HS" in "M06-HS" a functional name)."""
    return {f for f in FORMULA.findall(_norm(s)) if re.search(r"H|C|N", f)}


def _atoms(f: str) -> dict:
    out = defaultdict(int)
    for sym, n in re.findall(rf"({ELEMENT})(\d*)", f):
        out[sym] += int(n or 1)
    return dict(out)


def lookalike(f: str, written: set) -> str:
    """A formula in the text that differs from f by one atom (OH / HO2, NO / NO2, O2 / O3), else ''."""
    a = _atoms(f)
    for g in written:
        b = _atoms(g)
        if g != f and set(a) <= set(b) | {"H"} and sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) == 1:
            return g
    return ""


def _parts(label: str) -> list:
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", label)
    return [label] + ([m.group(1), m.group(2)] if m else [])


def names(label: str, quote: str, extra=()) -> bool:
    """The quote names the node: its name, the part before "(", the abbreviation in "(...)", or an extra name
    (an abbreviation the paper defines, a chemical name of the same molecule)."""
    q = " " + " ".join(_tokens(quote)) + " "
    for c in _parts(label) + list(extra):
        t = _tokens(c)
        if t and (" " + " ".join(t) + " " in q or (len(t) > 2 and sum(w in q.split() for w in t) / len(t) >= 0.6)):
            return True
    return False


def claims() -> list:
    """Every semantic relation of every paper with its quotes and the quotes of its two nodes in that paper."""
    with kb._connect() as conn:
        nodes = {r["id"]: (r["label"], r["type"]) for r in conn.execute("SELECT id, label, type FROM nodes")}
        quotes = defaultdict(list)            # (ref, paper) -> [(quote, loc)]
        for m in conn.execute("SELECT ref, paper_id, quote, loc_json FROM mentions"):
            quotes[(m["ref"], m["paper_id"])].append((m["quote"], json.loads(m["loc_json"] or "{}")))
        titles = {r["id"]: r["title"] for r in conn.execute("SELECT id, title FROM papers")}
        rows = conn.execute("SELECT source, target, relation, paper_id FROM edges WHERE relation IN (%s)" %
                            ",".join("?" * len(RELATION_TYPES)), list(RELATION_TYPES)).fetchall()
    out = []
    for e in rows:
        if e["source"] not in nodes or e["target"] not in nodes or e["paper_id"] not in titles:
            continue
        ref = f"{e['source']}|{e['relation']}|{e['target']}"
        rq = quotes.get((ref, e["paper_id"]), [])
        out.append({"source": e["source"], "target": e["target"], "relation": e["relation"], "paper_id": e["paper_id"],
                    "paper": titles[e["paper_id"]], "source_label": nodes[e["source"]][0],
                    "source_type": nodes[e["source"]][1], "target_label": nodes[e["target"]][0],
                    "target_type": nodes[e["target"]][1], "quotes": rq,
                    "node_quotes": {k: [q for q, _ in quotes.get((e[k], e["paper_id"]), [])] for k in ("source", "target")}})
    return out


def context() -> dict:
    """Abbreviations each paper defines and chemical names of the same molecule (textcheck.py)."""
    import textcheck
    abbr = textcheck.paper_abbreviations()
    ctx = {"abbr": abbr, "chem": {}, "chem_note": textcheck.chem_available()}
    if not ctx["chem_note"]:
        import rates
        with kb._connect() as conn:
            labels = [r["label"] for r in conn.execute("SELECT label FROM nodes WHERE type = 'material'")]
        longs = [v for ab in abbr.values() for v in ab.values()]
        ctx["chem"] = textcheck.chemical_classes(labels + longs + [a for v in rates.AMINES.values() for a in v])
    return ctx


def other_names(label: str, pid: str, ctx: dict) -> list:
    """Other names of a node in a paper: the paper's abbreviation of it (or its long form), chemical synonyms."""
    if not ctx:
        return []
    ab = ctx["abbr"].get(pid, {})
    out = []
    for p in _parts(label):
        pl = p.lower()
        out += [s for s, lf in ab.items() if lf.lower() == pl]
        if p in ab:
            out.append(ab[p])
    for n in list(_parts(label)) + list(out):
        out += ctx["chem"].get(n.lower(), [])
    low = {x.lower() for x in out}
    for s, lf in ab.items():                       # abbreviations of the chemical synonyms
        if lf.lower() in low:
            out.append(s)
    return list(dict.fromkeys(x for x in out if x and x != label))


def features(c: dict, ctx: dict = None) -> dict:
    rel_q = " ".join(q for q, _ in c["quotes"])
    f = {"has_quote": bool(c["quotes"]), "missing_numbers": [], "missing_species": [], "mixups": [],
         "evidence": "grounded", "names_an_end": True}
    grades = [loc.get("evidence") for _, loc in c["quotes"] if loc.get("evidence")]
    if "weak" in grades and "grounded" not in grades:
        f["evidence"] = "weak"
    src = _parts(c["source_label"]) + other_names(c["source_label"], c["paper_id"], ctx)
    tgt = _parts(c["target_label"]) + other_names(c["target_label"], c["paper_id"], ctx)
    f["src_names"], f["tgt_names"] = src, tgt
    if c["quotes"]:
        f["names_an_end"] = names(c["source_label"], rel_q, src[1:]) or names(c["target_label"], rel_q, tgt[1:])
        if ctx is not None:
            import textcheck
            stated = [textcheck.relation_words(q, src, tgt, c["relation"]) for q, _ in c["quotes"]]
            f["relation_words"] = True if True in stated else (False if False in stated else None)
    for end in ("source", "target"):
        label, typ = c[end + "_label"], c[end + "_type"]
        text = rel_q + " " + " ".join(c["node_quotes"][end])
        if typ in NUMERIC_TYPES:
            have = numbers(text)
            f["missing_numbers"] += [f"{x:g} ({label})" for x in sorted(numbers(label)) if x not in have]
        written = formulas(text)
        flat = _norm(text)
        for s in sorted(formulas(label)):
            if s in written or s in flat:         # also inside "kOH+TMA" or "·OH"
                continue
            alt = lookalike(s, written)
            if alt:
                f["mixups"].append(f"{s} in '{label}', but the quote writes {alt}")
            elif text.strip():
                f["missing_species"].append(f"{s} ({label})")
    return f


def names_by_type() -> list:
    """Names used for several disjoint entity types: [{"name", "types": {type: [node ids]}}]."""
    by = defaultdict(lambda: defaultdict(list))
    with kb._connect() as conn:
        for r in conn.execute("SELECT id, type, label FROM nodes"):
            if r["type"] in DISJOINT_TYPES:
                by[" ".join((r["label"] or "").lower().split())][r["type"]].append(r["id"])
    return [{"name": n, "types": dict(t)} for n, t in by.items() if n]


def to_rdf(rows: list, names_list=(), conflicts=()):
    from rdflib import Graph, Literal, Namespace, RDF, URIRef
    ns = Namespace(EX)
    g = Graph()
    for i, s in enumerate(conflicts):             # K10: a material synonym that is another molecule
        n = URIRef(f"{EX}synonym{i}")
        g.add((n, RDF.type, ns.Synonym))
        g.add((n, ns.differentMolecule, Literal(s["why"])))
    for i, nm in enumerate(names_list):
        n = URIRef(f"{EX}name{i}")
        g.add((n, RDF.type, ns.Name))
        for t in nm["types"]:
            g.add((n, ns.entityType, Literal(t)))
    for i, (c, f) in enumerate(rows):
        n = URIRef(f"{EX}claim{i}")
        g.add((n, RDF.type, ns.Claim))
        g.add((n, ns.relation, Literal(c["relation"])))
        g.add((n, ns.sourceType, Literal(c["source_type"])))
        g.add((n, ns.targetType, Literal(c["target_type"])))
        g.add((n, ns.hasQuote, Literal(f["has_quote"])))
        g.add((n, ns.evidence, Literal(f["evidence"])))
        g.add((n, ns.namesAnEnd, Literal(f["names_an_end"])))
        nli = f.get("nli") or {}
        if f.get("relation_words") is False and nli.get("entail", 0) < 0.5:
            g.add((n, ns.relationNotStated, Literal(True)))
        if nli.get("contra", 0) >= NLI_CONTRA:
            g.add((n, ns.nliContradiction, Literal(nli["contra"])))
        for key, prop in (("missing_numbers", ns.missingNumber), ("missing_species", ns.missingSpecies),
                          ("mixups", ns.speciesMixup)):
            for x in f[key]:
                g.add((n, prop, Literal(x)))
    return g


def run(progress=None) -> dict:
    from pyshacl import validate
    from rdflib import Graph, Namespace, RDF
    import textcheck
    progress = progress or (lambda t: None)
    progress("Reading abbreviations and chemical names (Schwartz-Hearst, OPSIN)...")
    ctx = context()
    progress("Checking every relation against its quote and the relation types (rules K1-K8)...")
    rows = [(c, features(c, ctx)) for c in claims()]
    tools = {"abbreviations": sum(len(v) for v in ctx["abbr"].values()),
             "chemistry": ctx["chem_note"] or f"{len(ctx['chem'])} names with a chemical synonym",
             "dependency": textcheck.dep_available() or "spaCy en_core_web_sm",
             "nli": textcheck.nli_available() or textcheck.NLI_MODEL}
    if not textcheck.nli_available():
        progress("NLI model: does each quote entail its relation (K8, K9)...")
        with_q = [(c, f) for c, f in rows if c["quotes"]]
        scores = textcheck.nli_scores([(" ".join(q for q, _ in c["quotes"])[:1200], textcheck.hypothesis(c))
                                       for c, _ in with_q], progress)
        for (c, f), s in zip(with_q, scores):
            f["nli"] = s
    conflicts = textcheck.synonym_conflicts() if not ctx["chem_note"] else []
    names_list = names_by_type()
    g = to_rdf(rows, names_list, conflicts) + Graph().parse(ONTOLOGY)   # the K6 query reads the domain / range table
    _, report, _ = validate(g, shacl_graph=Graph().parse(SHAPES), advanced=True, allow_warnings=True)
    sh = Namespace("http://www.w3.org/ns/shacl#")
    issues = defaultdict(list)
    clashes = []
    for r in report.subjects(RDF.type, sh.ValidationResult):
        focus = str(report.value(r, sh.focusNode))
        msg = str(report.value(r, sh.resultMessage))
        sev = str(report.value(r, sh.resultSeverity)).rsplit("#", 1)[1]
        if "#name" in focus:                       # K7: a name with several disjoint types
            clashes.append(dict(names_list[int(focus.rsplit("name", 1)[1])], severity=sev, message=msg))
            continue
        if "#synonym" in focus:                    # K10: checked again by SHACL, listed like K7
            continue
        i = int(focus.rsplit("claim", 1)[1])
        issues[i].append({"severity": sev, "rule": msg.split(":", 1)[0], "message": msg,
                          "shacl_value": str(report.value(r, sh.value) or "")})
    out_rows = []
    for i, (c, f) in enumerate(rows):
        if issues.get(i):
            out_rows.append({k: c[k] for k in ("source", "target", "relation", "paper_id", "paper", "source_label",
                                                "target_label")} | {"quote": c["quotes"][0][0] if c["quotes"] else "",
                                                                     "page": c["quotes"][0][1].get("page", 0) if c["quotes"] else None,
                                                                     "issues": _detail(issues[i], f)})
    by_rule = defaultdict(int)
    for r in out_rows:
        for x in r["issues"]:
            by_rule[x["rule"]] += 1
    if clashes:
        by_rule["K7 type clash"] = len(clashes)
    if conflicts:
        by_rule["K10 synonym"] = len(conflicts)
    clashes.sort(key=lambda x: x["name"])
    res = {"claims": len(rows), "with_issues": len(out_rows), "by_rule": dict(sorted(by_rule.items(), key=lambda kv: (int(re.match(r"K(\d+)", kv[0]).group(1)), kv[0]))),
           "type_clashes": clashes, "synonym_conflicts": conflicts, "tools": tools,
           "k8": {"decided": sum(f.get("relation_words") is not None for _, f in rows),
                  "stated": sum(f.get("relation_words") is True for _, f in rows)},
           "violations": sum(any(x["severity"] == "Violation" for x in r["issues"]) for r in out_rows),
           "warnings": sum(any(x["severity"] == "Warning" for x in r["issues"]) and
                           not any(x["severity"] == "Violation" for x in r["issues"]) for r in out_rows),
           "rows": out_rows, "claims_by_paper": dict(Counter(c["paper_id"] for c, _ in rows))}
    path = checks_dir() / "kg_rules.json"
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def _detail(issues: list, f: dict) -> list:
    """Add what exactly failed (from the features) to each SHACL result."""
    nli = f.get("nli") or {}
    score = [f"NLI entailment {nli['entail']:.2f}, contradiction {nli['contra']:.2f}"] if nli else []
    what = {"K1 numbers": f["missing_numbers"], "K2 species": f["mixups"] + f["missing_species"],
            "K3 evidence": [f["evidence"]], "K8 relation": score, "K9 NLI": score}
    return [dict({k: v for k, v in x.items() if k != "shacl_value"},
                 value="; ".join(what.get(x["rule"], [])) or x.get("shacl_value", "")) for x in issues]


def checks_dir() -> Path:
    d = Path(kb.DB_PATH).resolve().parent / "checks"
    d.mkdir(parents=True, exist_ok=True)
    return d
