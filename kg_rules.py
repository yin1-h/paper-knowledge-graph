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
NUMERIC_TYPES = {"result", "condition", "metric"}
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


def names(label: str, quote: str) -> bool:
    """The quote names the node: its name, the part before "(", or the abbreviation in "(...)"."""
    q = " " + " ".join(_tokens(quote)) + " "
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", label)
    cands = [label] + ([m.group(1), m.group(2)] if m else [])
    for c in cands:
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


def features(c: dict) -> dict:
    rel_q = " ".join(q for q, _ in c["quotes"])
    f = {"has_quote": bool(c["quotes"]), "missing_numbers": [], "missing_species": [], "mixups": [],
         "evidence": "grounded", "names_an_end": True}
    grades = [loc.get("evidence") for _, loc in c["quotes"] if loc.get("evidence")]
    if "weak" in grades and "grounded" not in grades:
        f["evidence"] = "weak"
    if c["quotes"]:
        f["names_an_end"] = names(c["source_label"], rel_q) or names(c["target_label"], rel_q)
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


def to_rdf(rows: list):
    from rdflib import Graph, Literal, Namespace, RDF, URIRef
    ns = Namespace(EX)
    g = Graph()
    for i, (c, f) in enumerate(rows):
        n = URIRef(f"{EX}claim{i}")
        g.add((n, RDF.type, ns.Claim))
        g.add((n, ns.hasQuote, Literal(f["has_quote"])))
        g.add((n, ns.evidence, Literal(f["evidence"])))
        g.add((n, ns.namesAnEnd, Literal(f["names_an_end"])))
        for key, prop in (("missing_numbers", ns.missingNumber), ("missing_species", ns.missingSpecies),
                          ("mixups", ns.speciesMixup)):
            for x in f[key]:
                g.add((n, prop, Literal(x)))
    return g


def run(progress=None) -> dict:
    from pyshacl import validate
    from rdflib import Graph, Namespace, RDF
    if progress:
        progress("Checking every relation against its quote (rules K1-K5)...")
    rows = [(c, features(c)) for c in claims()]
    g = to_rdf(rows)
    _, report, _ = validate(g, shacl_graph=Graph().parse(SHAPES), advanced=True, allow_warnings=True)
    sh = Namespace("http://www.w3.org/ns/shacl#")
    issues = defaultdict(list)
    for r in report.subjects(RDF.type, sh.ValidationResult):
        i = int(str(report.value(r, sh.focusNode)).rsplit("claim", 1)[1])
        issues[i].append({"severity": str(report.value(r, sh.resultSeverity)).rsplit("#", 1)[1],
                          "rule": str(report.value(r, sh.resultMessage)).split(":", 1)[0],
                          "message": str(report.value(r, sh.resultMessage)),
                          })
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
    res = {"claims": len(rows), "with_issues": len(out_rows), "by_rule": dict(sorted(by_rule.items())),
           "violations": sum(any(x["severity"] == "Violation" for x in r["issues"]) for r in out_rows),
           "warnings": sum(any(x["severity"] == "Warning" for x in r["issues"]) and
                           not any(x["severity"] == "Violation" for x in r["issues"]) for r in out_rows),
           "rows": out_rows, "claims_by_paper": dict(Counter(c["paper_id"] for c, _ in rows))}
    path = checks_dir() / "kg_rules.json"
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


def _detail(issues: list, f: dict) -> list:
    """Add what exactly failed (from the features) to each SHACL result."""
    what = {"K1 numbers": f["missing_numbers"], "K2 species": f["mixups"] + f["missing_species"],
            "K3 evidence": [f["evidence"]]}
    return [dict(x, value="; ".join(what.get(x["rule"], []))) for x in issues]


def checks_dir() -> Path:
    d = Path(kb.DB_PATH).resolve().parent / "checks"
    d.mkdir(parents=True, exist_ok=True)
    return d
