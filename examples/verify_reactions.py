"""Deterministic checks that code and papers agree (no LLM), in four layers:

  1. structure   every reaction from amine_oh_graph.py is re-validated: SMILES parse, atoms, charge and spin
                 conserved (the Reaction model). Failing means the reaction is wrong.
  2. formulas    the rate formula in kinetics.py, called with SymPy symbols, must equal the formula written in a
                 paper (simplify(paper / code) == 1); the same code called with pint quantities must be
                 dimensionally consistent and return the unit of A.
  3. numbers     the code must reproduce numbers printed in the papers: a constant, and every row of SAR tables
                 (k(298 K) from A, n, Ea), within a tolerance.
  4. semantics   reactions and their cited passages are written as RDF and checked with SHACL rules
                 (verify_specs/amine_oh_shapes.ttl): a kept reaction needs a passage about its own oxidant that
                 names the same site; a branching ratio must be written in a cited passage. The text features
                 (oxidant, site, numbers) are read with fixed keyword rules, so this layer shows "supported by a
                 passage", not "proven".
  5. reproduction  results of papers are recomputed, not only quoted (reproduce.py): Galano 2008 (refit of the
                 calculated k(T) table against the paper's stated Arrhenius parameters, fit equations, branching
                 ratio sums and comparisons with experiment) and Atkinson 1987 (sar_oh.py implements the SAR and
                 must give the paper's calculated rate constants of Table VII).

Every quote in verify_specs/amine_oh_kinetics.json is first looked up in the knowledge base (paper and page):
a formula or table that is not in the papers is reported, not used. The hand translation of a quote into a
formula is the one step no program checks; its "reading" field says how it was read.

Usage (from the program folder):
  python examples/verify_reactions.py                 all examples/out/*_oh_reactions.json
  python examples/verify_reactions.py MEA AMP         some of them
  python examples/verify_reactions.py --kb <path>     another knowledge_base.db
Output: examples/out/verification.json and a summary on screen.
"""
import json
import math
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import kinetics                                   # noqa: E402  the code checked in layers 2 and 3
import reproduce                                  # noqa: E402  layer 5
from amine_oh_graph import Reaction               # noqa: E402  the typed model of layer 1

SPECS = HERE / "verify_specs"
OUT = HERE / "out"
DEFAULT_KB = ROOT / "papers" / "Amine OH reactions" / ".paperkg" / "knowledge_base.db"
EX = "http://example.org/paperkg/amine-oh#"


# ---------------------------------------------------------------- knowledge base lookups

class Library:
    def __init__(self, kb: Path):
        self.db = sqlite3.connect(f"file:{kb}?mode=ro", uri=True)

    def page_text(self, title: str, page: int) -> list[str]:
        return [t for (t,) in self.db.execute(
            "SELECT p.text FROM passages p JOIN papers pp ON pp.id = p.paper_id WHERE pp.title = ? AND p.page = ?",
            (title, page))]

    def grounded(self, title: str, page: int, quote: str) -> bool:
        """The quote is in the text of that page (whitespace differences ignored)."""
        q = " ".join(quote.split())
        return any(q in " ".join(t.split()) for t in self.page_text(title, page))


# ---------------------------------------------------------------- layer 1

def layer1(reaction: dict) -> tuple[bool, str]:
    try:
        Reaction.model_validate(reaction)
        return True, ""
    except Exception as e:                       # pydantic ValidationError, RDKit errors
        return False, str(e).splitlines()[-1] if str(e) else type(e).__name__


# ---------------------------------------------------------------- layer 2

def _code_symbolic(spec: dict, syms: dict):
    import sympy
    kinetics.exp = sympy.exp                     # the same code, evaluated on symbols
    try:
        fn = getattr(kinetics, spec["code"]["function"])
        return fn(**{arg: syms[name] for arg, name in spec["code"]["args"].items()})
    finally:
        kinetics.exp = math.exp


def _code_units(spec: dict, ureg):
    """Call the code with pint quantities; exp() accepts only dimensionless arguments."""
    def qexp(x):
        return math.exp(x.to("dimensionless").magnitude if hasattr(x, "to") else x)
    sample = {"T": 298.0, "T0": 1.0, "A": 1.0, "n": 1.5,
              "Ea": {"K": 1000.0, "kJ/mol": 50.0, "cal/mol": 10000.0, "kcal/mol": 10.0}}
    R_value = {"J/mol/K": kinetics.R, "cal/mol/K": kinetics.R_CAL}
    vals = {}
    for name, unit in spec["units"].items():
        if name == "R":
            vals[name] = ureg.Quantity(R_value[unit], unit)
        elif name == "Ea":
            vals[name] = ureg.Quantity(sample["Ea"][unit], unit)
        elif unit:
            vals[name] = ureg.Quantity(sample[name], unit)
        else:
            vals[name] = sample[name]
    kinetics.exp = qexp
    try:
        fn = getattr(kinetics, spec["code"]["function"])
        k = fn(**{arg: vals[name] for arg, name in spec["code"]["args"].items()})
    finally:
        kinetics.exp = math.exp
    want = ureg.Quantity(1, spec["units"]["A"]).dimensionality
    return k.dimensionality == want, f"{k.units:~}"


def layer2(lib: Library, specs: list) -> list:
    import pint
    import sympy
    ureg = pint.UnitRegistry()
    out = []
    for s in specs:
        r = {"id": s["id"], "paper": s["paper"], "page": s["page"], "quote": s["quote"], "reading": s["reading"],
             "paper_formula": s["paper_formula"]}
        r["grounded"] = lib.grounded(s["paper"], s["page"], s["quote"])
        names = set(re.findall(r"[A-Za-z_]\w*", s["paper_formula"])) - {"exp"} | set(s["code"]["args"].values())
        syms = {n: sympy.Symbol(n, positive=True) for n in names}
        if "n" in syms:
            syms["n"] = sympy.Symbol("n", real=True)
        paper = sympy.sympify(s["paper_formula"], locals=syms)
        code = _code_symbolic(s, syms)
        sub = {syms[k]: v for k, v in s.get("substitute", {}).items() if k in syms}
        paper, code = paper.subs(sub), code.subs(sub)
        r["code_formula"] = str(code)
        r["equivalent"] = sympy.simplify(sympy.powsimp(paper / code, force=True)) == 1
        try:
            ok, unit = _code_units(s, ureg)
            r["units_ok"], r["units"] = ok, f"k in {unit}, A in {s['units']['A']}"
        except pint.DimensionalityError as e:
            r["units_ok"], r["units"] = False, f"dimension error: {e}"
        out.append(r)
    # control: the unit check must reject a unit mix-up (Ea in kJ/mol given to the function that expects K)
    bad = dict(specs[0], units=dict(specs[0]["units"], Ea="kJ/mol"))
    try:
        ok, _ = _code_units(bad, ureg)
        caught = not ok
    except pint.DimensionalityError:
        caught = True
    out.append({"id": "control", "check": "Ea in kJ/mol passed to modified_arrhenius_K (expects K)",
                "rejected": caught})
    # control: the formula check must reject a sign error (exp(+Ea/T) against the code's exp(-Ea/T))
    syms = {n: sympy.Symbol(n, positive=True) for n in ("A", "T", "T0", "Ea")}
    syms["n"] = sympy.Symbol("n", real=True)
    wrong = sympy.sympify("A*(T/T0)**n*exp(Ea/T)", locals=syms)
    same = sympy.simplify(sympy.powsimp(wrong / _code_symbolic(specs[0], syms), force=True)) == 1
    out.append({"id": "control", "check": "paper formula with the sign of Ea flipped", "rejected": not same})
    return out


# ---------------------------------------------------------------- layer 3

ROW = re.compile(r"(?P<label>\S+)\s+(?P<m>\d+\.\d+) × 10(?P<e>[−-]?\d+)\s+(?P<A>\d+\.\d+E[+-]\d+)\s+"
                 r"(?P<n>\d+(?:\.\d+)?)\s+(?P<Ea>[−-]?\d+)")


def _num(s: str) -> float:
    return float(s.replace("−", "-"))


def layer3(lib: Library, spec: dict) -> dict:
    out = {"constants": [], "tables": []}
    for c in spec["constants"]:
        code = getattr(kinetics, c["code"])
        out["constants"].append({"id": c["id"], "paper_value": c["value"], "code": c["code"], "code_value": code,
                                 "grounded": lib.grounded(c["paper"], c["page"], c["quote"]),
                                 "ok": abs(code - c["value"]) <= c["rel_tol"] * abs(c["value"])})
    for t in spec["tables"]:
        texts = lib.page_text(t["paper"], t["page"])
        res = {"id": t["id"], "paper": t["paper"], "page": t["page"], "rel_tol": t["rel_tol"],
               "grounded": any(t["caption_quote"] in x for x in texts), "rows": []}
        if res["grounded"]:
            for x in texts:
                for m in ROW.finditer(x):
                    k_paper = float(m["m"]) * 10 ** int(_num(m["e"]))
                    A, n, Ea = float(m["A"]), float(m["n"]), _num(m["Ea"])
                    k_code = kinetics.modified_arrhenius_K(t["T"], A, n, Ea)
                    notes = set(re.sub(r"[q)\-]", "", m["label"]).split(",")) & set(t["footnotes"])
                    dev = k_code / k_paper - 1
                    res["rows"].append({"row": m.group(0), "k_paper": k_paper, "k_code": k_code,
                                        "deviation": dev, "footnotes": sorted(notes),
                                        "ok": abs(dev) <= t["rel_tol"]})
        out["tables"].append(res)
    return out


# ---------------------------------------------------------------- layer 4

DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
OXIDANTS = {"OH": re.compile(r"\bOH\b(?![- ]?(group|groups|functional|substitu))"), "HO2": re.compile(r"\bHO2\b")}
SITES = {   # fixed keyword rules: code site kind -> how papers name it
    "N-H (amino)": r"\bN-H\b|abstraction (at|from) (the )?NH2|amino hydrogen",
    "alpha C-H (next to N)": r"\balpha\b|α|(methylene|CH2|C|carbon)( group| site| atom)? (next to|adjacent to|bonded to)"
                             r" the (amine|amino|NH2|nitrogen)",
    "C-H next to OH": r"\bbeta\b|β|(methylene|CH2|C|carbon)( group| site| atom)? (next to|adjacent to|bonded to)"
                      r" the (OH|hydroxyl)",
    "O-H (hydroxyl)": r"\bO-H\b|hydroxyl (H|hydrogen)|abstraction (at|from) (the )?OH group",
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\bHO ?2\b", "HO2", (s or "").translate(DASHES)))


def text_features(sentence: str, title: str) -> dict:
    s, t = _norm(sentence), _norm(title)
    ox = {k for k, p in OXIDANTS.items() if p.search(s)} or {k for k, p in OXIDANTS.items() if p.search(t)}
    sites = {k for k, p in SITES.items() if re.search(p, s, re.I)}
    nums = set()
    for m in re.finditer(r"(?<![\w.])(\d*\.\d+|\d+)(\s*%)?", s):
        v = float(m.group(1))
        nums.add(v / 100 if m.group(2) else v)
    return {"oxidants": ox, "sites": sites, "numbers": nums}


def _ratio(text) -> float | None:
    m = re.match(r"\s*(\d*\.\d+|\d+)(\s*%)?", str(text or ""))
    if not m:
        return None
    return float(m.group(1)) / 100 if m.group(2) else float(m.group(1))


def layer4(runs: dict, struct: dict) -> dict:
    from pyshacl import validate
    from rdflib import BNode, Graph, Literal, Namespace, RDF, URIRef
    from rdflib.namespace import SH
    ns = Namespace(EX)
    g = Graph()
    for label, data in runs.items():
        oxidant = "OH"                           # amine_oh_graph.py: always amine + OH
        for i, r in enumerate(data["reactions"]):
            node = URIRef(f"{EX}{label}/r{i}")
            g.add((node, RDF.type, ns.Reaction))
            g.add((node, ns.oxidant, Literal(oxidant)))
            g.add((node, ns.siteKind, Literal(r["site"]["kind"])))
            g.add((node, ns.balanced, Literal(struct[(label, i)][0])))
            lit = r.get("literature") or {}
            if lit.get("verdict"):
                g.add((node, ns.verdict, Literal(lit["verdict"])))
            b = _ratio(lit.get("branching_ratio"))
            if b is not None:
                g.add((node, ns.branchingRatio, Literal(b)))
            for j, e in enumerate(lit.get("evidence", [])):
                ev = URIRef(f"{EX}{label}/r{i}/e{j}")
                g.add((node, ns.hasEvidence, ev))
                g.add((ev, RDF.type, ns.Evidence))
                g.add((ev, ns.paper, Literal(e["paper"])))
                g.add((ev, ns.page, Literal(e["page"])))
                f = text_features(e.get("best_sentence", ""), e["paper"])
                for x in f["oxidants"]:
                    g.add((ev, ns.aboutOxidant, Literal(x)))
                for x in f["sites"]:
                    g.add((ev, ns.namesSite, Literal(x)))
                for x in f["numbers"]:
                    g.add((ev, ns.containsNumber, Literal(x)))
    shapes = Graph().parse(SPECS / "amine_oh_shapes.ttl")
    _, report, _ = validate(g, shacl_graph=shapes, advanced=True)
    found = {}
    for res in report.subjects(RDF.type, SH.ValidationResult):
        focus = str(report.value(res, SH.focusNode))
        sev = str(report.value(res, SH.resultSeverity)).split("#")[-1]
        found.setdefault(focus, []).append({"severity": sev, "message": str(report.value(res, SH.resultMessage))})
    g.serialize(OUT / "verification_graph.ttl", format="turtle")
    return found


# ---------------------------------------------------------------- run

def status(ok1: bool, lit: dict, issues: list) -> str:
    sev = {i["severity"] for i in issues}
    if not ok1 or "Violation" in sev:
        return "failed"
    v = (lit or {}).get("verdict")
    if not v:
        return "unchecked"
    return {"keep": "supported by literature", "drop": "dropped by literature"}.get(v, "uncertain")


def main():
    args = [a for a in sys.argv[1:]]
    kb = DEFAULT_KB
    if "--kb" in args:
        kb = Path(args.pop(args.index("--kb") + 1))
        args.remove("--kb")
    files = [OUT / f"{a}_oh_reactions.json" for a in args] or sorted(OUT.glob("*_oh_reactions.json"))
    runs = {f.name.split("_oh_reactions")[0]: json.loads(f.read_text(encoding="utf-8")) for f in files}
    lib = Library(kb)
    spec = json.loads((SPECS / "amine_oh_kinetics.json").read_text(encoding="utf-8"))

    # controls: copies that must fail (layer 1: one H atom removed from a product; layer 4: a branching ratio
    # that no cited passage contains). They show the checks can fail; they are not part of the results.
    kept = next((r for d in runs.values() for r in d["reactions"] if (r.get("literature") or {}).get("verdict") == "keep"), None)
    first = next(iter(runs.values()))["reactions"][0]
    broken = json.loads(json.dumps(first))
    broken["products"][1]["smiles"] = "[OH]"     # H2O -> OH: one H atom missing, spin also off
    broken["products"][1]["multiplicity"] = 2
    controls = {"CONTROL": {"reactions": [broken] + ([dict(json.loads(json.dumps(kept)), literature=dict(
        kept["literature"], branching_ratio="0.5"))] if kept else [])}}

    struct = {(label, i): layer1(r) for label, d in {**runs, **controls}.items() for i, r in enumerate(d["reactions"])}
    found = layer4({**runs, **controls}, struct)
    ctrl = [{"check": "product with one H atom missing", "rejected": not struct[("CONTROL", 0)][0]}]
    if kept:
        ctrl.append({"check": "kept reaction with branching ratio 0.5 not in any passage",
                     "rejected": any(i["message"].startswith("R5") for i in found.get(f"{EX}CONTROL/r1", []))})
    reactions = []
    for label, d in runs.items():
        for i, r in enumerate(d["reactions"]):
            ok1, why = struct[(label, i)]
            issues = found.get(f"{EX}{label}/r{i}", [])
            reactions.append({"amine": label, "site": r["site"]["kind"],
                              "products": [m["smiles"] for m in r["products"]],
                              "layer1": "pass" if ok1 else f"fail: {why}",
                              "verdict": (r.get("literature") or {}).get("verdict"),
                              "issues": issues, "status": status(ok1, r.get("literature"), issues)})
    formulas = layer2(lib, spec["formulas"])
    numbers = layer3(lib, spec)
    repro = reproduce.run(lib, spec, runs)
    result = {"knowledge_base": str(kb), "reactions": reactions, "controls": ctrl, "formulas": formulas,
              "numbers": numbers, "reproductions": repro}
    (OUT / "verification.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")

    print("Layers 1 + 4: reactions")
    for r in reactions:
        print(f"  {r['amine']:4} {r['site']:24} layer1 {r['layer1']:5} -> {r['status']}")
        for i in r["issues"]:
            if i["severity"] != "Info":
                print(f"       {i['severity']}: {i['message']}")
    for c in ctrl:
        print(f"  control: {c['check']}: {'rejected' if c['rejected'] else 'NOT rejected'}")
    print("Layer 2: formulas (paper vs kinetics.py)")
    for f in formulas:
        if f["id"] == "control":
            print(f"  control: {f['check']}: {'rejected' if f['rejected'] else 'NOT rejected'}")
            continue
        print(f"  {f['id']} quote in KB: {f['grounded']}, same formula: {f['equivalent']}, units: "
              f"{'ok' if f['units_ok'] else 'FAIL'} ({f['units']})  [{f['paper'][:50]}, p. {f['page']}]")
    print("Layer 3: numbers")
    for c in numbers["constants"]:
        print(f"  {c['id']} quote in KB: {c['grounded']}, paper {c['paper_value']} vs code {c['code']} = "
              f"{c['code_value']:.4f}: {'ok' if c['ok'] else 'FAIL'}")
    for t in numbers["tables"]:
        rows = t["rows"]
        plain = [x for x in rows if not x["footnotes"]]
        print(f"  {t['id']} caption in KB: {t['grounded']}, rows {len(rows)}, reproduced within "
              f"{t['rel_tol']:.0%}: {sum(x['ok'] for x in rows)}; rows without footnotes: "
              f"{sum(x['ok'] for x in plain)} / {len(plain)}; largest deviation "
              f"{max((abs(x['deviation']) for x in rows), default=0):.1%}")
        for x in rows:
            if not x["ok"]:
                print(f"      off by {x['deviation']:+.0%} (footnotes {','.join(x['footnotes']) or '-'}): {x['row']}")
    reproduce.show(repro)
    # for the KG generator (Checks and Approaches tabs): <project>/.paperkg/checks/
    cdir = Path(kb).parent / "checks"
    cdir.mkdir(exist_ok=True)
    at = __import__("time").strftime("%Y-%m-%d %H:%M")
    (cdir / "reproductions.json").write_text(json.dumps(dict(reproduce.items(repro, spec, formulas, numbers), at=at), indent=1,
                                                        ensure_ascii=False, default=float), encoding="utf-8")
    import cnl_check                               # controlled-language facts (rewrites cached; no LLM here)
    cnl = [x for label, d in runs.items() for x in cnl_check.check_run(label, d, cnl_check.ALIASES.get(label, [label]),
                                                                        use_llm=False)]
    (cdir / "reactions.json").write_text(json.dumps({"at": at, "reactions": reactions, "controls": ctrl, "cnl": cnl,
                                                     "formulas": formulas, "numbers": numbers}, indent=1,
                                                    ensure_ascii=False, default=float), encoding="utf-8")
    # OntoKin / OntoSpecies: the generated reactions and the printed Arrhenius expressions of the reproduced papers
    sys.path.insert(0, str(ROOT))
    import ontology_map
    arr = [{"id": f"galano2008-{e['amine']}", "label": f"OH + {e['amine']} (Galano 2008, as printed)", "A": e["A"],
            "A_units": "cm3 molecule-1 s-1", "n": 0, "Ea": -e["exponent"], "Ea_units": "K (printed as x/RT; see Checks)",
            "source": spec["reproductions"]["galano2008"]["paper"]} for e in spec["reproductions"]["galano2008"]["equations"]]
    arr += [{"id": f"li2014-{k}", "label": t["name"] + " (Li 2014, as printed)", "A": t["A"], "A_units": "cm3 mol-1 s-1",
             "n": t["n"], "Ea": -t["x"], "Ea_units": "K", "source": spec["reproductions"]["li2014"]["paper"]}
            for k, t in enumerate(spec["reproductions"]["li2014"]["tables"])]
    (cdir / "reactions_ontokin.ttl").write_text(ontology_map.reactions_turtle(runs, arr), encoding="utf-8")
    print(f"written for the KG generator: {cdir}")
    print(f"written: {OUT / 'verification.json'}, {OUT / 'verification_graph.ttl'}")


if __name__ == "__main__":
    main()
