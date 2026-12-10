"""Atom checks: is every atom of the methodology layer (atoms.py) backed by the sentences it cites, and which atoms
should an expert read first?

The atoms are what the generated code is made of (one line of Python each), so an atom that does not follow from
its sentences puts a wrong step into the code. The relation rules K1-K10 (kg_rules.py) do not see atoms; these
rules do, from cheap to expensive:

  A1 number    every number in the atom's code or action (a temperature, a parameter, a threshold) must be written in
               the sentences it cites; a number the method's other evidence has is a Warning (cited the wrong
               sentence), a number no evidence of the method has is a Violation (the model brought it in, which the
               atomization prompt forbids, also for inferred atoms). Small integers (0-3, 10, 100) are not checked:
               they are indices, axes and unit factors.
  A2 name      every technical name of the code's string arguments and of the action (a level of theory such as
               "M06-2X/def2-TZVP", "CCSD(T)", a chemical formula) must be in the cited sentences; same grading as A1.
  A3 source    a described atom whose sentences all come from cited works (hop > 0), or from a page read from a scan
               image (Info): right more often than not, but one step further from the paper.
  A4 NLI       the NLI model of textcheck.py (cross-encoder/nli-deberta-v3-xsmall, CPU, cached): does one of the
               cited sentences, or all of them together, entail the action? A described atom below ENTAIL_MIN is a
               Warning. The model is small and misreads scientific shorthand, so it only flags.
  A5 LLM       optional and paid (llm_review, task "layer"): the LLM reads the cited sentences of the atoms ranked
               highest and answers supported / partly / unsupported. Up to BATCH atoms per request; verdicts are
               cached by the atom's text and sentences, so an unchanged atom is never asked twice.

Review priority (what an expert reads first) = risk x impact x weight:

  risk     how likely the atom is wrong: inferred atoms start higher than described ones; Violations and Warnings
           of A1-A5 add to it; an expert's verdict replaces it (correct -> 0, wrong -> 1)
  impact   the share of its method the atom reaches: the atom itself plus every later atom that reads one of its
           outputs, directly or through other atoms (the data flow of atoms.py), over the method's atom count.
           A wrong atom early in the chain spoils everything after it
  weight   1 + ln(1 + uses): uses = relations of other papers that use / are based on / improve on the method
           (uses_method, uses, based_on, improves_on, grounded_in, part_of), so a method many papers build on
           counts more; at most WEIGHT_MAX, since a generic name ("Density functional theory") also gathers the
           uses of papers that mean a different calculation

The ranked list (top REVIEW_TOP) is what the expert checks. An audit sample of AUDIT atoms, fixed by a hash of the
atoms' keys (so verdicts and new rankings do not move it) and left out of the ranked list, is a uniform sample of
all atoms: the expert's verdicts on it estimate the error rate of the layer, with a 95 % Wilson interval. Expert verdicts are kept in <project>/.paperkg/checks/atom_reviews.json.

Run:  python atomcheck.py "Amine OH reactions"            (A1-A4, writes checks/atoms.json)
      python atomcheck.py "Amine OH reactions" --llm 40   (also A5 for the 40 highest-ranked atoms, 2 requests)
"""
import hashlib
import json
import math

import re
import time

import kb
import kg_rules

ENTAIL_MIN = 0.3      # A4: a described atom whose best entailment is lower is a Warning
TRIVIAL = {0.0, 1.0, 2.0, 3.0, 10.0, 100.0}
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺₀₁₂₃₄₅₆₇₈₉", "0123456789-+0123456789")
WORDS = {4.0: "four", 5.0: "five", 6.0: "six", 7.0: "seven", 8.0: "eight", 9.0: "nine", 12.0: "twelve",
         20.0: "twenty"}
PREMISE_CHARS = 1500  # A4: the joined sentences are cut to this length (the NLI model reads 512 tokens)
BATCH = 20            # A5: atoms per LLM request
WEIGHT_MAX = 2.0      # a generic method name ("Density functional theory") gathers the uses of many papers
REVIEW_TOP = 50
AUDIT = 30
RISK_BASE = {"described": 0.1, "inferred": 0.45}
RISK_ADD = {"Violation": 0.35, "Warning": 0.15}
FEED = ("uses_method", "uses", "based_on", "improves_on", "grounded_in", "part_of")

# the same molecule written as a name in the sentences and as a formula in the code (or the other way round)
SYNONYMS = {"n2": "nitrogen", "o2": "oxygen", "ar": "argon", "he": "helium", "h2o": "water", "oh": "hydroxyl",
            "ho2": "hydroperoxyl", "co2": "carbondioxide", "no": "nitricoxide", "no2": "nitrogendioxide",
            "o3": "ozone", "h2": "hydrogen", "ch4": "methane", "nh3": "ammonia"}
_STRING = re.compile(r"""(["'])([^"'\n]{2,80})\1""")
# technical names: a word with a digit (B3LYP, def2-TZVP, M06-2X, 6-311+G(d,p)) or a capital-letter abbreviation with
# a bracket (CCSD(T)); plain words and snake_case identifiers are not names
_TECH = re.compile(r"(?<![\w-])((?=[\w()+*,/-]*\d)[A-Za-z][\w()+*,/-]*\w\)?|[A-Z]{2,}\([A-Za-z]\))")


def _key(pid, method, atom_id):
    return f"{pid}|{method}|{atom_id}"


def _flat(s: str) -> str:
    """Lower case without spaces, dashes and dots, for finding a name in a sentence ("M06-2X" ~ "M062X")."""
    s = (s or "").translate(SUPER)
    return re.sub(r"[\s\-‐‑‒–—−.·•]", "", kg_rules._norm(s or "")).lower()


def _names(atom) -> set:
    found = set()
    for _, lit in _STRING.findall(atom["code"]):
        if re.search(r"[*=]|\w\(.*[-+*/]", lit) or lit == lit.lower():   # an expression; a key or a command
            continue
        for part in re.split(r"[/;]", lit):
            part = part.strip()
            if _TECH.fullmatch(part) or kg_rules.formulas(part):
                found.add(part)
    for t in _TECH.findall(atom["action"]):
        t = re.sub(r"-[a-z]{3,}$", "", t.rstrip(",/"))           # HO2-forming -> HO2
        if not re.fullmatch(r"[a-z]+_?\d+|\d.*", t):          # step2, x_1, 3D
            found.add(t)
    found |= kg_rules.formulas(atom["action"]) | {f for _, lit in _STRING.findall(atom["code"])
                                                  for f in kg_rules.formulas(lit)}
    return {n for n in found if len(n) > 1}


def _numbers(atom) -> tuple:
    """(plain numbers, powers of ten) of the code and the action; 3.7e-11 gives 3.7 and the power 11. Numbers in
    the keys of a dict or record (r['rate_298']) are names, not values."""
    code = re.sub(r"""(["'])[A-Za-z_][\w-]*\1\s*[:\]]""", " ", atom["code"])
    code = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)[eE][-+]?(\d+)", r"\1 POW\2 ", code)
    powers = {float(x) for x in re.findall(r"POW(\d+)", code)}
    code = re.sub(r"\b[A-Za-z_]\w*", " ", code)                 # x2, log10, step_3: parts of names
    plain = {n for n in kg_rules.numbers(code) | kg_rules.numbers(atom["action"]) if n not in TRIVIAL}
    return plain, powers - TRIVIAL


def _issue(rule, severity, message):
    return {"rule": rule, "severity": severity, "message": message}


def _written(n: float, text: str, nums: set, power=False) -> bool:
    """n is written in the text: as a number, as a percentage (0.4 = 40 %), in words (five), with a reference number
    glued to it ("Gaussian 1634" = Gaussian 16, ref. 34); a power of ten as 10^n, 10-n or 10n (superscript lost)."""
    t = kg_rules._norm((text or "").translate(SUPER))
    v = f"{n:g}"
    if power:                                                   # 10^-13, 10^{-13}, 10⁻¹³, 10-13, 10**-13
        return bool(re.search(rf"10\s*(?:\^|\*\*)?\s*\{{?\s*[-+]?\s*{re.escape(v)}(?![\d.])", t))
    if n in nums or round(n * 100, 6) in nums or round(n / 100, 8) in nums:
        return True
    if n in WORDS and re.search(rf"\b{WORDS[n]}\b", t, re.I):
        return True
    if n == 0.5 and re.search(r"half|½|\^\s*\(?\s*1\s*/\s*2|¹ᐟ²|1/2", t):
        return True
    return bool(re.search(rf"(?<![\d.]){re.escape(v)}\d{{1,2}}(?![\d.])", t))


def _named(f: str, flat: str) -> bool:
    """f (flattened) is in the flattened text, as itself or as the other spelling of SYNONYMS."""
    alt = SYNONYMS.get(f) or next((k for k, v in SYNONYMS.items() if v == f), "")
    return f in flat or bool(alt and alt in flat)


def rule_issues(atom, cited: list, others: list) -> list:
    """A1-A3 for one atom; cited = its evidence items, others = the method's other evidence items."""
    out = []
    ctext = " ".join(e["text"] for e in cited)
    otext = " ".join(e["text"] for e in others)
    cnum, onum = kg_rules.numbers(ctext), kg_rules.numbers(otext)
    plain, powers = _numbers(atom)
    for n, power in sorted([(x, False) for x in plain] + [(x, True) for x in powers]):
        if _written(n, ctext, cnum, power):
            continue
        v = f"10^{n:g}" if power else f"{n:g}"
        if _written(n, otext, onum, power):
            out.append(_issue("A1", "Warning", f"{v} is in the method's evidence, but not in the sentences cited"))
        else:
            out.append(_issue("A1", "Violation", f"{v} is in no evidence sentence of the method"))
    cflat, oflat = _flat(ctext), _flat(otext)
    for name in sorted(_names(atom)):
        f = _flat(name)
        if not f or _named(f, cflat):
            continue
        if _named(f, oflat):
            out.append(_issue("A2", "Warning", f"'{name}' is in the method's evidence, but not in the sentences cited"))
        else:
            out.append(_issue("A2", "Violation", f"'{name}' is in no evidence sentence of the method"))
    if atom["basis"] == "described" and cited:
        if all(e.get("hop", 0) > 0 for e in cited):
            out.append(_issue("A3", "Info", "all cited sentences come from cited works, none from the paper"))
        if all(e.get("scan") for e in cited):
            out.append(_issue("A3", "Info", "all cited text was read from scanned page images"))
    return out


def _flow(steps) -> dict:
    """atom id -> number of later atoms that depend on it (data flow: an atom reads the latest earlier writer of
    each of its inputs)."""
    order = [a for s in steps for a in s["atoms"]]
    parents, writer = {}, {}
    for a in order:
        parents[a["id"]] = {writer[x] for x in a["inputs"] if x in writer}
        for x in a["outputs"]:
            writer[x] = a["id"]
    children = {a["id"]: set() for a in order}
    for c, ps in parents.items():
        for p in ps:
            children[p].add(c)
    reach = {}
    for a in reversed(order):
        r = set(children[a["id"]])
        for c in children[a["id"]]:
            r |= reach[c]
        reach[a["id"]] = r
    return {k: len(v) for k, v in reach.items()}


def _uses(conn) -> dict:
    """method node id -> number of relations that use or build on it."""
    q = f"SELECT target, COUNT(*) FROM edges WHERE relation IN ({','.join('?' * len(FEED))}) GROUP BY target"
    return dict(conn.execute(q, FEED).fetchall())


def _read(name):
    try:
        return json.loads((kg_rules.checks_dir() / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(name, data):
    (kg_rules.checks_dir() / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def _atom_hash(atom, cited):
    return hashlib.sha1(json.dumps([atom["action"], atom["code"], [e["text"] for e in cited]]).encode()).hexdigest()


def collect() -> list:
    """Every atom of the project with its cited sentences, rules A1-A3, data-flow impact and method weight."""
    import atoms as atoms_mod
    atoms_mod.init_table()
    rows = []
    with kb._connect() as conn:
        uses = _uses(conn)
        records = [json.loads(r[0]) for r in conn.execute("SELECT json FROM method_atoms")]
    for d in records:
        ev = {e["id"]: e for e in d.get("evidence", [])}
        reach = _flow(d["steps"])
        n = sum(len(s["atoms"]) for s in d["steps"]) or 1
        u = uses.get(kb.node_id("method", d["method"]), 0)
        for s in d["steps"]:
            for a in s["atoms"]:
                cited = [ev[i] for i in a.get("evidence", []) if i in ev]
                others = [e for i, e in ev.items() if i not in a.get("evidence", [])]
                rows.append({
                    "key": _key(d["paper_id"], d["method"], a["id"]), "paper_id": d["paper_id"], "paper": d["paper"],
                    "method": d["method"], "step": s["n"], "step_text": s["text"], "atom": a["id"],
                    "action": a["action"], "code": a["code"], "basis": a["basis"], "missing": a.get("missing", ""),
                    "evidence": [{k: e.get(k) for k in ("id", "paper", "paper_id", "page", "section", "hop", "text",
                                                        "scan", "table")} for e in cited],
                    "issues": rule_issues(a, cited, others),
                    "downstream": reach.get(a["id"], 0), "impact": round((1 + reach.get(a["id"], 0)) / n, 3),
                    "uses": u, "weight": round(min(WEIGHT_MAX, 1 + math.log1p(u)), 3),
                    "hash": _atom_hash(a, cited)})
    return rows


def nli_check(rows, progress=lambda t: None):
    """A4: best entailment of the action by one cited sentence or by all of them together (described atoms)."""
    import textcheck
    todo = [r for r in rows if r["basis"] == "described" and r["evidence"]]
    pairs, owner = [], []
    for i, r in enumerate(todo):
        prems = [e["text"][:PREMISE_CHARS] for e in r["evidence"]]
        if len(prems) > 1:
            prems.append(" ".join(prems)[:PREMISE_CHARS])
        for p in prems:
            pairs.append((p, r["action"]))
            owner.append(i)
    scores = textcheck.nli_scores(pairs, progress)
    if scores and scores[0] is None:
        return "NLI model not available: " + (textcheck.nli_available() or "could not be loaded")
    best = {}
    for i, sc in zip(owner, scores):
        if sc and sc["entail"] >= best.get(i, {"entail": -1})["entail"]:
            best[i] = sc
    for i, r in enumerate(todo):
        sc = best.get(i)
        if not sc:
            continue
        r["nli"] = sc
        if sc["entail"] < ENTAIL_MIN:
            r["issues"].append(_issue("A4", "Warning", f"no cited sentence entails the action (NLI {sc['entail']:.2f})"))
    return ""


def _apply_llm(rows):
    cache = _read("atom_llm.json") or {}
    for r in rows:
        v = cache.get(r["hash"])
        if not v:
            continue
        r["llm"] = v
        if v["verdict"] == "unsupported":
            r["issues"].append(_issue("A5", "Violation", f"LLM: not supported by the cited sentences ({v['reason']})"))
        elif v["verdict"] == "partly":
            r["issues"].append(_issue("A5", "Warning", f"LLM: partly supported ({v['reason']})"))


def score(rows):
    reviews = _read("atom_reviews.json") or {}
    for r in rows:
        risk = RISK_BASE.get(r["basis"], 0.3)
        sev = [i["severity"] for i in r["issues"]]
        if "Violation" in sev:
            risk += RISK_ADD["Violation"]
        risk += min(2, sev.count("Warning")) * RISK_ADD["Warning"]
        if r.get("llm", {}).get("verdict") == "supported" and "Violation" not in sev:
            risk = min(risk, 0.1)
        risk = min(risk, 0.95)
        rv = reviews.get(r["key"])
        if rv and rv.get("hash") == r["hash"]:      # an expert verdict counts while the atom is unchanged
            r["review"] = rv
            risk = {"correct": 0.0, "wrong": 1.0}.get(rv["verdict"], risk)
        r["risk"] = round(risk, 3)
        r["priority"] = round(risk * r["impact"] * r["weight"], 4)
    rows.sort(key=lambda r: -r["priority"])


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def run(progress=lambda t: None) -> dict:
    """A1-A4 (+ cached A5 verdicts and expert reviews), ranked; writes checks/atoms.json."""
    progress("Atom checks: reading the methodology layer...")
    rows = collect()
    nli_note = nli_check(rows, progress) if rows else ""
    _apply_llm(rows)
    score(rows)
    # the audit sample is fixed by the atoms' keys alone (a hash order), so verdicts and new rankings do not move it;
    # it is a uniform sample of all atoms and is left out of the review list
    audit = sorted(rows, key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())[:AUDIT]
    in_audit = {r["key"] for r in audit}
    review = [r for r in rows if not r.get("review") and r["key"] not in in_audit][:REVIEW_TOP]
    judged = [r for r in audit if r.get("review", {}).get("verdict") in ("correct", "wrong")]
    wrong = sum(r["review"]["verdict"] == "wrong" for r in judged)
    by_rule = {}
    for r in rows:
        for i in r["issues"]:
            b = by_rule.setdefault(i["rule"], {"Violation": 0, "Warning": 0, "Info": 0})
            b[i["severity"]] += 1
    out = {"at": time.strftime("%Y-%m-%d %H:%M"), "atoms": len(rows),
           "methods": len({(r["paper_id"], r["method"]) for r in rows}),
           "described": sum(r["basis"] == "described" for r in rows),
           "inferred": sum(r["basis"] == "inferred" for r in rows),
           "with_violation": sum(any(i["severity"] == "Violation" for i in r["issues"]) for r in rows),
           "with_warning": sum(any(i["severity"] == "Warning" for i in r["issues"]) for r in rows),
           "by_rule": by_rule, "nli": nli_note or "ok",
           "llm_checked": sum("llm" in r for r in rows),
           "reviewed": sum("review" in r for r in rows),
           "review": [r["key"] for r in review], "audit": [r["key"] for r in audit],
           "audit_estimate": {"judged": len(judged), "wrong": wrong, "error_rate_ci95": wilson(wrong, len(judged))},
           "rows": rows}
    _write("atoms.json", out)
    return out


LLM_PROMPT = """Each item below is one atomic operation of a method, written by a model from the evidence sentences listed with it. Judge only whether the evidence sentences support the operation: its action, and every value, name, formula and tool in its code. Use no knowledge of your own. The function and variable names of the code are placeholders of a sketch: do not ask the sentences for them; do check the values, the method, software and level-of-theory names, and the formulas the code passes.

verdict "supported": the sentences state it (rewording is fine).
verdict "partly": the sentences support the operation, but some value, name or detail of it is not in them.
verdict "unsupported": the sentences do not describe this operation, or contradict it.
reason: one short sentence; for partly / unsupported name what is not in the sentences.

{items}
"""
LLM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
    "items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["n", "verdict", "reason"], "properties": {
            "n": {"type": "integer"}, "verdict": {"type": "string", "enum": ["supported", "partly", "unsupported"]},
            "reason": {"type": "string"}}}}}}


def llm_review(limit: int = 40, progress=lambda t: None) -> dict:
    """A5 for the highest-ranked atoms that have evidence and no cached verdict (ceil(limit / BATCH) requests)."""
    from extractor import complete, last_model
    data = _read("atoms.json") or run(progress)
    cache = _read("atom_llm.json") or {}
    todo = [r for r in data["rows"] if r["evidence"] and r["hash"] not in cache][:limit]
    asked = 0
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        items = "\n\n".join(
            f"Item {n}. Method: {r['method']}; step: {r['step_text']}\nAction: {r['action']}\nCode: {r['code']}\n"
            "Evidence:\n" + "\n".join(f"- {e['text'][:1200]}" for e in r["evidence"])
            for n, r in enumerate(part, 1))
        progress(f"LLM check of atoms {i + 1}-{i + len(part)} of {len(todo)}...")
        ans = json.loads(complete([{"role": "user", "content": LLM_PROMPT.format(items=items)}], "layer",
                                  LLM_SCHEMA, timeout_s=300, reasoning="low", label="atom check"))
        asked += 1
        model = last_model()
        for v in ans["items"]:
            if 1 <= v["n"] <= len(part):
                cache[part[v["n"] - 1]["hash"]] = {"verdict": v["verdict"], "reason": v["reason"], "model": model,
                                                   "at": time.strftime("%Y-%m-%d")}
        _write("atom_llm.json", cache)
    result = run(progress)
    result["llm_requests"] = asked
    return result


def record_review(key: str, verdict: str, note: str = "", by: str = "") -> dict:
    """An expert's verdict on one atom: correct / wrong / unclear (kept while the atom is unchanged)."""
    if verdict not in ("correct", "wrong", "unclear"):
        raise ValueError("verdict must be correct, wrong or unclear")
    data = _read("atoms.json") or run()
    row = next((r for r in data["rows"] if r["key"] == key), None)
    if row is None:
        raise ValueError(f"No atom {key!r}")
    reviews = _read("atom_reviews.json") or {}
    reviews[key] = {"verdict": verdict, "note": note, "by": by, "at": time.strftime("%Y-%m-%d %H:%M"),
                    "hash": row["hash"]}
    _write("atom_reviews.json", reviews)
    return reviews[key]


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    import projects
    ap = argparse.ArgumentParser(description="Atom checks A1-A5 and the expert review list")
    ap.add_argument("project")
    ap.add_argument("--llm", type=int, default=0, help="also ask the LLM about this many top-ranked atoms (A5)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    p = projects._find(projects._load(), args.project)
    if p is None:
        sys.exit(f"No project {args.project!r}")
    kb.PAPERS_DIR = Path(p["folder"])          # not open_project(): that would switch the app's current project
    kb.DB_PATH = str(projects.db_of(p["folder"]))
    env = Path(__file__).resolve().parent / ".env"            # model settings and keys, as app.py reads them
    if args.llm and env.exists():
        import os
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
    say = lambda t: print(t, flush=True)  # noqa: E731
    res = llm_review(args.llm, say) if args.llm else run(say)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "review", "audit")}, indent=1))
    rows = {r["key"]: r for r in res["rows"]}
    print("\nTop 10 for expert review:")
    for k in res["review"][:10]:
        r = rows[k]
        print(f"  {r['priority']:.3f}  risk {r['risk']:.2f} impact {r['impact']:.2f} w {r['weight']:.2f}  "
              f"[{r['basis']}] {r['method'][:40]} / {r['atom']}: {r['action'][:70]}")
        for i in r["issues"]:
            if i["severity"] != "Info":
                print(f"         {i['rule']} {i['severity']}: {i['message']}")
