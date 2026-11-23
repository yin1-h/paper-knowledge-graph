"""Controlled-language check of literature evidence with Attempto Controlled English (ACE) and its parser APE.

The step "text -> logic" is where an LLM can slip. Here it is split in two:
  1. rewrite  the LLM (ANSWER_MODEL, one request for all evidence sentences of a run; cached) restates each cited
              sentence in ACE, using ONLY the templates below, or nothing when the sentence states no such fact
  2. parse    APE (Attempto Parsing Engine, github.com/Attempto/APE, run locally) turns each ACE sentence into a
              Discourse Representation Structure (DRS, first-order logic); a sentence that is not ACE or uses a word
              outside the lexicon (verify_specs/ace_lexicon.pl) is rejected by APE, never guessed. The fact is then read
              from the DRS conditions, not from the sentence string.
Then deterministic checks:
  grounded   every name and number of the fact is written in the original sentence (the rewrite added nothing)
  agrees     a kept reaction has a fact about its own site; a stated branching ratio equals the fact's number

ACE templates (amine + OH H abstraction; multi-word terms with hyphens, as ACE requires):
  P1  <oxidant> abstracts a hydrogen-atom from the <site> of <amine>.
  P2  The branching-ratio of the abstraction of <oxidant> from the <site> of <amine> is <number>.
  P3  The abstraction of <oxidant> from the <site> of <amine> is dominant | minor.
  <site>: amino-group | alpha-carbon | beta-carbon | hydroxyl-group     <oxidant>: OH | HO2 | Cl | NO3 | O3
DRS read for P2, e.g.: object(C,'branching-ratio'), relation(C,of,D), object(D,abstraction), relation(D,of,named('OH')),
modifier_pp(A,from,B), object(B,'amino-group'), relation(B,of,named('MEA')), predicate(A,be,C,real(0.38)).

APE: APE_EXE (default D:/RFC project/tools/APE/ape.exe, built with SWI-Prolog by make_exe.bat). Without it the
DRS stored in the cache is used, so verify_reactions.py runs on any computer.

Usage: python examples/cnl_check.py MEA     (rewrites with the LLM on the first run, then uses the cache)
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "out" / "cnl_cache.json"
LEXICON = HERE / "verify_specs" / "ace_lexicon.pl"
APE_EXE = Path(os.environ.get("APE_EXE", r"D:\RFC project\tools\APE\ape.exe"))
SWIPL_BIN = Path(os.environ.get("SWIPL_BIN", r"C:\Program Files\swipl\bin"))
SITES = {"amino-group": "N-H (amino)", "alpha-carbon": "alpha C-H (next to N)",
         "beta-carbon": "C-H next to OH", "hydroxyl-group": "O-H (hydroxyl)"}
OXIDANTS = {"OH", "HO2", "Cl", "NO3", "O3"}
TEMPLATES = """P1  <oxidant> abstracts a hydrogen-atom from the <site> of <amine>.
P2  The branching-ratio of the abstraction of <oxidant> from the <site> of <amine> is <number>.
P3  The abstraction of <oxidant> from the <site> of <amine> is dominant.   (or: is minor.)
<site> is one of: amino-group, alpha-carbon, beta-carbon, hydroxyl-group.  <oxidant> is one of: OH, HO2, Cl, NO3, O3.
<amine> is one of: MEA, MMEA, DMEA, AMP, PZ.  <number> is a decimal number such as 0.38."""
# how a site may be written in the original sentence (for the grounding check)
SITE_WORDS = {"amino-group": r"N-H|NH2|amin|N site", "alpha-carbon": r"α|alpha|\ba\b|next to the amin|adjacent to the NH2|methylene",
              "beta-carbon": r"β|beta|\bb\b|next to the (OH|hydroxyl)", "hydroxyl-group": r"O-H|hydroxyl|OH group"}
ALIASES = {"MEA": ["MEA", "monoethanolamine", "ethanolamine", "ethanol amine", "HOCH2CH2NH2"],
           "AMP": ["AMP", "2-amino-2-methyl-1-propanol"], "PZ": ["PZ", "piperazine"]}


# ---------------------------------------------------------------- ACE -> DRS (APE) -> fact

def to_ace(sentence: str) -> str:
    """Spelling only: multi-word terms joined by hyphens; the earlier template order "abstraction from the <site> of
    <amine> by <oxidant>" moved to ACE order (a passive "by" phrase needs a passive verb in ACE)."""
    s = re.sub(r"\s+", " ", sentence.strip())
    for a, b in (("hydrogen atom", "hydrogen-atom"), ("amino group", "amino-group"), ("alpha carbon", "alpha-carbon"),
                 ("beta carbon", "beta-carbon"), ("hydroxyl group", "hydroxyl-group"), ("branching ratio", "branching-ratio")):
        s = s.replace(a, b)
    return re.sub(r"\b([Tt]he) abstraction from the (\S+) of (\S+) by (\S+) is", r"\1 abstraction of \4 from the \2 of \3 is", s)


def ape(text: str) -> dict:
    """{'drs': Prolog DRS term} or {'error': APE's message}."""
    env = dict(os.environ, PATH=str(SWIPL_BIN) + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([str(APE_EXE), "-text", text, "-ulexfile", str(LEXICON), "-solo", "drs"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace", cwd=str(APE_EXE.parent), env=env, timeout=60)
    out = p.stdout.strip()
    if out.startswith("drs("):
        return {"drs": out}
    m = re.search(r'type="sentence".*?value="([^"]*)".*?repair="([^"]*)"', out, re.S) or \
        re.search(r'value="([^"]*)"\s+repair="([^"]*)"', out, re.S)
    return {"error": (m.group(1) + " | " + m.group(2)).replace("&lt;", "<").replace("&gt;", ">") if m else out[:300] or p.stderr[:300]}


def drs_fact(drs: str):
    """Read the fact from the DRS conditions (None when they are not one of the templates)."""
    obj = dict(re.findall(r"object\((\w+),'?([\w-]+)'?,", drs))
    rel = {(a, b): c for a, b, c in re.findall(r"relation\((\w+),of,(named\('?([\w-]+)'?\)|\w+)\)", drs) for c in [c]}
    named_of = {a: n for a, full, n in re.findall(r"relation\((\w+),of,(named\('?([\w-]+)'?\))\)", drs)}
    var_of = {a: b for a, b in re.findall(r"relation\((\w+),of,(\w+)\)", drs) if not b.startswith("named")}
    pp_from = re.findall(r"modifier_pp\((\w+),from,(\w+)\)", drs)
    site_var = next((v for _, v in pp_from if obj.get(v) in SITES), None)
    if not site_var:
        return None
    fact = {"site": obj[site_var], "amine": named_of.get(site_var)}
    m = re.search(r"predicate\(\w+,abstract,named\('?(\w+)'?\),(\w+)\)", drs)
    if m and obj.get(m.group(2)) == "hydrogen-atom":
        return dict(fact, pattern="P1", ox=m.group(1))
    abst = next((v for v, o in obj.items() if o == "abstraction"), None)
    ox = named_of.get(abst) if abst else None
    m = re.search(r"predicate\(\w+,be,(\w+),real\(([\d.]+)\)\)", drs)
    if m and obj.get(m.group(1)) == "branching-ratio" and var_of.get(m.group(1)) == abst:
        return dict(fact, pattern="P2", ox=ox, value=m.group(2))
    m = re.search(r"property\((\w+),(dominant|minor),pos\)", drs)
    if m and re.search(rf"predicate\(\w+,be,{abst},{m.group(1)}\)", drs):
        return dict(fact, pattern="P3", ox=ox, value=m.group(2))
    return None


def parse(sentence: str, cache: dict) -> tuple:
    """ACE sentence -> (fact or None, DRS or APE error). APE results are cached with the sentence."""
    ace_text = to_ace(sentence)
    key = "ape:" + ace_text
    if key not in cache:
        if not APE_EXE.exists():
            return None, "APE not installed and no cached DRS"
        cache[key] = ape(ace_text)
    res = cache[key]
    if "error" in res:
        return None, "not ACE: " + res["error"]
    f = drs_fact(res["drs"])
    if f and (f.get("ox") not in OXIDANTS or not f.get("amine")):
        f = None
    return f, res["drs"]


# ---------------------------------------------------------------- grounding and the checks

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").translate(str.maketrans({c: "-" for c in "‐‑‒–—−"})).replace("HO 2", "HO2"))


def grounded(fact: dict, source: str, aliases: list, title: str = "") -> list:
    """What of the fact is not written in the source sentence ([] = everything is). The amine may also be named in
    the paper's title (a sentence of a paper about MEA need not repeat "MEA")."""
    src = _norm(source)
    miss = []
    if not re.search(rf"\b{re.escape(fact['ox'])}\b", src):
        miss.append(f"oxidant {fact['ox']}")
    if not any(a.lower() in (src + " " + title).lower() for a in aliases + [fact["amine"]]):
        miss.append(f"amine {fact['amine']}")
    if fact.get("site") and not re.search(SITE_WORDS[fact["site"]], src, re.I):
        miss.append(f"site {fact['site']}")
    v = fact.get("value")
    if v and v not in ("dominant", "minor"):
        if float(v) not in {float(x) for x in re.findall(r"\d+(?:\.\d+)?", src)} and v not in src:
            miss.append(f"number {v}")
    return miss


def _load_cache() -> dict:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def _save_cache(cache: dict):
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


def rewrite(sentences: list, amine: str, cache: dict) -> dict:
    """One LLM request: sentence -> [ACE sentences]. Cached per sentence."""
    todo = [s for s in sentences if s not in cache]
    if todo:
        root = HERE.parent
        sys.path.insert(0, str(root))
        import amine_oh_graph
        amine_oh_graph._load_kg(str(root / "papers" / "Amine OH reactions" / ".paperkg" / "knowledge_base.db"))
        import extractor
        schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
            "n": {"type": "integer"}, "controlled": {"type": "array", "items": {"type": "string"}}},
            "required": ["n", "controlled"]}}}, "required": ["items"]}
        prompt = ("Restate each numbered sentence in Attempto Controlled English using ONLY these templates. Write a "
                  "controlled sentence only for a fact the sentence states itself; no such fact -> an empty list. Do not "
                  f"add numbers or sites that the sentence does not contain. The amine of interest is {amine}.\n\n"
                  f"{TEMPLATES}\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(todo)))
        text = extractor.complete([{"role": "user", "content": prompt}], "answer", schema, timeout_s=180,
                                  reasoning="low", label="cnl_check rewrite")
        for it in json.loads(text)["items"]:
            if 0 <= it["n"] < len(todo):
                cache[todo[it["n"]]] = {"controlled": it["controlled"], "model": extractor.last_model()}
        for s in todo:
            cache.setdefault(s, {"controlled": [], "model": "no answer"})
    return cache


def check_run(label: str, data: dict, aliases: list, use_llm: bool = True) -> list:
    """Per reaction: the ACE facts of its evidence and the checks."""
    sents = sorted({e["best_sentence"] for r in data["reactions"] for e in (r.get("literature") or {}).get("evidence", [])})
    if not sents:
        return []
    cache = _load_cache()
    if use_llm:
        rewrite(sents, label, cache)
    out = []
    for r in data["reactions"]:
        lit = r.get("literature") or {}
        facts, rejected = [], []
        for e in lit.get("evidence", []):
            for c in (cache.get(e["best_sentence"]) or {}).get("controlled", []):
                f, drs = parse(c, cache)
                if f is None:
                    rejected.append({"sentence": to_ace(c), "why": drs if drs.startswith(("not ACE", "APE")) else
                                     "parsed by APE, but the DRS is not one of the templates"})
                    continue
                f.update(sentence=to_ace(c), drs=drs, paper=e["paper"], page=e["page"])
                f["missing"] = grounded(f, e["best_sentence"], aliases, e["paper"])
                facts.append(f)
        own = [f for f in facts if SITES[f["site"]] == r["site"]["kind"] and not f["missing"] and f["ox"] == "OH"]
        ratio = re.match(r"\s*(\d*\.\d+)", str(lit.get("branching_ratio") or ""))
        checks = []
        if lit.get("verdict") == "keep":
            checks.append({"check": "a grounded ACE fact about this site and OH", "ok": bool(own),
                           "detail": "; ".join(f["sentence"] for f in own) or "none"})
        if ratio:
            nums = [f for f in own if f["pattern"] == "P2"]
            checks.append({"check": f"branching ratio {ratio.group(1)} stated by a grounded P2 fact",
                           "ok": any(abs(float(f["value"]) - float(ratio.group(1))) < 1e-9 for f in nums),
                           "detail": "; ".join(f["sentence"] for f in nums) or "no P2 fact"})
        vals = sorted({float(f["value"]) for f in own if f["pattern"] == "P2"})
        if len(vals) > 1:
            checks.append({"check": "the grounded facts give one branching ratio", "ok": False,
                           "detail": f"the evidence states {len(vals)} values: {', '.join(f'{v:g}' for v in vals)} "
                                     "(e.g. an older value the paper replaces)"})
        out.append({"amine": label, "site": r["site"]["kind"], "verdict": lit.get("verdict"), "facts": facts,
                    "rejected": rejected, "checks": checks})
    _save_cache(cache)
    return out


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "MEA"
    data = json.loads((HERE / "out" / f"{label}_oh_reactions.json").read_text(encoding="utf-8"))
    for r in check_run(label, data, ALIASES.get(label, [label])):
        print(f"{r['amine']} {r['site']:24} {r['verdict']}")
        for f in r["facts"]:
            print(f"   {f['pattern']} {'ok' if not f['missing'] else 'NOT grounded: ' + ', '.join(f['missing'])}: {f['sentence']}")
        for c in r["rejected"]:
            print(f"   rejected: {c['sentence']} ({c['why']})")
        for c in r["checks"]:
            print(f"   {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
