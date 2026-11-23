"""Controlled-language check of literature evidence (ACE-style, own grammar; not the Attempto APE parser).

The step "text -> logic" is where an LLM can slip. Here it is split in two:
  1. rewrite  the LLM (ANSWER_MODEL, one request for all evidence sentences of a run; cached) restates each cited
              sentence using ONLY the sentence patterns below, or nothing when the sentence does not state such a fact
  2. parse    a fixed grammar (regular expressions, below) turns each controlled sentence into a fact; a sentence that
              does not match a pattern is rejected, never guessed
Then deterministic checks:
  grounded   every name and number of the fact is written in the original sentence (the rewrite added nothing)
  agrees     a kept reaction has a fact about its own site; a stated branching ratio equals the fact's number

Patterns (amine + OH H abstraction):
  P1  <oxidant> abstracts a hydrogen atom from the <site> of <amine>.
  P2  The branching ratio of the abstraction from the <site> of <amine> by <oxidant> is <number>.
  P3  The abstraction from the <site> of <amine> by <oxidant> is dominant | minor.
  P4  The rate coefficient of <oxidant> with <amine> is <number> cm3 molecule-1 s-1.
  <site>: amino group | alpha carbon | beta carbon | hydroxyl group     <oxidant>: OH | HO2 | Cl | NO3 | O3

Usage: python examples/cnl_check.py MEA     (rewrites with the LLM on the first run, then uses the cache)
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "out" / "cnl_cache.json"
SITES = {"amino group": "N-H (amino)", "alpha carbon": "alpha C-H (next to N)",
         "beta carbon": "C-H next to OH", "hydroxyl group": "O-H (hydroxyl)"}
SITE = "|".join(SITES)
OX = r"OH|HO2|Cl|NO3|O3"
NAME = r"[A-Za-z0-9][A-Za-z0-9 ,()\-]*?"
NUM = r"\d+(?:\.\d+)?(?:e-?\d+)?"
PATTERNS = [
    ("P1", re.compile(rf"^(?P<ox>{OX}) abstracts a hydrogen atom from the (?P<site>{SITE}) of (?P<amine>{NAME})\.$")),
    ("P2", re.compile(rf"^The branching ratio of the abstraction from the (?P<site>{SITE}) of (?P<amine>{NAME}) by "
                      rf"(?P<ox>{OX}) is (?P<value>{NUM})\.$")),
    ("P3", re.compile(rf"^The abstraction from the (?P<site>{SITE}) of (?P<amine>{NAME}) by (?P<ox>{OX}) is "
                      rf"(?P<value>dominant|minor)\.$")),
    ("P4", re.compile(rf"^The rate coefficient of (?P<ox>{OX}) with (?P<amine>{NAME}) is (?P<value>{NUM}) "
                      rf"cm3 molecule-1 s-1\.$")),
]
# how a site may be written in the original sentence (for the grounding check)
SITE_WORDS = {"amino group": r"N-H|NH2|amin|N site", "alpha carbon": r"α|alpha|\ba\b|next to the amin|adjacent to the NH2|methylene",
              "beta carbon": r"β|beta|\bb\b|next to the (OH|hydroxyl)", "hydroxyl group": r"O-H|hydroxyl|OH group"}


ALIASES = {"MEA": ["MEA", "monoethanolamine", "ethanolamine", "ethanol amine", "HOCH2CH2NH2"],
           "AMP": ["AMP", "2-amino-2-methyl-1-propanol"], "PZ": ["PZ", "piperazine"]}


def parse(sentence: str):
    s = re.sub(r"\s+", " ", sentence.strip())
    for pid, rx in PATTERNS:
        m = rx.match(s)
        if m:
            return {"pattern": pid, **m.groupdict()}
    return None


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


def rewrite(sentences: list, amine: str) -> dict:
    """One LLM request: sentence -> [controlled sentences]. Cached per sentence."""
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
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
        patterns = "\n".join(f"{p}: {rx.pattern}" for p, rx in PATTERNS)
        prompt = ("Restate each numbered sentence using ONLY these sentence patterns (regular expressions; fill the "
                  "named groups with words from the sentence, the amine as written there). Write a controlled sentence "
                  "only for a fact the sentence states itself; no fact -> an empty list. Do not add numbers or sites "
                  f"that the sentence does not contain. The amine of interest is {amine}.\n\n{patterns}\n\n" +
                  "\n".join(f"{i}. {s}" for i, s in enumerate(todo)))
        text = extractor.complete([{"role": "user", "content": prompt}], "answer", schema, timeout_s=180,
                                  reasoning="low", label="cnl_check rewrite")
        for it in json.loads(text)["items"]:
            if 0 <= it["n"] < len(todo):
                cache[todo[it["n"]]] = {"controlled": it["controlled"], "model": extractor.last_model()}
        for s in todo:
            cache.setdefault(s, {"controlled": [], "model": "no answer"})
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
    return cache


def check_run(label: str, data: dict, aliases: list, use_llm: bool = True) -> list:
    """Per reaction: the controlled facts of its evidence and the checks."""
    sents = sorted({e["best_sentence"] for r in data["reactions"] for e in (r.get("literature") or {}).get("evidence", [])})
    if not sents:
        return []
    if use_llm:
        cache = rewrite(sents, label)
    else:
        cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    out = []
    for r in data["reactions"]:
        lit = r.get("literature") or {}
        facts, rejected = [], []
        for e in lit.get("evidence", []):
            for c in (cache.get(e["best_sentence"]) or {}).get("controlled", []):
                f = parse(c)
                if f is None:
                    rejected.append(c)
                    continue
                f["sentence"] = c
                f["missing"] = grounded(f, e["best_sentence"], aliases, e["paper"])
                f["paper"], f["page"] = e["paper"], e["page"]
                facts.append(f)
        own = [f for f in facts if f.get("site") and SITES[f["site"]] == r["site"]["kind"] and not f["missing"]
               and f["ox"] == "OH"]
        ratio = re.match(r"\s*(\d*\.\d+)", str(lit.get("branching_ratio") or ""))
        checks = []
        if lit.get("verdict") == "keep":
            checks.append({"check": "a grounded controlled fact about this site and OH", "ok": bool(own),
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
    return out


if __name__ == "__main__":
    label = sys.argv[1] if len(sys.argv) > 1 else "MEA"
    data = json.loads((HERE / "out" / f"{label}_oh_reactions.json").read_text(encoding="utf-8"))
    names = ALIASES.get(label, [label])
    for r in check_run(label, data, names):
        print(f"{r['amine']} {r['site']:24} {r['verdict']}")
        for f in r["facts"]:
            print(f"   {f['pattern']} {'ok' if not f['missing'] else 'NOT grounded: ' + ', '.join(f['missing'])}: {f['sentence']}")
        for c in r["rejected"]:
            print(f"   rejected by the grammar: {c}")
        for c in r["checks"]:
            print(f"   {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}")
