"""Text tools for the relation rules (kg_rules.py), all local and repeatable:

  abbreviations   Schwartz & Hearst (2003): "long form (SF)" definitions in each paper's text, so "MEA" counts as a
                  name of "monoethanolamine" in that paper
  chemistry       OPSIN (name -> structure, Java; py2opsin) and RDKit: chemical names with the same InChIKey are one
                  species ("2-aminoethanol" = "monoethanolamine"); a formula ("NO", "CH3NH2") is compared by its atoms.
                  Material synonyms whose structures differ are wrong merges (K10)
  dependency      spaCy (en_core_web_sm): in the quoted sentence, the words on the dependency path between the two
                  ends of a relation must include a word that expresses the relation (K8, with the NLI score)
  nli             a natural-language-inference model (cross-encoder/nli-deberta-v3-xsmall, CPU): does the quote
                  entail "<source> <relation> <target>"? Fixed model, so the same sentence always gets the same score;
                  it is a learned model, not a rule, and only flags (K8 / K9)

Everything is optional: without Java, spaCy or the model the rule that needs it is skipped and says so.
Caches (OPSIN results, NLI scores) are kept in <project>/.paperkg/checks/.
"""
import glob
import hashlib
import json
import os
import re
from collections import defaultdict
from functools import lru_cache

import kb

NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

# ---------- Schwartz & Hearst abbreviation definitions ----------
_PAREN = re.compile(r"\(([^()]{1,12})\)")


def _best_long_form(short: str, long: str) -> str | None:
    """The Schwartz-Hearst match: walk the short form backwards, find each character in the long form; the first
    character must start a word. Returns the long form starting at that word, or None."""
    s, l = len(short) - 1, len(long) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while (l >= 0 and long[l].lower() != c) or (s == 0 and l > 0 and long[l - 1].isalnum()):
            l -= 1
        if l < 0:
            return None
        l -= 1
        s -= 1
    start = long.rfind(" ", 0, l + 1) + 1
    return long[start:].strip()


def abbreviations(text: str) -> dict:
    """{short form: long form} for "long form (SF)" in the text (Schwartz & Hearst 2003)."""
    out = {}
    for m in _PAREN.finditer(text):
        short = m.group(1).strip()
        if not (2 <= len(short) <= 10) or not re.search(r"[A-Za-z]", short) or not short[0].isalnum() \
                or len(short.split()) > 2 or not re.search(r"[A-Z]", short):
            continue
        words = text[:m.start()].split()
        n = min(len(words), len(short) + 5, 2 * len(short))
        long = " ".join(words[len(words) - n:])
        lf = _best_long_form(short, long)
        if lf and len(lf) > len(short) and short.lower() not in lf.lower().split():
            out.setdefault(short, lf.strip(" ,;:"))
    return out


def paper_abbreviations() -> dict:
    """{paper id: {short: long}} from every paper's parsed paragraphs."""
    out = {}
    with kb._connect() as conn:
        for r in conn.execute("SELECT paper_id, json FROM structure"):
            try:
                s = json.loads(r["json"])
            except ValueError:
                continue
            ab = {}
            for p in s.get("paragraphs", []):
                if p.get("kind") == "paragraph":
                    for k, v in abbreviations(p["text"].replace("\u00ad", "").replace("\t", " ")).items():
                        ab.setdefault(k, v)
            out[r["paper_id"]] = ab
    return out


# ---------- chemistry: OPSIN + RDKit ----------
def _java_on_path() -> bool:
    """Put a Java runtime on PATH for OPSIN (winget installs Microsoft OpenJDK without changing PATH)."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.exists(os.path.join(d, "java.exe")) or os.path.exists(os.path.join(d, "java")):
            return True
    found = sorted(glob.glob(r"C:\Program Files\Microsoft\jdk-*\bin\java.exe") +
                   glob.glob(r"C:\Program Files\Eclipse Adoptium\*\bin\java.exe") +
                   glob.glob(r"C:\Program Files\Java\*\bin\java.exe"))
    if found:
        os.environ["PATH"] = os.path.dirname(found[-1]) + os.pathsep + os.environ.get("PATH", "")
        return True
    return False


def chem_available() -> str:
    """'' when OPSIN and RDKit can run, else the reason."""
    has_java = _java_on_path()            # before py2opsin is imported: it looks for Java on import
    try:
        import py2opsin  # noqa: F401
        import rdkit  # noqa: F401
    except ImportError as e:
        return f"not installed: {e.name} (python -m pip install py2opsin rdkit)"
    return "" if has_java else "no Java runtime for OPSIN (winget install Microsoft.OpenJDK.21)"


_ELEMENT = r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Fe|Cu|Zn|Br|Pt|C|H|N|O|F|P|S|K|I)"
_FORMULA = re.compile(rf"^(?:\(?(?:{_ELEMENT}\d*)+\)?\d*)+$")


def formula_atoms(f: str) -> dict | None:
    """Atom counts of a written formula ("CH3NH2", "(CH3)2NH", "NO"); None when it is not a formula."""
    f = re.sub(r"[•·\s]|radicals?$", "", f.strip())
    f = re.sub(r"[+\-−]$", "", f)
    if not f or not _FORMULA.match(f) or not re.search(r"[A-Z]", f) or len(f) < 2:
        return None

    def parse(s, i=0):
        out = defaultdict(int)
        while i < len(s):
            if s[i] == "(":
                inner, i = parse(s, i + 1)
                m = re.match(r"\d+", s[i:])
                k = int(m.group(0)) if m else 1
                i += len(m.group(0)) if m else 0
                for a, n in inner.items():
                    out[a] += n * k
            elif s[i] == ")":
                return out, i + 1
            else:
                m = re.match(rf"({_ELEMENT})(\d*)", s[i:])
                if not m:
                    return None, len(s)
                out[m.group(1)] += int(m.group(2) or 1)
                i += len(m.group(0))
        return out, i
    atoms, _ = parse(f)
    return dict(atoms) if atoms else None


def _cache_path():
    from kg_rules import checks_dir
    return checks_dir() / "opsin_cache.json"


_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ω": "omega", "–": "-", "−": "-",
          "‐": "-", "’": "'", "′": "'"}


def _opsin_text(name: str):
    """The name as OPSIN gets it: py2opsin writes a temporary file in the Windows code page, so one Greek letter
    would fail the whole batch; Greek letters are spelled out, other names that cannot be written are skipped."""
    s = "".join(_GREEK.get(ch, ch) for ch in name.replace("\n", " ").replace("\r", " ")).strip()
    try:
        s.encode("cp1252" if os.name == "nt" else "utf-8")
    except UnicodeEncodeError:
        return None
    return s


def resolve(names: list) -> dict:
    """name -> {"key": InChIKey or "", "atoms": {element: n} or None} via OPSIN (names) or the formula itself."""
    out, todo = {}, []
    path = _cache_path()
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    for n in dict.fromkeys(names):
        fa = formula_atoms(n)
        if fa:
            out[n] = {"key": "", "atoms": fa}
        elif n in cache:
            out[n] = cache[n]
        elif re.search(r"[a-z]{3}", n) and _opsin_text(n):   # only real words go to OPSIN, not "MEA" or "TS1"
            todo.append(n)
    if todo and not chem_available():
        import warnings
        from py2opsin import py2opsin
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
        RDLogger.DisableLog("rdApp.*")
        smiles, failed = [], set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(0, len(todo), 500):
                part = todo[i:i + 500]
                try:
                    r = py2opsin([_opsin_text(n) for n in part], output_format="SMILES")
                except Exception:
                    r = None
                r = r if isinstance(r, list) else [r] if isinstance(r, str) else None
                if r is None or len(r) != len(part):     # OPSIN did not run: nothing is cached
                    failed |= set(part)
                    r = [""] * len(part)
                smiles += r
        if smiles and not any(smiles) and len(smiles) > 20:
            failed |= set(todo)                           # every name unreadable: Java probably did not start
        for n, smi in zip(todo, smiles):
            if n in failed:
                out[n] = {"key": "", "atoms": None}
                continue
            rec = {"key": "", "atoms": None}
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                rec["key"] = Chem.MolToInchiKey(mol)
                rec["atoms"] = formula_atoms(re.sub(r"[+\-]\d*$", "", CalcMolFormula(mol)))
            cache[n] = out[n] = rec
        path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return out


def same_species(a: dict, b: dict) -> bool | None:
    """True / False when both are known structures or formulas; None when one is unknown."""
    if a.get("key") and b.get("key"):
        if a["key"] == b["key"]:
            return True
        # an element name for its usual molecule: "oxygen" (OPSIN: O atom) = O2, "nitrogen" = N2
        ea, eb = set((a.get("atoms") or {})), set((b.get("atoms") or {}))
        if (len(ea) == 1 and ea == eb) or (not a.get("atoms") and len(eb) == 1) or (not b.get("atoms") and len(ea) == 1):
            return None
        return False
    if a.get("atoms") and b.get("atoms"):
        return a["atoms"] == b["atoms"]
    return None


def chemical_classes(names: list) -> dict:
    """lower-case name -> other names that are the same molecule (same InChIKey)."""
    res = resolve(list({n.lower(): n for n in names}.values()))
    by = defaultdict(set)
    for n, r in res.items():
        if r.get("key"):
            by[r["key"]].add(n.lower())
    return {n: sorted(ns - {n}) for ns in by.values() if len(ns) > 1 for n in ns}


def synonym_conflicts() -> list:
    """K10: material aliases whose two names are different molecules (e.g. "NO" merged into "n-Octane")."""
    with kb._connect() as conn:
        try:
            rows = conn.execute("SELECT alias, canonical, model FROM aliases WHERE type = 'material'").fetchall()
        except Exception:
            return []
        ids = {r["label"]: r["id"] for r in conn.execute("SELECT id, label FROM nodes WHERE type = 'material'")}
    res = resolve([r["alias"] for r in rows] + [r["canonical"] for r in rows])
    out = []
    for r in rows:
        a, c = res.get(r["alias"], {}), res.get(r["canonical"], {})
        if same_species(a, c) is False:
            fa = "".join(f"{k}{v if v > 1 else ''}" for k, v in sorted((a.get("atoms") or {}).items()))
            fc = "".join(f"{k}{v if v > 1 else ''}" for k, v in sorted((c.get("atoms") or {}).items()))
            out.append({"alias": r["alias"], "canonical": r["canonical"], "node": ids.get(r["canonical"]),
                        "model": r["model"], "why": f"{r['alias']} is {fa or '?'}, {r['canonical']} is {fc or '?'}"})
    return out


# ---------- spaCy dependency path ----------
TRIGGERS = {
    "uses": "use employ apply adopt utilize using via with by base rely perform compute calculate combine run",
    "based_on": "base build derive extend follow adapt rely inspire modify on upon from",
    "improves_on": "improve outperform better enhance extend reduce lower faster accurate surpass over than",
    "outperforms": "outperform underperform better worse superior inferior surpass beat exceed lower higher improve "
                   "than best top lead",
    "compared_with": "compare comparison versus vs against than agree agreement consistent deviate differ "
                     "benchmark contrast relative match reproduce",
    "applied_to": "apply use study investigate model simulate calculate examine compute predict to for on",
    "evaluated_on": "evaluate test validate benchmark assess measure on using train",
    "measured_by": "measure determine quantify assess evaluate monitor detect by using with via obtain",
    "addresses_problem": "address solve tackle overcome predict estimate handle for study investigate",
    "grounded_in": "base ground derive rely follow accord assume within use from on",
    "explains": "explain account attribute cause due because rationalize describe interpret lead result predict "
                "responsible arise originate",
    "part_of": "part include contain consist comprise component of in within step stage involve",
    "achieves": "achieve reach obtain yield give attain show result reduce lower with accuracy error of",
    "under_condition": "at under in condition between temperature pressure range during from over",
}


@lru_cache(maxsize=1)
def _nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm", disable=["ner"])
    except Exception:
        return None


def dep_available() -> str:
    return "" if _nlp() is not None else "spaCy or en_core_web_sm not installed (python -m pip install spacy; " \
                                         "python -m spacy download en_core_web_sm)"


def _find(doc, cands):
    low = doc.text.lower()
    for c in sorted({c for c in cands if c and len(c) > 1}, key=len, reverse=True):
        for m in re.finditer(r"(?<![\w])" + re.escape(c.lower()) + r"(?![\w])", low):
            span = doc.char_span(m.start(), m.end(), alignment_mode="expand")
            if span is not None:
                return span
    return None


def relation_words(quote: str, src: list, tgt: list, relation: str):
    """True: a word on the dependency path between the two ends expresses the relation; False: both ends are in
    one sentence and none does; None: not decidable (an end not written, different sentences, no spaCy)."""
    nlp = _nlp()
    if nlp is None or relation not in TRIGGERS:
        return None
    doc = nlp(quote[:1500])
    a, b = _find(doc, src), _find(doc, tgt)
    if a is None or b is None or a.sent.start != b.sent.start:
        return None
    if a.start < b.end and b.start < a.end:          # overlapping ends
        return None
    # one name inside the other ("reaction-path VTST" / "VTST"): the relation is in the name, not in the sentence
    ta, tb = set(a.text.lower().replace("-", " ").split()), set(b.text.lower().replace("-", " ").split())
    if ta <= tb or tb <= ta or any(x in y for x in (a.text.lower(),) for y in (b.text.lower(),)) or \
            b.text.lower() in a.text.lower():
        return None
    trig = set(TRIGGERS[relation].split())
    # path: from each end's root up to the lowest common ancestor
    up_a = [a.root] + list(a.root.ancestors)
    up_b = [b.root] + list(b.root.ancestors)
    ids_b = {t.i for t in up_b}
    lca = next((t for t in up_a if t.i in ids_b), None)
    if lca is None:
        return False
    path = up_a[:[t.i for t in up_a].index(lca.i) + 1] + up_b[:[t.i for t in up_b].index(lca.i)]
    # coordinated ends ("the PEM and CCUS methods are consistent"): the clause's verb and its complement say it
    verb = next((t for t in [lca] + list(lca.ancestors) if t.pos_ in ("VERB", "AUX")), None)
    if verb is not None:
        path += [verb] + [c for c in verb.children if c.dep_ in ("acomp", "attr", "xcomp", "dobj", "advcl", "prep")]
    words = set()
    for t in path:
        words |= {t.lemma_.lower(), t.text.lower()}
        words |= {c.text.lower() for c in t.children if c.dep_ in ("prep", "agent", "advmod", "case", "mark")}
    # words between the two ends in the sentence count as well ("A, compared with B")
    lo, hi = sorted((a.end, b.start)) if a.end <= b.start else sorted((b.end, a.start))
    words |= {t.lemma_.lower() for t in doc[lo:hi]} | {t.text.lower() for t in doc[lo:hi]}
    return bool(words & trig)


# ---------- NLI ----------
VERB = {"uses": "uses", "based_on": "is based on", "improves_on": "improves on", "outperforms": "outperforms",
        "compared_with": "is compared with", "applied_to": "is applied to", "evaluated_on": "is evaluated on",
        "measured_by": "is measured by", "addresses_problem": "addresses", "grounded_in": "is grounded in",
        "explains": "explains", "part_of": "is part of", "achieves": "achieves", "under_condition": "holds under"}


@lru_cache(maxsize=1)
def _nli():
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(NLI_MODEL, device="cpu")
    except Exception:
        return None


def nli_available() -> str:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return "sentence-transformers not installed"
    return ""


def nli_scores(pairs: list, progress=lambda t: None) -> list:
    """[(premise, hypothesis)] -> [{"entail", "contra"}] (cached by text)."""
    from kg_rules import checks_dir
    path = checks_dir() / "nli_cache.json"
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    keys = [hashlib.sha1(f"{NLI_MODEL}\n{p}\n{h}".encode()).hexdigest() for p, h in pairs]
    todo = [(k, p) for k, p in zip(keys, pairs) if k not in cache]
    if todo:
        model = _nli()
        if model is None:
            return [None] * len(pairs)
        labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
        for i in range(0, len(todo), 64):
            progress(f"NLI: {i} / {len(todo)} relations...")
            part = todo[i:i + 64]
            probs = model.predict([p for _, p in part], apply_softmax=True, batch_size=32)
            for (k, _), pr in zip(part, probs):
                cache[k] = {"entail": round(float(pr[labels["entailment"]]), 3),
                            "contra": round(float(pr[labels["contradiction"]]), 3)}
        path.write_text(json.dumps(cache), encoding="utf-8")
    return [cache.get(k) for k in keys]


def hypothesis(c: dict) -> str:
    return f"{c['source_label']} {VERB.get(c['relation'], c['relation'].replace('_', ' '))} {c['target_label']}."
