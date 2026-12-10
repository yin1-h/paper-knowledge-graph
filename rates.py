"""Structured rate data: every rate constant, Arrhenius parameter and energy (barrier, reaction enthalpy, bond energy)
written in the papers' text, with its temperature, pressure, species, method and the sentence it stands in.
No LLM: regular expressions over the parsed paragraphs (the "structure" table), so the same papers always give the
same records. Written to <project>/.paperkg/checks/rates.json by checks.run().

A record:
  quantity   "k" (bimolecular rate constant), "A" (Arrhenius pre-exponential factor), "arrhenius" (k = A exp(B/T)),
             "barrier", "enthalpy", "bde"
  value      as written (mantissa x 10^exponent), unc (the +- part, same unit), unit (as written)
  si         k and A in cm3 molecule-1 s-1, energies in kJ/mol (None when the number cannot be read safely)
  T, T_range, P   temperature (K), range (K), pressure, from the same sentence; else the paragraph (flag)
  species    names of the paper's materials (knowledge graph nodes, their aliases and common amines) in the sentence;
             with_oh when OH / the hydroxyl radical is named
  method     "experiment" | "theory" | "SAR" | "review" | "" and the words that decided it
  flags      what to keep in mind: order of magnitude only, approximate, upper / lower limit, cites another work,
             exponent unreadable (PDF text), implausible value, T or species taken from the paragraph ...
  paper_id, page (0-based), quote (the sentence)

groups: the k values of one species with OH near 298 K from different papers, with their spread (max / min), so
values that disagree by more than a factor of 2 stand out.
"""
import json
import re
from collections import defaultdict

import kb

NA = 6.02214076e23
KCAL = 4.184

# --- text clean-up: the PDF text layer writes the minus of "molecule-1" as U+2212, en dash, \x03, \x04 or "'"
_MINUS_CHARS = "−–‐‑‒\x03\x04"


def norm(t: str) -> str:
    t = t.replace("­", "").replace("\t", " ").replace(" ", " ").replace(" ", " ").replace(" ", " ")
    for ch in _MINUS_CHARS:
        t = t.replace(ch, "-")
    t = re.sub(r"-\s*-", "-", t)               # "-­‐" (soft hyphen + hyphen) after the replacements
    t = t.replace(" ", " ")
    return re.sub(r" {2,}", " ", t)


M = r"-"
ONE = r"(?:1|l|'|’|\")"                           # "molecule-1" read as "molecule-'" or "molecule-l" from scans
_SUP = rf"(?:\^?\s?{M}\s?{ONE})"
UNIT_BIMOL = (rf"cm\s?(?:3|\^3|³)\s?(?:/\s?)?molec(?:ule)?s?\.?\s?{_SUP}?\s?(?:/\s?)?s\s?{_SUP}?(?![a-z])"
              rf"|cm\s?(?:3|³)\s?s\s?{_SUP}\s?molec(?:ule)?s?\s?{_SUP}")
UNIT_MOLAR = rf"(?:M|L\s?mol|dm\s?(?:3|³)\s?mol)\s?{_SUP}\s?s\s?{_SUP}(?![a-z])"
UNIT_ENERGY = rf"(?:kcal|kJ)\s?(?:/\s?mol\b|mol\s?{_SUP}|mol\b)|\beV\b"
NUM = r"\d+(?:\.\d+)?"
EXP = rf"(?:\s?[x×X·]\s?10\s?(?:\^\s?)?\(?\s?(?P<e>{M}?\s?\d{{1,2}})\s?\)?|\s?[eE](?P<e2>{M}?\d{{1,2}}))"
EXP_LOST = r"\s?[x×X]\s?(?:(?:10|lo|IO|1O)\s?-?\s?['’\"]{1,3}\s?|(?=cm))"       # "x lo-''" / "1.44 x cm3"
VALUE = (rf"(?P<pre>[<>≤≥~∼≈]|about |around |approximately |ca\. )?\s?"
         rf"(?:\(\s?(?P<m1>{NUM})\s?(?:±|\+/-|\+-)\s?(?P<u1>{NUM})\s?\)|(?P<m2>{NUM})(?:\s?\(\s?±\s?(?P<u2>{NUM})\s?\)"
         rf"|\s?(?:±|\+/-)\s?(?P<u3>{NUM})(?=\s?[x×X]\s?10))?)"
         rf"(?:{EXP}|(?P<lost>{EXP_LOST}))?")
ORDER = rf"(?P<opre>[~∼≈]|about |around |of the order of |on the order of |order of )?\s?(?<![\d.])10\s?(?P<oe>{M}\s?\d{{1,2}})"

_KIND = [("error", r"deviation|error|\bMUD\b|\bMAD\b|\bMAE\b|RMSD|\bRMSE\b|uncertaint|differ"),
         ("bde", r"bond dissociation|\bBDEs?\b|bond strength|bond energ"),
         ("barrier", r"barrier|activation (?:free )?(?:energ|enthalp)|\bE\s?a\b|\bEa\b|ΔE\s?[‡#≠]|ΔG\s?[‡#≠]|ΔH\s?[‡#≠]|"
                     r"\bE\s?‡|activation parameter"),
         ("enthalpy", r"reaction enthalp|enthalp(?:y|ies) of reaction|ΔrH|ΔH\s?r|ΔH\s?\(?298|exotherm|endotherm|"
                      r"reaction energ|ΔE\s?r\b|ΔrE|ΔrG|ΔG\s?r\b")]
_EXPERIMENT = (r"relative[- ]rate|\bPLP\b|\bLIF\b|laser[- ]induced|flash photolysis|discharge[- ]flow|flow tube|"
               r"flow reactor|smog chamber|simulation chamber|chamber|resonance fluorescence|pulsed laser|"
               r"\bmeasured\b|\bmeasurements?\b|experimental(?:ly)?|absolute rate|PTR-?MS|\bFTIR\b|\bGC\b|"
               r"pulse radiolysis|shock tube|competitive kinetics|reference compound")
_THEORY = (r"calculat|comput|theoretical|\bCCSD|\bDFT\b|\bM06|B3LYP|ωB97|wB97|\bMP2\b|\bCBS|\bG[34]\b|"
           r"transition state theory|\bTST\b|\bCTST\b|\bVTST\b|RRKM|master equation|ab initio|tunnel|"
           r"\bDLPNO|\bCASPT2|\bBHandHLYP|quantum chem")
_SAR = r"structure[- ]activity|\bSARs?\b|group additiv|estimation method|Kwok|Atkinson's method"
_REVIEW = r"recommend|evaluat(?:ion|ed data)|IUPAC|\bJPL\b|NASA panel|review"
_CITES = r"\bet al\.|\[\d|\bRefs?\.?\s?\d|\([A-Z][A-Za-z\-]+(?: and [A-Z][a-z]+| et al\.?)?,? (?:19|20)\d\d[a-z]?\)|[a-z\)][.,]\d{1,3}(?:[,–-]\d{1,3})*\s"
_OH = r"(?<![A-Za-z])(?:•|·)?OH\b(?!-)|\bk\s?\(?\s?(?:•|·)?OH|\bHO(?:•|·)|hydroxyl radical|\bHO radical"
_TEMP = r"(?<![\w.])(?P<t>\d{2,4}(?:\.\d)?)\s?(?:±\s?\d+(?:\.\d)?\s?)?K\b(?!\s?-?\s?1)"
_TRANGE = r"(?<![\w.])(?P<a>\d{2,4})\s?(?:-|to|and|–)\s?(?P<b>\d{2,4})\s?K\b"
_PRESS = r"(?<![\w.])(?P<p>\d+(?:\.\d+)?)\s?(?P<pu>Torr|atm|bar|mbar|kPa|Pa)\b"

# common amines and their abbreviations / formulas (the knowledge graph's material nodes are added per project)
AMINES = {
    "methylamine": ["methylamine", "MA", "CH3NH2", "monomethylamine"],
    "dimethylamine": ["dimethylamine", "DMA", "(CH3)2NH"],
    "trimethylamine": ["trimethylamine", "TMA", "(CH3)3N"],
    "ethylamine": ["ethylamine", "EA", "C2H5NH2", "CH3CH2NH2"],
    "diethylamine": ["diethylamine", "DEA (diethylamine)", "(C2H5)2NH"],
    "triethylamine": ["triethylamine", "TEA", "(C2H5)3N"],
    "monoethanolamine": ["monoethanolamine", "ethanolamine", "2-aminoethanol", "MEA", "NH2CH2CH2OH"],
    "diethanolamine": ["diethanolamine", "DEA"],
    "N-methyldiethanolamine": ["N-methyldiethanolamine", "methyldiethanolamine", "MDEA"],
    "2-amino-2-methyl-1-propanol": ["2-amino-2-methyl-1-propanol", "2-amino-2-methylpropan-1-ol", "AMP"],
    "piperazine": ["piperazine", "PZ"],
    "ammonia": ["ammonia", "NH3"],
    "n-propylamine": ["n-propylamine", "propylamine"],
    "isopropylamine": ["isopropylamine"],
    "n-butylamine": ["n-butylamine", "butylamine"],
    "tert-butylamine": ["tert-butylamine", "t-butylamine"],
    "morpholine": ["morpholine"],
    "dimethylethanolamine": ["dimethylethanolamine", "2-(dimethylamino)ethanol", "DMEA"],
}
_GENERIC = {"amine", "amines", "alkylamines", "organic compounds", "radical", "radicals", "products", "oxygen",
            "molecular oxygen", "hydroxyl radical", "oh", "oh radical", "water", "nitrogen", "air",
            # co-reactants: the reaction partner, not the species the value is about
            "o2", "o3", "ho2", "ho2•", "ho2 radical", "no", "no2", "no3", "nox", "cl", "h2o", "ozone", "oh−"}


def _species_index():
    """name (as written) -> canonical name: KG material nodes, their aliases and AMINES."""
    names = {}
    for canon, alts in AMINES.items():
        for a in alts:
            names[a] = canon
    with kb._connect() as conn:
        for r in conn.execute("SELECT label FROM nodes WHERE type = 'material'"):
            lab = (r["label"] or "").strip()
            if lab and lab.lower() not in _GENERIC and len(lab) > 2:
                names.setdefault(lab, lab)
        try:
            for r in conn.execute("SELECT alias, canonical FROM aliases WHERE type = 'material'"):
                # short aliases ("NO") are too ambiguous; a wrong synonym would put the value on the wrong species
                if r["alias"] and len(r["alias"]) > 3 and r["alias"].lower() not in _GENERIC and \
                        (r["canonical"] or "").lower() not in _GENERIC:
                    names.setdefault(r["alias"], r["canonical"])
        except Exception:
            pass
    # case-insensitive for words, case-sensitive for abbreviations and formulas
    words = sorted((n for n in names if not re.search(r"[A-Z]{2}|\d|\(", n)), key=len, reverse=True)
    exact = sorted((n for n in names if n not in set(words)), key=len, reverse=True)
    rx_w = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, words)) + r")(?![\w-])", re.I) if words else None
    rx_e = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, exact)) + r")(?![\w-])") if exact else None
    lower = {n.lower(): c for n, c in names.items()}
    return rx_w, rx_e, names, lower


def _find_species(text, idx):
    rx_w, rx_e, names, lower = idx
    out = []
    for rx, by in ((rx_w, lower), (rx_e, names)):
        if rx:
            for m in rx.finditer(text):
                c = by.get(m.group(1).lower() if by is lower else m.group(1))
                if c and c not in out:
                    out.append(c)
    # "DEA (diethylamine)" style: drop an abbreviation's canonical when the full name is also there
    return out


def _sentences(p):
    t = p["text"]
    spans = p.get("sentences") or [[0, len(t)]]
    return [t[a:b] for a, b in spans]


def _num(m, *names):
    for n in names:
        if m.group(n):
            return float(m.group(n))
    return None


def _exponent(m):
    e = m.group("e") or m.group("e2")
    return int(e.replace(" ", "")) if e else None


def _method(text):
    hits = []
    for kind, rx in (("SAR", _SAR), ("review", _REVIEW), ("experiment", _EXPERIMENT), ("theory", _THEORY)):
        f = re.search(rx, text, re.I)
        if f:
            hits.append((kind, f.group(0)))
    return hits


def _context(rec, sent_n, para_n, idx, para_prev):
    """Temperature, pressure, species and method from the sentence, else the paragraph so far (flagged)."""
    flags = rec["flags"]
    tr = re.search(_TRANGE, sent_n)
    temps = [m for m in re.finditer(_TEMP, sent_n)]
    if tr:
        rec["T_range"] = [int(tr.group("a")), int(tr.group("b"))]
    if temps:
        pos = rec.pop("_pos", 0)
        best = min(temps, key=lambda m: abs(m.start() - pos))
        rec["T"] = float(best.group("t"))
    elif re.search(r"room temperature|ambient temperature", sent_n, re.I):
        rec["T"] = 298.0
        flags.append("T = room temperature")
    else:
        rec.pop("_pos", None)
        t2 = list(re.finditer(_TEMP, para_prev))
        if t2:
            rec["T"] = float(t2[-1].group("t"))
            flags.append("T from the paragraph")
    p = re.search(_PRESS, sent_n)
    if p:
        rec["P"] = f"{p.group('p')} {p.group('pu')}"
    sp = _find_species(sent_n, idx)
    if not sp:
        sp = _find_species(para_prev, idx)
        if sp:
            sp = sp[-2:]
            flags.append("species from the paragraph")
    rec["species"] = sp
    rec["with_oh"] = bool(re.search(_OH, sent_n)) or (bool(re.search(_OH, para_prev)) and "species from the paragraph" in flags)
    meth = _method(sent_n) or _method(para_n)
    if meth:
        rec["method"], rec["method_words"] = meth[0][0], ", ".join(w for _, w in meth)
    if re.search(_CITES, sent_n):
        flags.append("cites another work")
    rx = re.search(r"([A-Z][\w()•·,\-]{0,30})\s?\+\s?((?:•|·)?OH|HO(?:•|·)?|[A-Z][\w()•·]{0,15})\s?(?:→|->|⇒|⟶|=>)\s?([^,;.]{1,40})", sent_n)
    if rx:
        rec["reaction"] = rx.group(0).strip()


def _record(kind, m, unit, sent, page, pid, scale=1.0):
    pre = (m.group("pre") or "").strip() if "pre" in m.groupdict() else ""
    flags = []
    mant = _num(m, "m1", "m2")
    unc = _num(m, "u1", "u2", "u3")
    e = _exponent(m)
    if m.groupdict().get("lost"):
        flags.append("exponent unreadable (PDF text)")
        si = None
        value = f"{mant} × 10^?"
    else:
        f = 10.0 ** e if e is not None else 1.0
        si = mant * f * scale
        value = f"{mant} × 10^{e}" if e is not None else f"{mant}"
        if unc is not None:
            unc = unc * f * scale
    if pre in ("<", "≤"):
        flags.append("upper limit")
    elif pre in (">", "≥"):
        flags.append("lower limit")
    elif pre:
        flags.append("approximate")
    return {"quantity": kind, "value": value, "si": si, "unc": unc, "unit": unit, "T": None, "T_range": None,
            "P": None, "species": [], "with_oh": False, "method": "", "method_words": "", "flags": flags,
            "paper_id": pid, "page": page, "quote": sent.strip(), "_pos": m.start()}


def _rate_values(sent_n):
    """(match, unit text, scale to cm3 molecule-1 s-1, arrhenius exp text) for every rate value before a unit."""
    out = []
    units = [(u, 1.0) for u in re.finditer(UNIT_BIMOL, sent_n, re.I)] + \
            [(u, 1000.0 / NA) for u in re.finditer(UNIT_MOLAR, sent_n)]      # M-1 s-1: usually in solution
    units.sort(key=lambda x: x[0].start())
    last = 0
    for u, scale in units:
        seg_start = max(last, u.start() - 160)
        seg = sent_n[seg_start:u.start()]
        arr = re.search(r"exp\s?[\[(\{]\s?(?P<sign>-?)\s?\(?\s?(?P<b>\d+(?:\.\d+)?)\s?(?:±\s?(?P<bu>\d+(?:\.\d+)?))?\s?\)?\s?/\s?(?:R\s?)?T\s?[\])\}]", seg)
        vals = [v for v in re.finditer(VALUE, seg) if (v.group("m1") or v.group("m2"))
                and (v.group("e") or v.group("e2") or v.group("lost"))]
        orders = [o for o in re.finditer(ORDER, seg)
                  if not any(v.start() <= o.start() < v.end() for v in vals)]
        # keep values that are close to the unit: from the last value back over "and", ",", "to", "or", ")"
        picked = []
        for v in reversed(vals + orders):
            gap = seg[v.end():(picked[-1].start() if picked else len(seg))]
            if arr and v.end() <= arr.start():
                gap = gap.replace(arr.group(0), "")
            if len(gap.strip()) <= 12 and re.fullmatch(r"[\s,;)\]]*(?:(?:and|to|or|-|cm3)\s*)?[\s(\[]*", gap.strip() and gap or " "):
                picked.append(v)
            else:
                break
        for v in reversed(picked):
            out.append((v, sent_n[u.start():u.end()], scale, arr if arr and v.end() <= arr.start() else None,
                        seg_start))
        last = u.end()
    return out


def extract_paper(pid: str, struct: dict, idx) -> list:
    recs = []
    for p in struct.get("paragraphs", []):
        if p.get("kind") == "figure-text":
            continue                      # table cells: their columns are lost in the text layer
        page = (p.get("parts") or [{}])[0].get("page", 0)
        para_n = norm(p["text"])
        prev = ""
        for sent in _sentences(p):
            sn = norm(sent)
            if re.search(r"cm|mol|M\s?-\s?1|\beV\b", sn):
                for v, unit, scale, arr, off in _rate_values(sn):
                    is_order = "oe" in v.groupdict() and v.groupdict().get("oe")
                    if is_order:
                        e = int(v.group("oe").replace(" ", ""))
                        r = {"quantity": "k", "value": f"10^{e}", "si": 10.0 ** e * scale, "unc": None,
                             "unit": unit, "T": None, "T_range": None, "P": None, "species": [], "with_oh": False,
                             "method": "", "method_words": "", "flags": ["order of magnitude only"], "paper_id": pid,
                             "page": page, "quote": sent.strip(), "_pos": off + v.start()}
                    else:
                        r = _record("k", v, unit, sent, page, pid, scale)
                        r["_pos"] += off
                    before = sn[max(0, off + v.start() - 30):off + v.start()]
                    if arr:
                        sign = -1 if arr.group("sign") else 1
                        b = float(arr.group("b"))
                        r["quantity"] = "arrhenius"
                        r["B"] = sign * b if "R" not in arr.group(0) else None
                        r["Ea_written"] = arr.group(0)
                        if arr.group("bu"):
                            r["B_unc"] = float(arr.group("bu"))
                    elif re.search(r"\bA\s?=\s?$|\bA\s?=\s?[\(\d]|pre-?exponential|A factor", before + "=", re.I) and \
                            re.search(r"\bA\s?=|pre-?exponential|A factor|A-factor", before, re.I):
                        r["quantity"] = "A"
                    if scale != 1.0:
                        r["flags"].append("molar units (usually solution phase; converted to cm3 molecule-1 s-1)")
                    if r["si"] is not None and r["quantity"] in ("k", "A") and not 1e-22 < r["si"] < 1e-8:
                        r["flags"].append("implausible value (exponent sign lost in the PDF text?)")
                    _context(r, sn, para_n, idx, prev + " " + sn)
                    recs.append(r)
                for m in re.finditer(rf"(?P<neg>-\s?)?{VALUE}\s?(?P<u>{UNIT_ENERGY})", sn):
                    if m.group("e") or m.group("e2") or m.group("lost"):
                        continue
                    before = sn[max(0, m.start() - 90):m.start()]
                    kinds = [(k, f.end()) for k, rx in _KIND for f in re.finditer(rx, before, re.I)]
                    if not kinds:
                        continue
                    kind = max(kinds, key=lambda x: x[1])[0]          # the closest keyword decides
                    if kind == "error":
                        continue
                    # a difference ("0.5 kcal/mol lower than", "differ by", "within 1 kcal/mol") is not a value
                    if re.match(r"\s?(?:\(|,)?\s?(?:lower|higher|less|more|larger|smaller|above|below)\b", sn[m.end():m.end() + 25]) \
                            or re.search(r"(?:within|by|difference of|differences of|change of)\s*$", before):
                        continue
                    r = _record(kind, m, m.group("u"), sent, page, pid)
                    if m.group("neg") and re.search(r"\d\s*$", sn[:m.start()]):     # "7-10 kcal/mol": a range
                        r["flags"].append("upper end of a range")
                    elif m.group("neg"):
                        r["si"] = -r["si"] if r["si"] is not None else None
                        r["value"] = "-" + r["value"]
                    if r["si"] is not None and "kcal" in m.group("u"):
                        r["si"] *= KCAL
                        r["unc"] = r["unc"] * KCAL if r["unc"] is not None else None
                    elif r["si"] is not None and "eV" in m.group("u"):
                        r["si"] *= 96.485
                        r["unc"] = r["unc"] * 96.485 if r["unc"] is not None else None
                    _context(r, sn, para_n, idx, prev + " " + sn)
                    recs.append(r)
            prev += " " + sn
    return recs


def _target(species: list):
    """The species a k value is about: the one amine of the sentence, else the one species."""
    am = [s for s in species if s in AMINES or re.search(r"amine|amide|amino|piperazine|morpholine", s, re.I)]
    if len(am) == 1:
        return am[0]
    return species[0] if len(species) == 1 else None


def groups(recs: list) -> list:
    """k values of one species + OH near 298 K (290-305 K, room temperature, or no temperature written near the
    value), by paper; spread = max / min."""
    by = defaultdict(list)
    for i, r in enumerate(recs):
        t = _target(r["species"])
        if r["quantity"] != "k" or r["si"] is None or not r["with_oh"] or not t:
            continue
        if any(f.startswith(("order", "implausible", "upper", "lower", "molar")) for f in r["flags"]):
            continue
        if r["T"] is not None and not 290 <= r["T"] <= 305:
            continue
        r["target"] = t
        by[t].append(i)
    out = []
    for sp, ids in by.items():
        vals = [recs[i]["si"] for i in ids]
        papers = {recs[i]["paper_id"] for i in ids}
        out.append({"species": sp, "records": ids, "papers": len(papers), "min": min(vals), "max": max(vals),
                    "T_unknown": sum(recs[i]["T"] is None for i in ids),
                    "spread": max(vals) / min(vals) if min(vals) > 0 else None})
    out.sort(key=lambda g: (-g["papers"], g["species"]))
    return out


def run(progress=lambda t: None) -> dict:
    progress("Reading rate constants and energies from the papers' text...")
    idx = _species_index()
    recs = []
    with kb._connect() as conn:
        titles = {r["id"]: (r["title"], r["file_hash"]) for r in conn.execute("SELECT id, title, file_hash FROM papers")}
        rows = conn.execute("SELECT paper_id, json FROM structure").fetchall()
    for r in rows:
        try:
            struct = json.loads(r["json"])
        except ValueError:
            continue
        recs += extract_paper(r["paper_id"], struct, idx)
    seen = set()
    uniq = []
    for r in recs:                         # the same value in the same sentence once
        key = (r["paper_id"], r["quote"], r["quantity"], r["value"])
        if key not in seen:
            seen.add(key)
            r.pop("_pos", None)
            t = titles.get(r["paper_id"])
            r["paper"] = t[0] if t else r["paper_id"]
            r["file_hash"] = t[1] if t else None
            uniq.append(r)
    for i, r in enumerate(uniq):
        r["id"] = i
    by_q = defaultdict(int)
    for r in uniq:
        by_q[r["quantity"]] += 1
    return {"records": uniq, "groups": groups(uniq), "by_quantity": dict(by_q),
            "papers": len({r["paper_id"] for r in uniq}), "papers_read": len(rows)}
