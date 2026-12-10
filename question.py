"""Research questions as a structured template that works for any field of science, and the small knowledge graph
built from it.

Template (slots)
  question type   effect, mechanism, comparison, method, prediction, dataset, overview, other
  domain          chooses where concepts are looked up (see ROUTES)
  dependent variable    (I-ADOPT iop:Variable)  property + object of interest + matrix + constraints
  independent variable  (I-ADOPT iop:Variable)  the factor / intervention
  relation        independent -> dependent, a Relation Ontology (RO) relation with its polarity: positive, negative,
                  non-linear, no effect or unknown (unknown when the question asks for it)
  method          a method or tool the question is about
  conditions      quantity, comparator, value(s), unit; normalised to SI (QUDT unit IRIs), e.g. 800 °C -> 1073.15 K

Flow
  1. fill():     one LLM request fills the slots from the question (JSON Schema, so the output is always valid JSON;
                 the LLM never writes RDF). The user can correct every slot in the UI.
  2. ground():   every concept is linked to a term of an existing ontology by asking online lookup services, never
                 by downloading an ontology: the TIB Terminology Service (OLS API; about 200 ontologies incl. ChEBI,
                 GO, ENVO, PhySH, the Computer Science Ontology CSO, EMMO, OEO) and Wikidata, in the order the domain
                 suggests. Only exact matches of the name or a synonym count. Kept per concept (lexical grounding):
                 IRI, label, synonyms (abbreviations, formulae, spellings) and the broader terms. A concept no
                 ontology has yet (e.g. a new method) stays a text-only concept with the LLM's synonyms.
  3. to_jsonld() / validate(): the filled template as JSON-LD (I-ADOPT, RO, SKOS, QUDT) and its check against
                 SHAPES (SHACL, pySHACL): required slots, a concept without an ontology term is only an info, a
                 condition without a QUDT unit a warning.
  4. compile_queries(): queries for the paper sources: boolean queries for OpenAlex ((synonyms of A) AND (synonyms of B)),
                 short queries for the sources without boolean search, and a sentence for search by meaning.
  5. library():  the concepts of the project's own knowledge graph that match a slot (by name or synonym).
"""
import json
import re
import threading
import time
import urllib.parse
from pathlib import Path

import requests

import kb

TIB = "https://api.terminology.tib.eu/api"
WIKIDATA = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "PaperKG/1.0 (https://github.com/yin1-h/paper-knowledge-graph; literature tool, ontology lookup)",
           "Accept-Encoding": "gzip, deflate"}
CACHE = Path("grounding_cache.json")  # program folder: the same concept is looked up once for all projects

QUESTION_TYPES = {
    "effect": "how one thing affects another",
    "mechanism": "why / through which steps something happens",
    "comparison": "which of several options is better",
    "method": "which methods or tools exist for a task",
    "prediction": "how to predict or estimate a property",
    "dataset": "which data, benchmarks or measurements exist",
    "overview": "the state of a field",
    "other": "anything else",
}
DOMAINS = ["chemistry", "materials", "physics", "engineering", "energy", "life sciences", "medicine",
           "earth and environment", "computer science and AI", "mathematics and statistics", "social sciences",
           "other"]
# Ontologies of the TIB Terminology Service preferred per domain (exact matches in others are still used)
ROUTES = {
    "chemistry": ["chebi", "rxno", "mop", "chmo", "voc4cat", "physh"],
    "materials": ["chebi", "emmo", "battinfo", "physh", "voc4cat", "chmo"],
    "physics": ["physh", "emmo"],
    "engineering": ["oeo", "emmo", "physh"],
    "energy": ["oeo", "battinfo", "emmo", "physh", "chebi"],
    "life sciences": ["go", "chebi", "uberon", "envo", "ncbitaxon"],
    "medicine": ["doid", "ncit", "hp", "go", "chebi"],
    "earth and environment": ["envo", "chebi", "physh"],
    "computer science and AI": ["cso"],
    "mathematics and statistics": ["cso", "stato"],
}
WIKIDATA_FIRST = {"computer science and AI", "mathematics and statistics", "social sciences", "other"}
NOISY = {"ncit"}  # NCI Thesaurus has a term for almost everything (drugs, trials): only for medicine

RO = "http://purl.obolibrary.org/obo/"
# relation predicate (+ polarity) -> RO relation
RELATIONS = {
    ("affects", "positive"): ("RO_0002304", "causally upstream of, positive effect"),
    ("affects", "negative"): ("RO_0002305", "causally upstream of, negative effect"),
    ("affects", None): ("RO_0002411", "causally upstream of"),
    ("correlates", None): ("RO_0002610", "correlated with"),
}
PREDICATES = ["affects", "correlates", "improves", "predicts", "compares", "none"]
POLARITIES = ["positive", "negative", "non-linear", "no effect", "unknown"]

# Units: text -> (QUDT unit, SI unit, factor, offset); value_SI = value * factor + offset
QUDT = "http://qudt.org/vocab/unit/"
UNITS = {
    "°c": ("DEG_C", "K", 1, 273.15), "degc": ("DEG_C", "K", 1, 273.15), "c": ("DEG_C", "K", 1, 273.15),
    "k": ("K", "K", 1, 0), "°f": ("DEG_F", "K", 5 / 9, 255.372),
    "pa": ("PA", "Pa", 1, 0), "kpa": ("KiloPA", "Pa", 1e3, 0), "mpa": ("MegaPA", "Pa", 1e6, 0),
    "gpa": ("GigaPA", "Pa", 1e9, 0), "bar": ("BAR", "Pa", 1e5, 0), "mbar": ("MilliBAR", "Pa", 100, 0),
    "atm": ("ATM", "Pa", 101325, 0), "torr": ("TORR", "Pa", 133.322, 0),
    "s": ("SEC", "s", 1, 0), "min": ("MIN", "s", 60, 0), "h": ("HR", "s", 3600, 0), "d": ("DAY", "s", 86400, 0),
    "day": ("DAY", "s", 86400, 0), "days": ("DAY", "s", 86400, 0),
    "nm": ("NanoM", "m", 1e-9, 0), "µm": ("MicroM", "m", 1e-6, 0), "um": ("MicroM", "m", 1e-6, 0),
    "mm": ("MilliM", "m", 1e-3, 0), "cm": ("CentiM", "m", 1e-2, 0), "m": ("M", "m", 1, 0),
    "ev": ("EV", "J", 1.602176634e-19, 0), "kj/mol": ("KiloJ-PER-MOL", "J/mol", 1e3, 0),
    "kcal/mol": ("KiloCAL-PER-MOL", "J/mol", 4184, 0), "v": ("V", "V", 1, 0), "mv": ("MilliV", "V", 1e-3, 0),
    "%": ("PERCENT", "1", 0.01, 0), "ppm": ("PPM", "1", 1e-6, 0),
    "mmol/g": ("MilliMOL-PER-GM", "mol/kg", 1, 0), "mol/kg": ("MOL-PER-KiloGM", "mol/kg", 1, 0),
    "mah/g": ("MilliA-HR-PER-GM", "C/kg", 3600, 0), "hz": ("HZ", "Hz", 1, 0), "ghz": ("GigaHZ", "Hz", 1e9, 0),
}


# ---------- 1. Filling the template (1 LLM request) ----------

def _concept_schema(what):
    return {"type": "object", "additionalProperties": False, "required": ["term", "synonyms"], "properties": {
        "term": {"type": "string", "description": what + "; empty string if the question has none"},
        "synonyms": {"type": "array", "items": {"type": "string"},
                     "description": "Other names researchers use for it: abbreviations, formulae, spelling variants, "
                                    "closely equivalent terms (at most 5; empty if the term is empty)"}}}


FILL_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {
    "question_type": {"type": "string", "enum": list(QUESTION_TYPES)},
    "domain": {"type": "string", "enum": DOMAINS},
    "object_of_interest": _concept_schema("The entity or system studied (material, organism, model, device, ...)"),
    "property": _concept_schema("The property or outcome of interest, the dependent variable (e.g. stability, "
                                "accuracy, yield)"),
    "matrix": _concept_schema("The medium or setting the object is in, if stated (e.g. aqueous solution, silica "
                              "support, a dataset)"),
    "factor": _concept_schema("The factor, intervention or independent variable whose influence is asked about"),
    "relation": {"type": "object", "additionalProperties": False, "required": ["predicate", "polarity"],
                 "properties": {
                     "predicate": {"type": "string", "enum": PREDICATES,
                                   "description": "How the factor relates to the property; none if there is no "
                                                  "factor"},
                     "polarity": {"type": "string", "enum": POLARITIES,
                                  "description": "Only if the question states the direction; unknown when the "
                                                 "question asks for it"}}},
    "method": _concept_schema("A method, model or tool the question is about"),
    "conditions": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["quantity", "comparator", "value", "value_max", "unit"],
        "properties": {"quantity": {"type": "string"},
                       "comparator": {"type": "string", "enum": ["=", "<", ">", "<=", ">=", "between", "about"]},
                       "value": {"type": "number"}, "value_max": {"type": "number",
                                                                  "description": "upper bound for between, else 0"},
                       "unit": {"type": "string"}}}, "description": "Numeric conditions stated in the question"},
    "keywords": {"type": "array", "items": {"type": "string"},
                 "description": "Other important terms of the question not covered by a slot (at most 4)"},
}}
FILL_SCHEMA["required"] = list(FILL_SCHEMA["properties"])
SLOTS = ["object_of_interest", "property", "matrix", "factor", "method"]


def fill(text: str) -> dict:
    """The template filled from a free-text question (1 LLM request)."""
    from extractor import generate_text
    prompt = ("Fill the template of a research question from any field of science. Use the question's own concepts, "
              "in English, as short canonical names (e.g. 'polyethylenimine', not 'the PEI sorbent we use'). Each "
              "term is the basic concept itself, without words like exposure, effect, level, use or based "
              "(factor 'oxygen', not 'O2 exposure'; matrix 'silica', not 'silica sorbents'); a property may keep "
              "what it is of (e.g. 'CO2 adsorption capacity'). Leave a slot empty when the question does not mention it; never invent a factor or a polarity. For the "
              "relation, give the polarity only if the question states a direction (e.g. 'why does X lower Y' -> "
              "negative); 'how does X affect Y' -> unknown.\n\nQuestion: " + text.strip())
    from extractor import last_model
    out = json.loads(generate_text(prompt, json_schema=FILL_SCHEMA, timeout_ms=60_000, task="answer"))
    out["text"] = text.strip()
    out["model"] = last_model()   # provenance of the filled template
    for slot in SLOTS:
        out[slot]["term"] = out[slot]["term"].strip()
        out[slot]["synonyms"] = [s.strip() for s in out[slot]["synonyms"] if s.strip()][:5]
    out["conditions"] = [normalise(c) for c in out["conditions"]]
    return out


def normalise(c: dict) -> dict:
    """A condition with its QUDT unit and its value in the SI unit, plus the ways papers write it."""
    c = dict(c)
    unit = UNITS.get(c["unit"].strip().lower().replace(" ", "").replace("deg", "°") if c["unit"] else "")
    unit = unit or UNITS.get((c["unit"] or "").strip().lower())
    if unit:
        name, si, factor, offset = unit
        conv = lambda v: round(v * factor + offset, 6)
        c.update(unit_iri=QUDT + name, si_unit=si, si_value=conv(c["value"]),
                 si_value_max=conv(c["value_max"]) if c["comparator"] == "between" else None)
        c["forms"] = [f"{c['value']:g} {c['unit']}"] + ([f"{c['si_value']:g} {si}"] if si != c["unit"] else [])
    else:
        c.update(unit_iri=None, si_unit=None, si_value=None, si_value_max=None,
                 forms=[f"{c['value']:g} {c['unit']}".strip()])
    return c


# ---------- 2. Linking concepts to ontologies (online lookup, cached) ----------

_cache_lock = threading.Lock()
_cache = None


def _cached(key, compute):
    """compute() returns (value, complete); only complete answers are kept (a source that failed is asked again)."""
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        if key in _cache:
            return _cache[key]
    value, complete = compute()
    if complete:
        with _cache_lock:
            _cache[key] = value
            CACHE.write_text(json.dumps(_cache, ensure_ascii=False, indent=0), encoding="utf-8")
    return value


def _compact(text) -> str:
    """'Poly(ethylenimine)' == 'polyethylenimine' == 'poly-ethylenimine'."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _tib(term, domain, strict=False):
    """Exact matches (name or synonym) in the TIB Terminology Service: first in the domain's ontologies (so "CO2" in
    chemistry is ChEBI's carbon dioxide, not a building-automation term), then in all of them."""
    prefer = ROUTES.get(domain, [])
    # Sciences: then all ontologies; CS, maths, ...: only their own (a physics "momentum" is not the optimizer's)
    for ontologies in ([prefer] if domain in WIKIDATA_FIRST or strict else [prefer, []]) if prefer else [[]]:
        params = {"q": term, "rows": 40, "queryFields": "label,synonym",
                  "fieldList": "iri,label,synonym,ontology_name,obo_id,short_form,description,type"}
        if ontologies:
            params["ontology"] = ",".join(ontologies)
        r = _get(f"{TIB}/search", params)
        r.raise_for_status()
        found = _exact(r.json()["response"]["docs"], term, domain, prefer)
        if found:
            return found
    return None


CHARGED = re.compile(r"\(\.?[+\-−\d]*\)|\[|\.\-|\.\+|\.1[+\-]")  # CO2(.-), [O2](.+), Fe(2+): ions, radicals


def _same(name, term) -> int:
    """2 = written the same (case aside), 1 = the same apart from spaces and punctuation ('poly(ethylenimine)'),
    0 = different. Ion and radical spellings (CO2(.-)) only match when the user wrote them so."""
    if (name or "").strip().lower() == term.strip().lower():
        return 2
    if CHARGED.search(name or "") and not CHARGED.search(term):
        return 0
    return 1 if _compact(name) == _compact(term) else 0


def _exact(docs, term, domain, prefer):
    hits = []
    for d in docs:
        if d.get("type") not in ("class", "individual") or d["ontology_name"] in NOISY and domain != "medicine":
            continue
        if CHARGED.search(d.get("label") or "") and not CHARGED.search(term):
            continue  # an ion or radical (CO2(.-)), although one of its synonyms is written like the neutral term
        by_label = _same(d.get("label"), term)
        by_synonym = max([_same(x, term) for x in d.get("synonym") or []] + [0])
        if by_label or by_synonym:
            rank = prefer.index(d["ontology_name"]) if d["ontology_name"] in prefer else len(prefer)
            hits.append((rank, -by_label, -by_synonym, d))
    if not hits:
        return None
    _, minus_label, _, d = sorted(hits, key=lambda h: h[:3])[0]
    by_synonym = minus_label == 0
    return {"iri": d["iri"], "id": d.get("obo_id") or d.get("short_form") or d["iri"], "label": d["label"],
            "source": d["ontology_name"].upper(), "synonyms": sorted(set(d.get("synonym") or []))[:12],
            "description": ((d.get("description") or [""])[0] if isinstance(d.get("description"), list)
                            else str(d.get("description") or ""))[:200],
            "parents": _tib_parents(d), "how": "synonym" if by_synonym else "name",
            "url": f"https://terminology.tib.eu/ts/ontologies/{d['ontology_name']}/terms?iri="
                   + urllib.parse.quote(d["iri"], safe="")}


def _tib_parents(d):
    iri = urllib.parse.quote(urllib.parse.quote(d["iri"], safe=""), safe="")
    try:
        r = requests.get(f"{TIB}/ontologies/{d['ontology_name']}/terms/{iri}/parents", headers=HEADERS, timeout=20)
        terms = r.json().get("_embedded", {}).get("terms", []) if r.ok else []
    except (requests.RequestException, ValueError):
        return []
    return [t["label"] for t in terms if t.get("label")][:3]


NOT_CONCEPTS = re.compile(r"scientific article|thesis|journal|conference|software release|wikimedia|family name|"
                          r"given name|album|film|song|book|painting|company|human settlement", re.I)


# A Wikidata item must also fit the domain (its description), so "transformer" in AI is not the electrical device
DOMAIN_HINTS = {
    "computer science and AI": r"learning|neural|model|algorithm|comput|software|language|programming|data|"
                               r"artificial intelligence|network|optimi|llm|fine-tun|techni|method|transformer|"
                               r"deep|machine|retriev|benchmark|token|embedding",
    "mathematics and statistics": r"math|statist|algebra|function|theorem|probab|equation|number|geometr|optimi",
    "chemistry": r"chem|compound|molecule|reaction|polymer|element|acid|ion|gas|substance|material|bond",
    "materials": r"material|compound|polymer|crystal|alloy|chem|ceramic|metal|substance|oxide",
    "life sciences": r"biolog|cell|protein|gene|organism|species|enzyme|process|tissue",
    "medicine": r"disease|medic|clinical|drug|syndrome|disorder|therap|symptom|health",
    "energy": r"energy|batter|electr|power|fuel|solar|charg|thermal|chem|material|grid|storage|cell|physic|"
              r"quantity|process|technolog|engineer|measure",
    "physics": r"physic|quantum|particle|field|force|energy|wave|quantity|matter|optic|mechanic|thermo|measure",
    "engineering": r"engineer|technolog|device|machine|material|mechanic|electr|process|system|structur|control",
    "earth and environment": r"earth|environment|climate|atmospher|ocean|soil|geolog|ecolog|water|pollut|weather",
}


_wd_lock = threading.Lock()
_wd_last = {}


def _wd_get(params):
    return _get(WIKIDATA, params)


PACE = {WIKIDATA: 1.0}  # seconds between requests (Wikimedia rate limits); TIB: 0.3


def _get(url, params):
    """Requests one at a time per service with a pause between them, and one retry after a refusal (waiting as
    long as the service's Retry-After says, at most 20 s) or a time-out."""
    for attempt in range(2):
        with _wd_lock:
            wait = _wd_last.get(url, 0) + PACE.get(url, 0.3) - time.time()
            if wait > 0:
                time.sleep(wait)
            _wd_last[url] = time.time()
        try:
            r = requests.get(url, headers=HEADERS, timeout=20, params=params)
            if r.status_code not in (429, 500, 502, 503, 504) or attempt:
                return r
            pause = float(r.headers.get("retry-after") or 1.5)
        except requests.RequestException:
            if attempt:
                raise
            pause = 1.5
        time.sleep(min(20.0, pause))
    return r


def _wikidata(term, domain=""):
    """An exact match (label or alias) in Wikidata that fits the domain, with its aliases and broader classes."""
    r = _wd_get(params={
        "action": "wbsearchentities", "search": term, "language": "en", "format": "json", "limit": 10})
    r.raise_for_status()
    want = _compact(term)
    cands = [c for c in r.json().get("search", []) if not NOT_CONCEPTS.search(c.get("description") or "")]
    exact = [c for c in cands if _compact(c.get("label")) == want or
             any(_compact(a) == want for a in c.get("aliases") or [])]
    hint = DOMAIN_HINTS.get(domain)
    if hint:  # a name with several meanings: take the one whose description fits the domain
        exact = [c for c in exact if re.search(hint, c.get("description") or "", re.I)]
    if not exact:
        return None
    hit = exact[0]
    r = _wd_get(params={
        "action": "wbgetentities", "ids": hit["id"], "props": "labels|aliases|claims", "languages": "en",
        "format": "json"})
    e = r.json()["entities"][hit["id"]]
    aliases = [a["value"] for a in (e.get("aliases") or {}).get("en", [])]
    parent_ids = [c["mainsnak"]["datavalue"]["value"]["id"] for p in ("P279", "P31")
                  for c in (e.get("claims") or {}).get(p, [])[:3] if c["mainsnak"].get("datavalue")]
    parents = []
    if parent_ids:
        r = _wd_get(params={
            "action": "wbgetentities", "ids": "|".join(parent_ids[:5]), "props": "labels", "languages": "en",
            "format": "json"})
        parents = [v["labels"]["en"]["value"] for v in r.json()["entities"].values() if "en" in v.get("labels", {})]
    label = e.get("labels", {}).get("en", {}).get("value") or hit.get("label")
    return {"iri": f"http://www.wikidata.org/entity/{hit['id']}", "id": hit["id"], "label": label,
            "description": (hit.get("description") or "")[:200],
            "source": "Wikidata", "synonyms": aliases[:12], "parents": parents[:3],
            "how": "name" if _compact(label) == want else "synonym",
            "url": f"https://www.wikidata.org/wiki/{hit['id']}"}


def ground_term(term: str, domain: str, strict=False):
    """The ontology term for a concept, or None if no ontology has it. Domain decides the order of TIB / Wikidata."""
    if not term.strip():
        return None

    def lookup():
        order = [lambda t: _wikidata(t, domain), lambda t: _tib(t, domain, strict)] if domain in WIKIDATA_FIRST \
            else [lambda t: _tib(t, domain, strict), lambda t: _wikidata(t, domain)]
        found, failed = [], False
        for find in order:
            try:
                hit = find(term)
            except (requests.RequestException, ValueError, KeyError):
                failed, hit = True, None
            if hit:
                found.append(hit)
                if len(hit["synonyms"]) >= 2:
                    break  # enough names; otherwise the other source may add some (CSO "low-rank adaptation" + LoRA)
        if not found:
            return {"iri": None}, not failed  # "not found" is kept, a network failure is asked again
        best = found[0]
        for other in found[1:]:
            best["synonyms"] = list(dict.fromkeys(best["synonyms"] + [other["label"]] + other["synonyms"]))[:12]
            best["parents"] = best["parents"] or other["parents"]
            best["same_as"] = other["iri"]
        return best, not failed
    hit = _cached(f"{domain}|{'strict|' if strict else ''}{_compact(term)}", lookup)
    return hit if hit and hit.get("iri") else None


def good_name(name: str, term: str, label: str = "") -> bool:
    """Whether an ontology synonym is a name researchers write in English papers: an abbreviation or formula (PEI,
    SiO2, LoRA), a name that looks like the term or label, or an English phrase. Not: names in other languages
    (Disauerstoff), E-numbers, ion / radical spellings, CamelCase class names (ChargeCycle), all-caps phrases, or a
    narrower term that contains the term plus more words (Quantum machine learning)."""
    from difflib import SequenceMatcher
    n = name.strip()
    if not (2 <= len(n) <= 60) or CHARGED.search(n) or re.search(r"[\[\]{}<>]|\bobsolete\b|^E[ -]?\d{3}", n, re.I):
        return False
    if re.search(r"[a-z][A-Z]", n) and not re.fullmatch(r"[A-Za-z]{1,6}\d*", n):  # CamelCase, but LoRA, SoH pass
        return False
    if not all(ord(c) < 128 or c in "αβγδεκλμπστφωΔ°µ−₂₃" for c in n):
        return False
    words = n.split()
    if len(words) > 1 and n.isupper():
        return False
    ref = [r for r in (_compact(term), _compact(label)) if r]
    if len(words) > len(term.split()) and all(r in _compact(n) and r != _compact(n) for r in ref):
        return False  # narrower: contains the term and the label plus more words ("molecular oxygen" for dioxygen passes)
    if len(n) <= 8 and re.fullmatch(r"[A-Za-z0-9()\-+]+", n) and any(c.isupper() or c.isdigit() for c in n):
        return True  # abbreviation / formula
    if max(SequenceMatcher(None, _compact(n), r).ratio() for r in ref) >= 0.6:
        return True
    return len(words) > 1  # an English phrase (single foreign-looking words are left out)


def cluster(slot: dict) -> list:
    """All names of a concept for searching: the term, the ontology label and synonyms, the LLM's synonyms."""
    names = [slot.get("term", "")]
    g = slot.get("ground") or {}
    names += [g.get("label", "")] + [s for s in g.get("synonyms", []) if good_name(s, slot["term"], g.get("label", ""))]
    names += slot.get("synonyms", [])
    out, seen = [], set()
    for n in names:
        n = re.sub(r"\s+", " ", n or "").strip()
        if n and _compact(n) not in seen and not re.search(r"[\[\]{}<>]|\bobsolete\b", n, re.I):
            seen.add(_compact(n))
            out.append(n)
    return out[:8]


GENERIC = {"the", "of", "a", "an", "and", "or", "in", "on", "for", "with", "to", "by", "from", "at", "under", "via",
           "exposure", "effect", "effects", "level", "levels", "based", "using", "use", "type", "types", "behavior",
           "behaviour", "performance", "property", "properties", "process", "system", "systems", "method", "methods",
           "data", "capacity", "rate", "time", "value", "values", "model", "models", "analysis", "study", "early",
           "full", "new", "large", "small", "high", "low"}


def components(term: str, domain: str) -> list:
    """The basic concepts inside a compound term that has no ontology term of its own ("CO2 adsorption capacity" ->
    CO2 (ChEBI) + adsorption capacity), longest parts first, at most 3."""
    words = term.split()
    if len(words) < 2:
        return []
    covered, out, asked = set(), [], 0
    for n in range(len(words) - 1, 0, -1):
        for i in range(len(words) - n + 1):
            span = set(range(i, i + n))
            part = words[i:i + n]
            if span & covered or all(w.lower() in GENERIC for w in part) or part[0].lower() in GENERIC \
                    or part[-1].lower() in GENERIC or (n == 1 and len(part[0]) < 2):
                continue
            if asked == 6:  # at most 6 lookups per term (the services limit requests)
                return sorted(out, key=lambda c: term.find(c["text"]))
            asked += 1
            hit = ground_term(" ".join(part), domain, strict=True)  # parts: only the domain's own ontologies
            if hit:
                covered |= span
                out.append({"text": " ".join(part), **hit})
                if len(out) == 3:
                    return out
    return sorted(out, key=lambda c: term.find(c["text"]))


def _variants(term, parts):
    """The term with a part replaced by that part's names ("carbon dioxide adsorption capacity")."""
    out = []
    for p in parts:
        for name in [p["label"]] + p["synonyms"][:3]:
            if _compact(name) != _compact(p["text"]) and good_name(name, p["text"], p["label"]):
                out.append(re.sub(re.escape(p["text"]), name, term, flags=re.I))
    return out[:3]


def ground(template: dict) -> dict:
    """Link every concept slot, or else the basic concepts inside it, and fill in its search names."""
    from concurrent.futures import ThreadPoolExecutor
    slots = [s for s in SLOTS if template.get(s, {}).get("term")]
    domain = template["domain"]
    with ThreadPoolExecutor(2) as pool:  # Wikidata and TIB do not like many parallel requests
        found = dict(zip(slots, pool.map(lambda s: ground_term(template[s]["term"], domain), slots)))
    for s in SLOTS:
        if s not in template:
            continue
        slot = template[s]
        slot["ground"] = found.get(s)
        slot["parts"] = [] if slot["ground"] or not slot.get("term") else components(slot["term"], domain)
        slot["names"] = cluster(slot) if slot.get("term") else []
        if slot["parts"]:
            slot["names"] = list(dict.fromkeys(slot["names"] + _variants(slot["term"], slot["parts"])))[:8]
    return template


# ---------- 3. JSON-LD and SHACL ----------

CONTEXT = {
    "kg": "https://paperkg.local/schema#", "iop": "https://w3id.org/iadopt/ont/", "obo": RO,
    "skos": "http://www.w3.org/2004/02/skos/core#", "dcterms": "http://purl.org/dc/terms/",
    "qudt": "http://qudt.org/schema/qudt/", "xsd": "http://www.w3.org/2001/XMLSchema#",
}
SHAPES = """
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix kg: <https://paperkg.local/schema#> .
@prefix kgsh: <https://paperkg.local/shapes#> .
@prefix iop: <https://w3id.org/iadopt/ont/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

kgsh:Question a sh:NodeShape ; sh:targetClass kg:ResearchQuestion ;
  sh:property [ sh:path kg:questionType ; sh:minCount 1 ; sh:maxCount 1 ;
                sh:in ( "effect" "mechanism" "comparison" "method" "prediction" "dataset" "overview" "other" ) ;
                sh:message "The question type is missing" ] ;
  sh:property [ sh:path kg:domain ; sh:minCount 1 ; sh:message "The domain is missing" ] ;
  sh:or ( [ sh:path kg:dependentVariable ; sh:minCount 1 ] [ sh:path kg:usesMethod ; sh:minCount 1 ] ) ;
  sh:message "The question needs an object / property of interest or a method" .

kgsh:Variable a sh:NodeShape ; sh:targetClass iop:Variable ;
  sh:or ( [ sh:path iop:hasProperty ; sh:minCount 1 ] [ sh:path iop:hasObjectOfInterest ; sh:minCount 1 ] ) ;
  sh:message "A variable needs a property or an object of interest" .

kgsh:Concept a sh:NodeShape ; sh:targetClass skos:Concept ;
  sh:property [ sh:path skos:prefLabel ; sh:minCount 1 ; sh:maxCount 1 ; sh:message "A concept needs one name" ] .

kgsh:Linked a sh:NodeShape ; sh:targetClass skos:Concept ; sh:severity sh:Info ;
  sh:or ( [ sh:path kg:groundedIn ; sh:minCount 1 ] [ sh:path kg:hasComponent ; sh:minCount 1 ]
          [ sh:path skos:broadMatch ; sh:minCount 1 ] ) ;
  sh:message "Neither the concept nor a part of it is in an ontology (searched by its name and synonyms only)" .

kgsh:Constraint a sh:NodeShape ; sh:targetClass iop:Constraint ;
  sh:property [ sh:path kg:value ; sh:minCount 1 ; sh:datatype xsd:double ; sh:message "A condition needs a number" ] ;
  sh:property [ sh:path kg:unit ; sh:minCount 1 ; sh:nodeKind sh:IRI ; sh:pattern "^http://qudt.org/vocab/unit/" ;
                sh:severity sh:Warning ; sh:message "Unit not recognised (no QUDT unit): compared as text only" ] .
"""


def _concept(slot, qid, name):
    g = slot.get("ground") or {}
    node = {"@id": g["iri"] if g.get("iri") else f"{qid}/concept/{urllib.parse.quote(_compact(slot['term']))}",
            "@type": "skos:Concept", "skos:prefLabel": g.get("label") or slot["term"],
            "skos:altLabel": [n for n in slot.get("names", []) if n != (g.get("label") or slot["term"])],
            "kg:slot": name}
    if g.get("iri"):
        node["kg:groundedIn"] = g["source"]
        node["skos:broader"] = [{"skos:prefLabel": p} for p in g.get("parents", [])]
    if slot.get("anchor"):  # no ontology term of its own: a narrower concept of the anchor class
        a = slot["anchor"]
        node["skos:broadMatch"] = {"@id": a["iri"], "@type": "skos:Concept", "skos:prefLabel": a["label"],
                                   "kg:groundedIn": a["source"]}
    if slot.get("definition"):
        node["skos:definition"] = slot["definition"]
    if slot.get("parts"):  # the basic concepts of a compound term ("CO2" and "adsorption capacity")
        node["kg:hasComponent"] = [{"@id": p["iri"], "@type": "skos:Concept", "skos:prefLabel": p["label"],
                                    "skos:altLabel": p["synonyms"][:6], "kg:groundedIn": p["source"]}
                                   for p in slot["parts"]]
    return node


def to_jsonld(template: dict, qid: str) -> dict:
    """The filled template as JSON-LD: a kg:ResearchQuestion with I-ADOPT variables and an RO relation."""
    has = lambda s: template.get(s, {}).get("term")
    doc = {"@context": CONTEXT, "@id": qid, "@type": "kg:ResearchQuestion",
           "dcterms:description": template.get("text", ""), "kg:questionType": template["question_type"],
           "kg:domain": template["domain"], "kg:keyword": template.get("keywords", [])}
    dependent = {"@id": qid + "/dependent", "@type": "iop:Variable"}
    if has("property"):
        dependent["iop:hasProperty"] = _concept(template["property"], qid, "property")
    if has("object_of_interest"):
        dependent["iop:hasObjectOfInterest"] = _concept(template["object_of_interest"], qid, "object_of_interest")
    if has("matrix"):
        dependent["iop:hasMatrix"] = _concept(template["matrix"], qid, "matrix")
    constraints = []
    for k, c in enumerate(template.get("conditions", [])):
        node = {"@id": f"{qid}/condition/{k}", "@type": "iop:Constraint", "kg:quantity": c["quantity"],
                "kg:comparator": c["comparator"], "kg:value": {"@value": float(c["value"]), "@type": "xsd:double"},
                "kg:text": " / ".join(c.get("forms", []))}
        if c.get("unit_iri"):
            node["kg:unit"] = {"@id": c["unit_iri"]}
            node["kg:siValue"] = {"@value": float(c["si_value"]), "@type": "xsd:double"}
        constraints.append(node)
    if constraints:
        dependent["iop:hasConstraint"] = constraints
    if len(dependent) > 2:
        doc["kg:dependentVariable"] = dependent
    if has("factor"):
        independent = {"@id": qid + "/independent", "@type": "iop:Variable",
                       "iop:hasObjectOfInterest": _concept(template["factor"], qid, "factor")}
        rel = template.get("relation") or {}
        polarity = rel.get("polarity", "unknown")
        ro = RELATIONS.get((rel.get("predicate"), polarity if polarity in ("positive", "negative") else None))
        if ro and "kg:dependentVariable" in doc:
            independent["obo:" + ro[0]] = {"@id": dependent["@id"]}
        independent["kg:relation"] = rel.get("predicate", "none")
        independent["kg:polarity"] = polarity
        doc["kg:independentVariable"] = independent
    if has("method"):
        doc["kg:usesMethod"] = _concept(template["method"], qid, "method")
    return doc


def to_graph(template: dict, qid: str):
    import rdflib
    return rdflib.Graph().parse(data=json.dumps(to_jsonld(template, qid)), format="json-ld")


def validate(template: dict, qid: str = "urn:paperkg:question:check") -> list:
    """SHACL check of the filled template: [{severity, message, focus}] (empty = conforms)."""
    import pyshacl
    import rdflib
    data = to_graph(template, qid)
    shapes = rdflib.Graph().parse(data=SHAPES, format="turtle")
    _, report, _ = pyshacl.validate(data, shacl_graph=shapes, inference="none", allow_infos=True,
                                    allow_warnings=True)
    sh = rdflib.Namespace("http://www.w3.org/ns/shacl#")
    out = []
    for result in report.subjects(rdflib.RDF.type, sh.ValidationResult):
        focus = report.value(result, sh.focusNode)
        label = data.value(focus, rdflib.URIRef("http://www.w3.org/2004/02/skos/core#prefLabel"))
        out.append({"severity": str(report.value(result, sh.resultSeverity)).rsplit("#", 1)[-1],
                    "message": str(report.value(result, sh.resultMessage)), "focus": str(label or focus)})
    return sorted(out, key=lambda r: ["Violation", "Warning", "Info"].index(r["severity"]))


# ---------- 4. Queries for the paper sources ----------

def _or(names):
    quoted = [f'"{n}"' if " " in n or "-" in n else n for n in names if not re.search(r'["()]', n)]
    return "(" + " OR ".join(quoted[:6]) + ")" if quoted else ""


def compile_queries(template: dict) -> dict:
    """{"boolean": OpenAlex boolean queries (most specific first), "short": 2-5 word queries for sources without
    boolean search, "sentence": the question for search by meaning and for ranking}."""
    names = {s: template[s]["names"] for s in SLOTS if template.get(s, {}).get("names")}
    asked = template["question_type"]
    # The method is the answer of a "which methods" question, so it is not required there
    core = [s for s in ("object_of_interest", "property", "factor", "matrix") if s in names]
    if asked != "method" and "method" in names:
        core.append("method")
    boolean = []
    if len(core) >= 2:
        boolean.append(" AND ".join(_or(names[s]) for s in core[:3]))
    for pair in (("object_of_interest", "property"), ("factor", "property"), ("object_of_interest", "factor"),
                 ("object_of_interest", "method"), ("property", "method")):
        if all(p in names for p in pair):
            q = " AND ".join(_or(names[p]) for p in pair)
            if q not in boolean:
                boolean.append(q)
    if len(core) == 1:
        boolean.append(_or(names[core[0]]))
    # One step broader: the object's broader ontology terms (more papers, less precise)
    obj = template.get("object_of_interest") or {}
    parents = (obj.get("ground") or {}).get("parents") or ([obj["anchor"]["label"]] if obj.get("anchor") else [])
    if parents and "property" in names:
        boolean.append(" AND ".join([_or(parents), _or(names["property"])]))
    terms = {s: template[s]["term"] for s in SLOTS if template.get(s, {}).get("term")}
    short = []
    for pair in (("object_of_interest", "property"), ("factor", "property"), ("object_of_interest", "factor"),
                 ("method",), ("object_of_interest", "method")):
        if all(p in terms for p in pair):
            q = " ".join(terms[p] for p in pair)
            if q not in short:
                short.append(q)
    parts = [template.get("text", "")]
    described = ", ".join(f"{s.replace('_', ' ')}: {terms[s]}" for s in SLOTS if s in terms)
    sentence = (parts[0] + (f" ({described})" if described else "")).strip()
    return {"boolean": [b for b in boolean if b][:5], "short": short[:5], "sentence": sentence}


# ---------- 5. The project's own concepts that match a slot ----------

def library(template: dict) -> dict:
    """{slot: [{id, label, type}]} - entities of the open project whose name or merged spelling is one of the slot's
    names (or its ontology term's synonyms)."""
    with kb._connect() as conn:
        nodes = conn.execute("SELECT id, type, label FROM nodes WHERE type NOT IN "
                             "('paper','author','institution','venue','field')").fetchall()
        aliases = conn.execute("SELECT type, alias, canonical FROM aliases").fetchall()
    by_name = {}
    for n in nodes:
        by_name.setdefault(_compact(n["label"]), []).append(n)
    ids = {(n["type"], n["label"]): n for n in nodes}
    for a in aliases:
        if (a["type"], a["canonical"]) in ids:
            by_name.setdefault(_compact(a["alias"]), []).append(ids[(a["type"], a["canonical"])])
    out = {}
    for s in SLOTS:
        found = {}
        for name in (template.get(s) or {}).get("names", []):
            for n in by_name.get(_compact(name), []):
                found[n["id"]] = {"id": n["id"], "label": n["label"], "type": n["type"]}
        if found:
            out[s] = list(found.values())[:8]
    return out


# ---------- Storage ----------

def init_table():
    with kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS questions (id INTEGER PRIMARY KEY, text TEXT, template_json TEXT, "
                     "updated TEXT)")


def save(template: dict, qid=None) -> int:
    init_table()
    with kb._lock, kb._connect() as conn:
        if qid:
            conn.execute("UPDATE questions SET text=?, template_json=?, updated=? WHERE id=?",
                         (template.get("text", ""), json.dumps(template, ensure_ascii=False), kb.now(), qid))
            return qid
        cur = conn.execute("INSERT INTO questions (text, template_json, updated) VALUES (?,?,?)",
                           (template.get("text", ""), json.dumps(template, ensure_ascii=False), kb.now()))
        return cur.lastrowid


def load(qid: int):
    init_table()
    with kb._connect() as conn:
        row = conn.execute("SELECT template_json FROM questions WHERE id=?", (qid,)).fetchone()
    return json.loads(row["template_json"]) if row else None


def all_saved():
    try:
        with kb._connect() as conn:
            return [(r["id"], json.loads(r["template_json"])) for r in
                    conn.execute("SELECT id, template_json FROM questions ORDER BY id")]
    except Exception:
        return []


def iri(qid: int, project: str) -> str:
    return f"urn:paperkg:{urllib.parse.quote(project, safe='')}:question:{qid}"


# ---------- Clarifying concepts no ontology has (or vague ones) ----------

# Classes so general that anchoring a concept there says nothing (upper ontologies, Wikidata top classes)
TOO_GENERAL = {"entity", "thing", "object", "process", "quality", "property", "material entity", "continuant",
               "occurrent", "concept", "abstract object", "physical object", "matter", "substance", "phenomenon",
               "activity", "action", "system", "information content entity", "quantity", "physical quantity",
               "class", "idea", "term", "attribute", "characteristic", "measure", "measurement",
               "chemical substance", "chemical entity", "molecular entity", "chemical compound", "product", "result",
               "output", "input", "factor", "variable", "parameter", "condition", "state", "event"}
CLARIFY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["terms"], "properties": {"terms": {
    "type": "array", "items": {"type": "object", "additionalProperties": False,
                               "required": ["n", "fits", "vague", "meanings", "definition", "broader"],
                               "properties": {
                                   "n": {"type": "integer"},
                                   "fits": {"type": "boolean",
                                            "description": "false if the linked ontology term means something else "
                                                           "than the term in this question (e.g. biological ageing "
                                                           "for the ageing of a material); true if it fits or if "
                                                           "there is no link"},
                                   "vague": {"type": "boolean",
                                             "description": "true only if the term has clearly different meanings "
                                                            "in this question that would find different papers"},
                                   "meanings": {"type": "array", "items": {"type": "string"},
                                                "description": "if vague: 2-3 precise readings as short terms, "
                                                               "else empty"},
                                   "definition": {"type": "string",
                                                  "description": "'X is a <broader term> that ...' in one sentence"},
                                   "broader": {"type": "array", "items": {"type": "string"},
                                               "description": "1-3 broader terms, from the closest to the most "
                                                              "general, each a standard name a dictionary or "
                                                              "ontology of the field would have"}}}}}}


def clarify(template: dict) -> dict:
    """For every concept slot that no ontology has (not even its parts), and for terms that may be vague: one LLM
    request gives a definition ("X is a Y that ..."), its broader terms and, if vague, its possible meanings. The
    broader terms are looked up from the closest one up; the first that an ontology has anchors the concept
    (slot["anchor"]), unless it is too general to say anything (entity, process, quality, ...). The user is asked
    (slot["ask"]) only if the term is vague or still nothing anchors it. Slots already clarified for the same term
    are skipped."""
    todo = [s for s in SLOTS if template.get(s, {}).get("term")
            and template[s].get("clarified_for") != template[s]["term"]]
    if not todo:
        return template
    from extractor import generate_text
    def linked(slot):
        g = slot.get("ground")
        if not g:
            return ""
        broader = f"; broader: {', '.join(g['parents'][:3])}" if g.get("parents") else ""
        meaning = f": {g['description']}" if g.get("description") else ""
        return f"  (linked to {g['source']} '{g['label']}'{meaning}{broader})"
    lines = [f"{n}. [{s.replace('_', ' ')}] {template[s]['term']}{linked(template[s])}" for n, s in enumerate(todo)]
    prompt = ("Research question (" + template["domain"] + "): " + template.get("text", "") + "\n\nFor each term "
              "below, as used in this question: does the ontology term it is linked to (if any) have the same "
              "meaning? Is it vague (clearly different meanings that would find different "
              "papers)? If so, give 2-3 precise readings. Define it in one sentence as 'X is a <broader term> that "
              "...', and list 1-3 broader terms from the closest to the most general, using standard names a "
              "dictionary or an ontology of the field would contain (e.g. 'CO2 adsorption capacity' -> "
              "'adsorption capacity', 'capacity').\n\n" + "\n".join(lines))
    try:
        answers = json.loads(generate_text(prompt, json_schema=CLARIFY_SCHEMA, timeout_ms=90_000,
                                           task="answer"))["terms"]
    except Exception as e:  # no LLM now: keep the slots as they are, try again on the next update
        template["clarify_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        return template
    template.pop("clarify_error", None)
    from extractor import last_model
    used = last_model()
    for a in answers:
        if not 0 <= a["n"] < len(todo):
            continue
        slot = template[todo[a["n"]]]
        slot["clarified_for"] = slot["term"]
        slot["clarified_by"] = used   # provenance of the definition, broader terms and readings
        slot["definition"] = a["definition"].strip()
        slot["broader"] = [b.strip() for b in a["broader"] if b.strip()][:3]
        slot.pop("anchor", None)
        slot.pop("ask", None)
        if slot.get("ground") and not a["fits"]:  # linked to a term with another meaning: drop the link
            slot["rejected"] = {k: slot["ground"][k] for k in ("source", "label", "iri")}
            slot["ground"] = None
            slot["parts"] = components(slot["term"], template["domain"])
            slot["names"] = cluster(slot)
        if not slot.get("ground"):
            for depth, name in enumerate(slot["broader"], 1):
                if name.lower() in TOO_GENERAL:
                    break
                hit = ground_term(name, template["domain"], strict=True)  # the domain's own ontologies
                if hit and hit["label"].lower() not in TOO_GENERAL:
                    slot["anchor"] = {**hit, "via": name, "depth": depth}
                    break
        if a["vague"] and len(a["meanings"]) >= 2:
            slot["ask"] = {"reason": "vague", "meanings": [m.strip() for m in a["meanings"] if m.strip()][:3]}
        elif not (slot.get("ground") or slot.get("parts") or slot.get("anchor")):
            slot["ask"] = {"reason": "not found",
                           "meanings": [b for b in slot["broader"] if b.lower() not in TOO_GENERAL][:3]}
    return template


def prepare(template: dict, qid=None, regrounded=True) -> dict:
    """Ground, clarify, check, store and describe a template for the UI."""
    started = time.time()
    if regrounded:
        ground(template)
        clarify(template)
    template["conditions"] = [normalise(c) for c in template.get("conditions", [])]
    qid = save(template, qid)
    return {"id": qid, "template": template, "checks": validate(template), "library": library(template),
            "queries": compile_queries(template), "seconds": round(time.time() - started, 1)}
