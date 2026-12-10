"""How a paper uses each work it cites, described with two SPAR ontologies (http://www.sparontologies.net):

  C4O (Citation Counting and Context Characterisation Ontology): how often each reference is cited in the text
      (c4o:hasInTextCitationFrequency) and the sentences that cite it (in-text reference pointers and their context)
  CiTO (Citation Typing Ontology): why it is cited (cito:usesMethodIn, cito:extends, cito:obtainsBackgroundFrom ...)

Steps (no new tools; PyMuPDF reads the PDF):
  1. Split the PDF text into the body and the reference list (at the "References" heading).
  2. Find the citation style:
       numbered - the reference list is numbered ([1], 1., (1)) and the body cites [3,4] or superscript numbers
                  (superscripts are read from the font flags / a smaller, raised font); each numbered entry is matched
                  to a stored reference by DOI, title, or first author + year
       author-year - otherwise: "Smith et al., 2020" / "Smith and Jones (2019)" in the body, by the first author and
                  year of each stored reference
  3. Count every citation of each reference and keep the first sentences that cite it.
  4. One LLM request per paper gives each cited reference its CiTO type(s) from those sentences.

The result is stored on the paper's references (meta["references"]): in_text (count; None = not found in the PDF),
contexts ([{text, page}]), cito ([CiTO property names]).
"""
import json
import re
import unicodedata

import pymupdf

import metadata

VERSION = 2           # meta["in_text_version"]: papers parsed by an older version are parsed again
                      # 2: every citing sentence is kept (the most telling CONTEXTS of them marked "best"); 1 kept 3
CONTEXTS = 3          # most telling citing sentences per reference: typed with CiTO, shown first
MAX_TYPED = 80        # references sent to the LLM per paper (most cited first)

# CiTO properties the LLM chooses from (local names in http://purl.org/spar/cito/), with what they mean here
CITO = {
    "usesMethodIn": "uses a method, model, code or procedure from the cited work",
    "usesDataFrom": "uses data, parameters or measured values from the cited work",
    "usesConclusionsFrom": "builds on findings or conclusions of the cited work",
    "extends": "extends or improves the cited work",
    "citesAsEvidence": "cites it as evidence for a statement",
    "confirms": "its own results confirm or agree with the cited work",
    "disagreesWith": "its results or view disagree with the cited work",
    "critiques": "points out weaknesses or limitations of the cited work",
    "discusses": "discusses the cited work in some detail",
    "obtainsBackgroundFrom": "general background or motivation",
    "citesAsRelated": "related or comparable work, mentioned in passing",
    "citesAsRecommendedReading": "a review or overview for further reading",
}

HEADING = re.compile(r"^\W*(?:\d+\.?\s*)?(references|bibliography|literature cited|references and notes|"
                     r"notes and references|works cited|reference)\W*$", re.I)
ENTRY = [re.compile(r"^\s*\[(\d{1,3})\]\s*(.*)"), re.compile(r"^\s*\((\d{1,3})\)\s*(.*)"),
         re.compile(r"^\s*(\d{1,3})\.\s*(.*)"), re.compile(r"^\s*(\d{1,3})\s+([A-ZÀ-ɏ].*)"),
         re.compile(r"^\s*(\d{1,3})$")]
NUMBERS = r"\d{1,3}[a-z]?(?:\s*[,;–—−\-]\s*\d{1,3}[a-z]?)*"  # [3,4], [12-15], [7c, 7d, 21]
MARKER = re.compile(r"\[(" + NUMBERS + r")\]|⟦(" + NUMBERS + r")⟧")
PAREN = re.compile(r"\((" + NUMBERS + r")\)")  # Science style "(12, 13)"; also matches equation numbers
SUP_TEXT = re.compile(r"^[\d\s,;–—−\-]+$")  # ACS writes ranges with U+2212
UNITS = {"m", "cm", "mm", "nm", "km", "g", "kg", "mg", "mol", "l", "ml", "s", "k", "j", "kj", "dm", "h", "a", "w",
         "pa", "v", "ev", "hz", "x", "e", "å"}


def _plain(text: str) -> str:
    """Accents removed (Müller -> Muller), so names match however the PDF or the database spells them."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


# ---------- 1. PDF text with superscript citations marked ----------

def _is_sup(span, line_spans) -> bool:
    if span["flags"] & 1:  # PyMuPDF: superscript
        return True
    biggest = max(s["size"] for s in line_spans)
    base = max(s["origin"][1] for s in line_spans if s["size"] >= biggest - 0.1)
    return span["size"] <= 0.8 * biggest and span["origin"][1] < base - 0.5  # smaller and raised


def _line_text(spans) -> str:
    """Text of one line; superscript numbers that look like citations become ⟦3,4⟧ (not exponents, isotopes or
    units: 10³, ¹³C, cm³)."""
    parts, k = [], 0
    while k < len(spans):
        if spans[k]["text"].strip() and _is_sup(spans[k], spans):
            j, text = k, ""
            while j < len(spans) and (_is_sup(spans[j], spans) or not spans[j]["text"].strip()):
                text += spans[j]["text"]
                j += 1
            while j > k + 1 and not spans[j - 1]["text"].strip():  # a space after the number belongs to the text
                j -= 1
                text = text[:len(text) - len(spans[j]["text"])]
            before = "".join(parts).rstrip()
            after = spans[j]["text"] if j < len(spans) else ""
            word = re.findall(r"[A-Za-zÅ]+$", before)
            citation = (SUP_TEXT.match(text.strip()) and any(c.isdigit() for c in text)
                        and text.strip()[0] not in "-−" and before and not before[-1].isdigit()
                        and not (after[:1].isalnum()) and not (word and word[0].lower() in UNITS and len(word[0]) <= 3))
            parts.append(f"⟦{text.strip()}⟧" if citation else text)
            k = j
        else:
            parts.append(spans[k]["text"])
            k += 1
    return "".join(parts)


def read_pdf(path):
    """[(page number, line text)] of the whole PDF."""
    lines = []
    with pymupdf.open(path) as doc:
        for p, page in enumerate(doc, 1):
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"]]
                    if spans:
                        lines.append((p, _line_text(spans)))
    return lines


def heading_at(lines):
    """Index of the first "References" heading after page 1, or None."""
    pages = lines[-1][0] if lines else 0
    return next((k for k, (p, text) in enumerate(lines) if HEADING.match(text.strip()) and (p > 1 or pages == 1)),
                None)


# ---------- 2. Numbered reference lists ----------

def _entries_from(lines, start):
    """({number: entry text}, {line index of every entry start}) for a list numbered 1, 2, 3, ... starting at
    lines[start] (other numbers, e.g. page numbers, are ignored)."""
    entries, heads, current, expected = {}, set(), None, 1
    for k in range(start, len(lines)):
        text = lines[k][1]
        for pattern in ENTRY:
            m = pattern.match(text)
            if m and int(m.group(1)) == expected:
                current, expected = expected, expected + 1
                entries[current] = m.group(2) if m.lastindex >= 2 else ""
                heads.add(k)
                break
        else:
            if current is not None and len(entries[current]) < 600:
                entries[current] += " " + text
    return entries, heads


def numbered_list(lines, heading):
    """The numbered reference list: after the heading, or (no heading, e.g. Wiley and some Nature PDFs) the longest
    list numbered from 1 in the last two thirds of the PDF. Returns (entries, entry-start lines); empty if none."""
    if heading is not None:
        entries, heads = _entries_from(lines, heading + 1)
        if len(entries) >= 3:
            return entries, heads
    best = ({}, set())
    for k in range(len(lines) // 3, len(lines)):
        if any((m := p.match(lines[k][1])) and m.group(1) == "1" for p in ENTRY):
            found = _entries_from(lines, k)
            if len(found[0]) > len(best[0]):
                best = found
    return best if len(best[0]) >= 5 else ({}, set())


def _surname(ref) -> str:
    first = re.split(r"\s+et al\.?|,|;| and ", ref.get("authors") or "")[0].strip()
    return _plain(first.split()[-1]) if first else ""


def match_entries(entries: dict, refs: list) -> dict:
    """{entry number: index in refs}: by DOI, else title, else first author + year (each reference used once)."""
    scored = []
    for num, text in entries.items():
        low, comp, plain = text.lower(), metadata._compact(text), _plain(text)
        for i, r in enumerate(refs):
            title = metadata._compact(r.get("title") or "")
            name, year = _surname(r), str(r.get("year") or "")
            if r.get("doi") and r["doi"].lower() in low:
                scored.append((3, num, i))
            elif len(title) >= 15 and title[:60] in comp:
                scored.append((2, num, i))
            elif len(name) >= 2 and year and re.search(rf"\b{re.escape(name)}\b", plain[:120], re.I) and year in text:
                scored.append((1, num, i))
    taken, used, out = set(), set(), {}
    for score, num, i in sorted(scored, key=lambda s: -s[0]):
        if num not in taken and i not in used:
            # first author + year alone is ambiguous when that author has two references of that year
            if score == 1 and sum(1 for s, n, _ in scored if n == num and s == 1) > 1:
                continue
            taken.add(num)
            used.add(i)
            out[num] = i
    return out


def _numbers(group: str, top: int) -> list:
    tokens = re.findall(r"\d+[a-z]?", group)
    if len(set(tokens)) < len(tokens):  # [2, 2, 1] is a vector (e.g. k-points), not a citation
        return []
    out = []
    for part in re.split(r"[,;]", group):
        ends = [int(x) for x in re.findall(r"\d+", part)]
        if len(ends) == 2 and 0 < ends[1] - ends[0] <= 30:
            out += range(ends[0], ends[1] + 1)
        else:
            out += ends
    return out if out and all(1 <= n <= top for n in out) else []  # [0, 1] is an interval, not a citation


# ---------- 3. Counting and contexts ----------

def _flat(body):
    """The body as one string (hyphenated line breaks joined) and the page of every line start."""
    text, starts = "", []
    for p, line in body:
        if text.endswith("-") and line[:1].islower():
            text = text[:-1]
        elif text:
            text += " "
        starts.append((len(text), p))
        text += line.strip()
    return text, starts


def _page_at(starts, pos):
    page = starts[0][1] if starts else 1
    for offset, p in starts:
        if offset > pos:
            break
        page = p
    return page


# A sentence ends at . ? ! - also when a citation follows the full stop, as in ACS ("... capacity.[10,32-34] In this")
_END = re.compile(r"[.?!](?:[\[⟦][^\]⟧]{0,40}[\]⟧])?(?=\s+[A-Z(\[⟦])")


def _sentence(text, start, end) -> str:
    """The sentence around a citation marker at text[start:end]."""
    lo = max(0, start - 500)
    ends = [m for m in _END.finditer(text, lo, start) if m.end() <= start]
    if ends:
        left = ends[-1].end()
    else:
        left = max(0, start - 300)
        left = text.find(" ", left, start) + 1 if left else 0  # do not start in the middle of a word
    after_stop = start and text[start - 1] in ".?!"  # "... previously.[10,35] The": the marker ends the sentence
    m = _END.search(text, start - 1 if after_stop else end, end + 500)
    right = m.end() if m else min(len(text), end + 300)
    return re.sub(r"⟦(.*?)⟧", r"[\1]", text[left:right].strip())  # superscripts shown as [3,4]


def count(path, refs: list) -> dict:
    """Count in-text citations of refs in the PDF. Returns {"style", "counts": {ref index: n},
    "contexts": {ref index: [{text, page}]}}; references not found in the PDF are missing from counts."""
    lines = read_pdf(path)
    heading = heading_at(lines)
    entries, heads = numbered_list(lines, heading)
    mapped = match_entries(entries, refs) if entries else {}
    if len(mapped) < max(3, 0.3 * min(len(entries), len(refs))):  # a numbered list that is not the bibliography
        mapped = {}
    if mapped:
        # Numbered: the whole text except the entry lines themselves (Nature puts the Methods after the list)
        text, starts = _flat([line for k, line in enumerate(lines) if k not in heads and k != heading])
    else:
        text, starts = _flat(lines[:heading] if heading is not None else lines)
    counts, places = {}, {}

    def hit(i, start, end, together=1):
        """One citation of refs[i]; together = how many works the same marker cites ([8-14]: 7)."""
        counts[i] = counts.get(i, 0) + 1
        places.setdefault(i, []).append((together, start, end))

    def contexts():
        """Every sentence that cites the work, in reading order (a sentence-level citation graph: which sentence
        of this paper rests on which work). The CONTEXTS most telling ones are marked "best": a sentence citing
        one work says more about it than "[8-14]" in the introduction, and later sections (methods, results) more
        than the introduction."""
        out = {}
        for i, found in places.items():
            ranked = sorted(found, key=lambda f: (min(f[0], 4), -f[1]))
            chosen, seen = [], set()
            for _, start, end in ranked:
                s = _sentence(text, start, end)
                if s not in seen:
                    seen.add(s)
                    chosen.append((start, {"text": s[:500], "page": _page_at(starts, start),
                                           "best": len(chosen) < CONTEXTS}))
            out[i] = [c for _, c in sorted(chosen, key=lambda c: c[0])]  # in reading order
        return out

    def cited(found):  # [(match, numbers)] of markers that cite references of the list
        out = [(m, [n for n in dict.fromkeys(_numbers(m.group(1) or m.group(2), len(entries))) if n in mapped])
               for m in found]  # [7c, 7d] cites 7 once
        return [(m, nums) for m, nums in out if nums]

    markers = cited(MARKER.finditer(text)) if mapped else []
    # A paper cites either [12] or superscripts: keep the kind it mostly uses (in a [12] paper, a superscript is
    # an exponent or a figure label such as R²)
    sup = [x for x in markers if x[0].group(2) is not None]
    style = "superscript" if len(sup) > len(markers) / 2 else "numbered"
    markers = sup if style == "superscript" else [x for x in markers if x[0].group(2) is None]
    if mapped:
        # "(12, 13)" only when it explains the citations much better than [12] / superscripts (it also matches
        # equation numbers)
        paren = cited(PAREN.finditer(text))
        distinct = lambda ms: len({n for _, nums in ms for n in nums})
        if distinct(paren) > 2 * distinct(markers) + 3:
            markers, style = paren, "numbered (parentheses)"
    if mapped and len(markers) >= 3:
        for i in mapped.values():
            counts[i] = 0
        for m, nums in markers:
            for num in nums:
                hit(mapped[num], m.start(), m.end(), len(nums))
        return {"style": style, "counts": counts, "contexts": contexts()}
    if mapped:  # numbered list, but citations not recognised in the text: author-year would only find the list
        text, starts = _flat(lines[:heading] if heading is not None else lines)

    # Author-year: "Smith et al., 2020", "Smith and Jones (2019)", "(Smith & Jones, 2019a; ...)"
    plain = "".join(p if len(p := _plain(c)) == 1 else c for c in text)  # accents removed, same positions as text
    found_any = False
    for i, r in enumerate(refs):
        name, year = _surname(r), str(r.get("year") or "")
        if len(name) < 2 or not year.isdigit():
            continue
        pattern = re.compile(rf"\b{re.escape(name)}\b(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][\w'\-]+)?,?\s*\(?\s*"
                             rf"(?:\d{{4}}[a-z]?[,;]\s*)*{year}[a-z]?\b")
        for m in pattern.finditer(plain):
            found_any = True
            hit(i, m.start(), m.end())
    if not found_any:
        return {"style": "none", "counts": {}, "contexts": {}}
    for i in range(len(refs)):
        counts.setdefault(i, 0)
    return {"style": "author-year", "counts": counts, "contexts": contexts()}


# ---------- 4. CiTO types (1 LLM request) ----------

CITO_VERSION = 2  # 2: a type per citing sentence (citation statement) and the finding it is about
TYPE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["statements"], "properties": {
    "statements": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["n", "k", "cito", "claim"],
        "properties": {"n": {"type": "integer"}, "k": {"type": "integer"},
                       "cito": {"type": "array", "items": {"type": "string", "enum": list(CITO)}},
                       "claim": {"type": "integer",
                                 "description": "number of the cited paper's finding this sentence is about, -1 if "
                                                "none or no findings are listed"}}}}}}


def classify(title: str, refs: list, claims_of=lambda ref: []) -> int:
    """Citation statements: every citing sentence gets its own CiTO types (context["cito"]) - one paper may use a
    method of another and dispute its result - and, when the cited paper is in the knowledge base (claims_of gives
    its findings), the finding the sentence supports, disputes or uses (context["claim"]). The types of a reference
    (ref["cito"]) are the union over its sentences: the paper-to-paper view is derived from the statements.
    Returns the number of sentences typed."""
    from extractor import generate_text
    todo = sorted([r for r in refs if r.get("contexts")], key=lambda r: -(r.get("in_text") or 0))[:MAX_TYPED]
    if not todo:
        return 0
    lines, claims = [], {}
    for n, r in enumerate(todo):
        lines.append(f"[{n}] {r['title']} ({r.get('authors') or ''} {r.get('year') or ''}), cited {r['in_text']}x")
        # only the most telling sentences (best): a reference cited 20 times would fill the prompt otherwise
        lines += [f"    ({n}.{k}) p.{c['page']}{_where(c)}: {c['text'][:260]}" for k, c in enumerate(r["contexts"])
                  if c.get("best", True)]
        found = [f for f in (claims_of(r) or []) if f.strip()][:8]
        if found:
            claims[n] = found
            lines.append("    findings of this paper: " + " ".join(f"c{j}) {f[:150]}" for j, f in enumerate(found)))
    prompt = ("Below are references of the paper \"" + title + "\", each with the sentences (n.k) of the paper that "
              "cite it. For EACH sentence give 1-2 citation types (CiTO) that describe what this sentence does with "
              "the cited work:\n" + "\n".join(f"- {k}: {v}" for k, v in CITO.items()) +
              "\nPrefer the specific types (usesMethodIn, usesDataFrom, extends, confirms, disagreesWith ...) when the "
              "sentence says so; use obtainsBackgroundFrom or citesAsRelated when it is only mentioned. When the "
              "cited paper's findings are listed and the sentence supports, confirms, disputes, uses or discusses one "
              "of them, give its number as claim (else -1).\n\n" + "\n".join(lines))
    from extractor import last_model
    out = json.loads(generate_text(prompt, json_schema=TYPE_SCHEMA, timeout_ms=180_000, task="cito"))["statements"]
    used = last_model()   # provenance of the CiTO types and claim links
    typed = 0
    for t in out:
        if not (0 <= t["n"] < len(todo) and 0 <= t["k"] < len(todo[t["n"]]["contexts"])):
            continue
        c = todo[t["n"]]["contexts"][t["k"]]
        c["cito"] = list(dict.fromkeys(x for x in t["cito"] if x in CITO))[:2]
        found = claims.get(t["n"]) or []
        c["claim"] = {"n": t["claim"], "text": found[t["claim"]]} if 0 <= t["claim"] < len(found) else None
        c["cito_model"] = used
        typed += 1
    for r in todo:  # the reference's types: all its sentences' types, the most frequent first
        counts = {}
        for c in r["contexts"]:
            for x in c.get("cito") or []:
                counts[x] = counts.get(x, 0) + 1
        r["cito"] = sorted(counts, key=lambda x: -counts[x])[:3]
    return typed


# ---------- Entry point ----------

def _where(context) -> str:
    """", Methods" - the rhetorical role of the section a citing sentence is in (DEO), for the CiTO prompt."""
    import structure
    pos = context.get("pos") or {}
    roles = [structure.ROLE_NAMES.get(r, r) for r in pos.get("roles", []) if r.startswith("deo:")]
    return f", {'/'.join(roles)}" if roles else ""


def add_positions(refs: list, struct: dict):
    """Position of every citing sentence in the paper (structure.py; context pages are 1-based)."""
    import structure
    for r in refs:
        for c in r.get("contexts") or []:
            c["pos"] = structure.position(struct, c["page"] - 1, (), c["text"])


def _norm(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def annotate(path, meta: dict, on_status=lambda text: None, llm=True, struct=None, claims_of=lambda ref: []) -> dict:
    """Add in-text counts, contexts and CiTO types to meta["references"] (in place). Parsing is redone only for an
    older VERSION; the LLM step only until it has worked once (meta["cito_done"]). With struct (structure.py),
    every citing sentence gets its position. Returns meta."""
    refs = meta.get("references") or []
    if meta.get("in_text_version") != VERSION:
        on_status("Counting in-text citations...")
        result = count(path, refs)
        kept = 0
        for i, r in enumerate(refs):
            # types and claim links of sentences found before stay with the same sentences (no LLM request again)
            old = {_norm(c.get("text")): c for c in r.get("contexts") or [] if c.get("cito") or c.get("claim")}
            r["in_text"] = result["counts"].get(i)
            r["contexts"] = result["contexts"].get(i, [])
            for c in r["contexts"]:
                prev = old.get(_norm(c["text"]))
                if prev:
                    c.update({k: prev[k] for k in ("cito", "claim", "cito_model") if k in prev})
                    kept += 1
            counts = {}
            for c in r["contexts"]:
                for x in c.get("cito") or []:
                    counts[x] = counts.get(x, 0) + 1
            if counts:
                r["cito"] = sorted(counts, key=lambda x: -counts[x])[:3]
            else:
                r.pop("cito", None)
        meta["in_text_style"] = result["style"]
        meta["in_text_version"] = VERSION
        if not kept:   # nothing typed before (or lost): type the sentences again
            meta.pop("cito_done", None)
            meta.pop("cito_version", None)
    if struct:
        add_positions(refs, struct)
    if llm and meta.get("cito_version") != CITO_VERSION:
        if any(r.get("contexts") for r in refs):
            on_status("Typing citing sentences with CiTO (1 LLM request)...")
            classify(meta.get("title") or "", refs, claims_of)
            from extractor import last_model
            meta["cito_model"] = last_model()   # provenance of this paper's CiTO types
        meta["cito_done"] = True
        meta["cito_version"] = CITO_VERSION
    return meta
