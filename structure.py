"""The structure of a paper, described with two SPAR ontologies (http://www.sparontologies.net):

  DoCO (Document Components Ontology): sections with their titles, paragraphs, sentences, figure and table boxes
       with their captions, the abstract, front matter and bibliography
  DEO  (Discourse Elements Ontology): the rhetorical role of each section (deo:Introduction, deo:Methods,
       deo:Results, deo:Discussion, deo:Conclusion, ...), from its title; a subsection without a recognisable
       title takes the role of its parent ("2.1 Synthesis" under "2 Experimental" -> Methods)

With it, every sentence the program locates in the PDF (where a concept is mentioned, the evidence of a relation,
a citing sentence) gets a position that does not depend on the page layout of this particular PDF version:
"3.2 Oxidative stability (Results) > paragraph 4 > sentence 2", "Figure 3 > caption > sentence 1", or
"inside Figure 3" for text in a figure (axis labels, legends). The page is kept as well.

Two parsers give the same format (parse() chooses, no LLM):
  grobid  GROBID, a parser made for scholarly PDFs, running as a local server (grobid.py); used when it answers
  rules   PyMuPDF and the rules below (no server needed; the fallback). Headings are found by their font (bold or
          larger than the body text), their numbering (1, 2.3, IV.) or a known section name (Introduction,
          Methods, ...), including ACS "■ INTRODUCTION" and run-in headings ("Data preparation. We ...").
The rules also check GROBID's result: when GROBID keeps less than half of the text (posters, slides) the rules'
structure is used, and an abstract only the rules found is added.
"""
import re
from collections import Counter

import pymupdf

VERSION = 2  # stored structures of an older VERSION are parsed again (2: GROBID when available)
# Scanned PDFs (an OCR text layer over page images) parsed before OCR_FIX lost most of their text to "figure text";
# only they are parsed again (pipeline.backfill_structure), so the paragraph numbers of the other papers stay
OCR_FIX = 1

# DEO class (or DoCO class for non-rhetorical parts) by words in the section title, first match wins
ROLES = [
    (r"\babstract\b", "doco:Abstract"),
    (r"introduc", "deo:Introduction"),
    (r"related work|literature review|prior work|previous work|state of the art", "deo:RelatedWork"),
    (r"background|preliminar|theoretical (framework|basis)|^theory$", "deo:Background"),
    (r"motivation", "deo:Motivation"),
    (r"problem (statement|formulation|definition|setting|setup)", "deo:ProblemStatement"),
    (r"author contribution|contributions of the authors|credit author", "deo:AuthorContribution"),
    (r"contribution", "deo:Contribution"),
    (r"results? and discussion|discussion and results", "deo:Results deo:Discussion"),
    (r"materials? and methods?|experimental (section|procedures?|details|methods?)|^experimental$", "deo:Materials deo:Methods"),
    (r"^materials$|^chemicals$|^reagents", "deo:Materials"),
    (r"method|approach|computational details|simulation details|procedure|implementation|algorithm|"
     r"methodolog|synthesis|characteri[sz]ation|calculation|model(l)?ing details|technical details", "deo:Methods"),
    (r"\bmodel\b|architecture|framework|formulation", "deo:Model"),
    (r"experiments?$|evaluation|benchmark|empirical|ablation|case stud", "deo:Evaluation"),
    (r"\bresults?\b|findings", "deo:Results"),
    (r"discussion|limitations", "deo:Discussion"),
    (r"future work|outlook|perspective", "deo:FutureWork"),
    (r"conclu|summary|closing remarks", "deo:Conclusion"),
    (r"acknowledg", "deo:Acknowledgements"),
    (r"data (and code )?availability|data description|dataset description", "deo:DatasetDescription"),
    (r"code availability|software availability", "deo:ExternalResourceDescription"),
    (r"supporting information|supplementary|supplemental", "deo:SupplementaryInformationDescription"),
    (r"^references|bibliography|literature cited|works cited|references and notes|notes and references",
     "doco:Bibliography"),
    (r"appendix|^appendices", "doco:Appendix"),
    (r"competing interest|conflicts? of interest|declaration|funding|author information|corresponding author|"
     r"orcid|notes$|ethics", "doco:BackMatter"),
]
ROLE_NAMES = {"doco:Abstract": "Abstract", "deo:Introduction": "Introduction", "deo:RelatedWork": "Related work",
              "deo:Background": "Background", "deo:Motivation": "Motivation",
              "deo:ProblemStatement": "Problem statement", "deo:Contribution": "Contribution",
              "deo:Materials": "Materials", "deo:Methods": "Methods", "deo:Model": "Model",
              "deo:Evaluation": "Evaluation", "deo:Results": "Results", "deo:Discussion": "Discussion",
              "deo:FutureWork": "Future work", "deo:Conclusion": "Conclusion",
              "deo:Acknowledgements": "Acknowledgements", "deo:AuthorContribution": "Author contributions",
              "deo:DatasetDescription": "Data availability",
              "deo:ExternalResourceDescription": "Code availability",
              "deo:SupplementaryInformationDescription": "Supporting information",
              "doco:Bibliography": "References", "doco:Appendix": "Appendix", "doco:BackMatter": "Back matter",
              "doco:FrontMatter": "Front matter"}
KNOWN = re.compile(r"^(abstract|introduction|background|related work|methods?|methodology|materials and methods|"
                   r"experimental( section| details| methods)?|results?|discussion|results and discussion|"
                   r"conclusions?|summary|acknowledge?ments?|references|bibliography|appendix|supporting information|"
                   r"computational (details|methods)|data availability|code availability|author contributions|"
                   r"limitations|outlook|future work|experiments|evaluation|preliminaries|literature cited)$", re.I)
NUMBERED = re.compile(r"^(?P<num>(?:\d{1,2}(?:\.\d{1,2}){0,3}|[IVX]{1,4}|[A-H](?:\.\d{1,2}){0,2}))\.?\s+"
                      r"(?P<title>[A-ZÀ-ɏ].{1,110})$")
CAPTION = re.compile(r"^\s*(?P<kind>fig(?:ure)?s?\.?|scheme|chart|table|tab\.)\s*(?P<num>S?\d{1,3}[a-z]?)\s*"
                     r"(?:[.:|—–\-]|\s{1,3}(?=[A-Z(]))", re.I)
# Sentence ends: not after common abbreviations, initials or numbers ("et al.", "Fig. 3", "e.g.", "J. Smith", "1.5")
_ABBREV = r"(?<!\bal)(?<!\bFig)(?<!\bFigs)(?<!\be\.g)(?<!\bi\.e)(?<!\bEq)(?<!\bEqs)(?<!\bRef)(?<!\bRefs)(?<!\bvs)" \
          r"(?<!\bca)(?<!\bapprox)(?<!\bNo)(?<!\bSec)(?<!\bcf)(?<!\bresp)(?<!\b[A-Z])"
SENTENCE_END = re.compile(_ABBREV + r"[.?!](?:[\[⟦(]?[\d,–−\-\s]{1,25}[\])⟧])?(?=\s+[A-Z(\[\"'“\d])")


def _role(title: str):
    t = re.sub(r"^[\W\d.IVX]+\s", "", title.strip()).strip(" .:").lower()
    for pattern, role in ROLES:
        if re.search(pattern, t):
            return role.split()
    return []


def split_sentences(text: str) -> list:
    """[(start, end)] of the sentences of a paragraph."""
    out, start = [], 0
    for m in SENTENCE_END.finditer(text):
        out.append((start, m.end()))
        start = m.end()
        while start < len(text) and text[start] == " ":
            start += 1
    if start < len(text):
        out.append((start, len(text)))
    return out


# ---------- Reading the PDF ----------

def _is_bold(span) -> bool:
    return bool(span["flags"] & 16) or bool(re.search(r"bold|black|heavy|semibold|demi", span["font"], re.I))


def _lines(doc):
    """Every text line: dict(page, block, bbox, text, size, bold, first = first line of its block, starts_bold)."""
    out = []
    for p, page in enumerate(doc):
        for b, block in enumerate(page.get_text("dict")["blocks"]):
            for k, line in enumerate(block.get("lines", [])):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in line["spans"]).strip()
                chars = sum(len(s["text"].strip()) for s in spans)
                size = sum(s["size"] * len(s["text"].strip()) for s in spans) / chars
                bold_chars = sum(len(s["text"].strip()) for s in spans if _is_bold(s))
                lead = []  # leading bold spans (run-in heading)
                for s in line["spans"]:
                    if s["text"].strip() and not _is_bold(s):
                        break
                    lead.append(s["text"])
                out.append({"page": p, "block": b, "bbox": list(line["bbox"]), "text": text, "size": size,
                            "bold": bold_chars >= 0.8 * chars, "first": k == 0, "single": len(block.get("lines", [])) == 1, "lead": "".join(lead).strip(),
                            "pw": page.rect.width, "ph": page.rect.height})
    return out


def _figure_regions(doc, cell=8):
    """Per page: rectangles of images and vector drawings (plots, schemes). Everything drawn is marked on a grid of
    8-pt cells and connected areas become regions (page.cluster_drawings takes minutes on plots with 10^5 paths)."""
    import numpy as np
    from scipy import ndimage
    regions = []
    for page in doc:
        w, h = page.rect.width, page.rect.height
        grid = np.zeros((int(h // cell) + 2, int(w // cell) + 2), bool)
        for kind, (x0, y0, x1, y1) in page.get_bboxlog():
            # text of any kind (fill-, stroke-, clip-text, and ignore-text: the invisible OCR layer of a scanned page,
            # which would make the whole text area one "figure"), and the page background (a scan is one page image)
            if kind.endswith("-text") or (x1 - x0 > 0.9 * w and y1 - y0 > 0.9 * h):
                continue
            if (x1 - x0 < 3 and y1 - y0 > 0.25 * h) or (y1 - y0 < 3 and x1 - x0 > 0.25 * w):
                continue  # column rules and separators would join everything on the page into one "figure"
            grid[max(0, int(y0 // cell)):int(y1 // cell) + 1, max(0, int(x0 // cell)):int(x1 // cell) + 1] = True
        labels, _ = ndimage.label(ndimage.binary_dilation(grid))  # parts of one plot a few points apart join
        rects = []
        for k, sl in enumerate(ndimage.find_objects(labels), 1):
            r = pymupdf.Rect(sl[1].start * cell, sl[0].start * cell, sl[1].stop * cell, sl[0].stop * cell) & page.rect
            filled = grid[sl].mean()  # a frame around text (a box, a table grid) is mostly empty inside
            if r.width > 60 and r.height > 40 and r.width * r.height < 0.95 * w * h and filled > 0.25:
                rects.append(r)
        regions.append(rects)
    return regions


def _heading(line, body, prev_size):
    """(number, title, level) if the line is a section heading, else None."""
    text = re.sub(r"^[■▪□\s]+", "", line["text"]).strip()  # ACS "■ INTRODUCTION"
    acs = text != line["text"].strip()
    caps = text.isupper() and len(re.sub(r"[^A-Z]", "", text)) >= 4  # "1. INTRODUCTION" (ACS, ICLR: not bold)
    if not text or len(text) > 120 or len(text.split()) > 14 or text.endswith((",", ";")) or \
            re.search(r"\d{4}\)|et al\.|doi|http", text, re.I):
        return None
    bigger = line["size"] > body + 0.6
    styled = line["bold"] or bigger or acs
    m = NUMBERED.match(text)
    if m and (styled or caps or line.get("single") and _role(m.group("title"))) and line["size"] >= body - 0.6 and not text.rstrip().endswith("."):
        num = m.group("num")
        level = 1 if re.fullmatch(r"[IVX]+", num) else num.count(".") + 1
        title = m.group("title").strip()
        return num, title.title() if title.isupper() else title, level
    if KNOWN.match(text.strip(" .:")) and text[0].isupper() and (styled or caps or line.get("single")):  # a heading alone in its block
        return "", text.strip(" .:").title() if caps else text.strip(" .:"), 1
    if acs and caps:
        return "", text.title(), 1
    return None


def parse(path) -> dict:
    """{"version", "parser", "sections": [...], "paragraphs": [...], "figures": [...]} of a PDF: GROBID when its
    server answers, else the PyMuPDF rules (see the module text)."""
    import grobid
    import layoutsplit
    rules = parse_rules(path)
    if not grobid.available():
        return rules
    try:
        struct = grobid.to_structure(grobid.fulltext(path), VERSION, _role)
    except Exception as e:
        print(f"GROBID failed, using the rules ({type(e).__name__}: {str(e)[:120]})")
        return {**rules, "grobid_error": f"{type(e).__name__}: {str(e)[:120]}"}
    body = lambda st: sum(len(p["text"]) for p in st["paragraphs"] if p["kind"] == "paragraph" and
                          not {"doco:Bibliography", "doco:FrontMatter"} & set(st["sections"][p["section"]]["roles"]))
    if body(struct) < 0.5 * body(rules):
        print(f"GROBID kept {body(struct)} of {body(rules)} characters, using the rules")
        return {**rules, "grobid_error": "kept less than half of the text"}
    if layoutsplit.enabled():   # GROBID joined paragraphs the page shows apart (indent, space): split them
        with pymupdf.open(path) as doc:
            layoutsplit.repair(struct, doc)
    _merge_headings(struct, rules)
    _merge_rules(struct, rules)
    _number(struct["paragraphs"])
    return struct


NOT_HEADINGS = re.compile(r"^(keywords?|title|authors?|to be cited as|link to (the )?vor|cite this( article)?|"
                          r"how to cite|article information|author manuscript)$", re.I)


def _merge_headings(struct, rules):
    """Headings the rules found and GROBID missed (ACS "■ RESULTS AND DISCUSSION", bold run-in subheadings
    "Thermal Analysis. The ...") start a section at the GROBID paragraph that covers the first paragraph under them,
    with the level, parent and role the rules gave them; the paragraphs after it move there until the next section.
    Headings the rules are known to invent (Title, Authors, Keywords ...) are left out."""
    secs, paras = struct["sections"], struct["paragraphs"]
    norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    have = {norm(x["title"]): x["n"] for x in secs}
    body = [p for p in paras if p["kind"] == "paragraph"]
    rp = [p for p in rules["paragraphs"] if p["kind"] == "paragraph" and p["parts"]]
    kids = {}
    for x in rules["sections"]:
        if x.get("parent") is not None:
            kids.setdefault(x["parent"], []).append(x["n"])

    def under(n):   # a section and its subsections
        out = [n]
        for k in kids.get(n, []):
            out += under(k)
        return out

    mapped = {}
    for x in rules["sections"]:
        if not x["n"] or x.get("unheaded") or NOT_HEADINGS.match(x["title"].strip(" .:")) or                 {"doco:FrontMatter", "doco:Bibliography"} & set(x["roles"]):
            continue
        key = norm(x["title"])
        if key in have:
            mapped[x["n"]] = have[key]
            continue
        inside = set(under(x["n"]))
        first = next((p for p in rp if p["section"] in inside), None)
        if not first or not body:
            continue
        g = max(body, key=lambda q: _covered(first, [q]))
        if _covered(first, [g]) < 0.3:
            continue
        old = g["section"]
        starts_old = old and next(q for q in body if q["section"] == old) is g
        own = any(p["section"] == x["n"] for p in rp)
        if own and starts_old:   # GROBID has a heading at the same place, with other words
            mapped[x["n"]] = old
            continue
        parent = mapped.get(x.get("parent")) if x.get("parent") is not None else None
        if parent is None and x["level"] > 1 and old and own:   # a subsection of the GROBID section it falls into
            parent = old
        n = len(secs)
        secs.append({"n": n, "number": x["number"], "title": x["title"], "level": secs[parent]["level"] + 1
                     if parent is not None else 1, "roles": x["roles"] or (secs[parent]["roles"] if parent is not None
                                                                          else []),
                     "page": x["page"], "parent": parent, "from_rules": True})
        mapped[x["n"]] = have[key] = n
        if not own:   # a heading over subsections only ("4 Computational Methods" > "4.1 ..."): no text moves
            if starts_old and not secs[old]["number"]:
                secs[old].update(parent=n, level=secs[n]["level"] + 1)
            continue
        for q in paras[paras.index(g):]:
            if q["kind"] != "paragraph":
                continue
            if q["section"] != old:
                break
            q["section"] = n
    for x in secs:   # numbered subsections whose parent only the rules found ("4.2" under "4")
        if x["number"] and "." in x["number"] and x.get("parent") is None:
            top = next((y for y in secs if y["number"] == x["number"].rsplit(".", 1)[0]), None)
            if top:
                x.update(parent=top["n"], level=top["level"] + 1,
                         roles=x["roles"] or [r for r in top["roles"] if r.startswith("deo:") or r == "doco:Appendix"])


BOILERPLATE = re.compile(r"corresponding author|e-?mail address|journal homepage|contents lists available|"
                         r"available online|all rights reserved|©|\(c\) \d{4}|creativecommons|open access article|"
                         r"peer.review under|received \d|accepted \d|published (online|by)|downloaded (from|via)|"
                         r"^https?://|doi\.org/|a r t i c l e|a b s t r a c t", re.I)


def _covered(para, others) -> float:
    """Share of a paragraph's area that the parts of other paragraphs cover."""
    area = sum(pymupdf.Rect(q["bbox"]).get_area() for q in para["parts"]) or 1e-6
    hit = 0.0
    for q in para["parts"]:
        r = pymupdf.Rect(q["bbox"])
        for o in others:
            for x in o["parts"]:
                if x["page"] == q["page"]:
                    inter = r & pymupdf.Rect(x["bbox"])
                    hit += 0 if inter.is_empty else inter.get_area()
    return min(1.0, hit / area)


def _merge_rules(struct, rules):
    """Fill what GROBID missed from the rules' structure of the same PDF: captions get the rules' caption boxes
    (GROBID's figure box can cover body text); a GROBID abstract under half the length of the rules' abstract is
    replaced; every rules paragraph no GROBID paragraph covers (title, keywords, a missed abstract, body text
    GROBID dropped or put into a figure) is added after the GROBID paragraph that covers its predecessor."""
    secs, paras = struct["sections"], struct["paragraphs"]
    rsec = {s["n"]: s for s in rules["sections"]}
    caps = {p["figure"]: p for p in rules["paragraphs"] if p["kind"] == "caption"}
    for p in paras:
        if p["kind"] == "caption":
            p["parts"] = caps[p["figure"]]["parts"] if p["figure"] in caps else []
    is_abs = lambda p, ss: "doco:Abstract" in ss[p["section"]]["roles"]
    g_abs = sum(len(p["text"]) for p in paras if p["kind"] == "paragraph" and is_abs(p, {s["n"]: s for s in secs}))
    r_abs = sum(len(p["text"]) for p in rules["paragraphs"] if p["kind"] == "paragraph" and is_abs(p, rsec))
    if g_abs < 0.5 * r_abs:
        abs_n = {s["n"] for s in secs if "doco:Abstract" in s["roles"]}
        paras[:] = [p for p in paras if p["section"] not in abs_n]
    body = [p for p in paras if p["kind"] == "paragraph"]
    taken = body + struct.pop("_covered", [])   # GROBID headings, figures and tables are not missed text
    after = None   # the GROBID paragraph that covers the last rules paragraph seen
    out = {}       # id(GROBID paragraph or None) -> rules paragraphs to insert after it
    for p in rules["paragraphs"]:
        if p["kind"] != "paragraph" or not p["parts"]:
            continue
        roles = rsec[p["section"]]["roles"]
        if {"doco:Bibliography", "doco:BackMatter", "deo:Acknowledgements", "deo:AuthorContribution"} & set(roles):
            continue   # not used for concepts; GROBID's own back sections are kept
        if _covered(p, taken) >= 0.3:
            if _covered(p, body) > 0:
                after = max(body, key=lambda g: _covered(p, [g]))
            continue
        front = bool({"doco:FrontMatter", "doco:Abstract"} & set(roles))
        if (len(p["text"]) < 80 and not front) or BOILERPLATE.search(p["text"]):
            continue   # table cells, headings, running headers, publisher notes
        if "doco:FrontMatter" in roles:
            section = 0
        elif "doco:Abstract" in roles:
            section = next((s["n"] for s in secs if "doco:Abstract" in s["roles"]), None)
            if section is None:
                section = len(secs)
                secs.append({"n": section, "number": "", "title": "Abstract", "level": 1, "roles": ["doco:Abstract"],
                             "page": p["parts"][0]["page"], "parent": None, "unheaded": True})
        elif after is not None:
            section = after["section"]
        else:
            section = 0
        new = {k: v for k, v in p.items() if k not in ("n", "k")} | {"section": section, "filled": True}
        out.setdefault(id(after) if section not in (0,) and "doco:Abstract" not in roles else "front", []).append(new)
    front = out.pop("front", [])
    merged = front[:]
    for g in paras:
        merged.append(g)
        merged += out.pop(id(g), [])
    paras[:] = merged
    _drop_empty(struct)


def _drop_empty(struct):
    """Remove sections without paragraphs and without subsections (running headers GROBID took for headings),
    then number the sections again."""
    secs, paras = struct["sections"], struct["paragraphs"]
    used = {p["section"] for p in paras}
    while True:
        parents = {s["parent"] for s in secs if s.get("parent") is not None}
        gone = {s["n"] for s in secs if s["n"] and s["n"] not in used and s["n"] not in parents}
        if not gone:
            break
        secs[:] = [s for s in secs if s["n"] not in gone]
    new = {s["n"]: k for k, s in enumerate(secs)}
    for s in secs:
        s["n"] = new[s["n"]]
        s["parent"] = new.get(s["parent"]) if s.get("parent") is not None else None
    for p in paras:
        p["section"] = new.get(p["section"], 0)
    for f in struct["figures"]:
        f["section"] = new.get(f["section"], 0) if f.get("section") is not None else None


def _number(paragraphs):
    """Paragraph numbers within their section and figure; sentences where the parser gave none."""
    counter = Counter()
    for k, para in enumerate(paragraphs):
        key = (para["kind"], para["section"], para["figure"])
        counter[key] += 1
        para.update(n=k, k=counter[key])
        if not para.get("sentences"):
            para["sentences"] = split_sentences(para["text"])
        para["sentences"] = [list(x) for x in para["sentences"]]
        para.pop("size", None)


def has_ocr_layer(path) -> bool:
    """A scanned PDF: invisible OCR text over page images."""
    with pymupdf.open(path) as doc:
        return any(k == "ignore-text" for page in doc for k, _ in page.get_bboxlog())


def parse_rules(path) -> dict:
    """The structure of a PDF by the PyMuPDF rules (see the module text)."""
    with pymupdf.open(path) as doc:
        lines = _lines(doc)
        regions = _figure_regions(doc)
    if not lines:
        return {"version": VERSION, "parser": "rules", "sections": [], "paragraphs": [], "figures": []}
    sizes = Counter()
    for ln in lines:
        sizes[round(ln["size"] * 2) / 2] += len(ln["text"])
    body = sizes.most_common(1)[0][0]

    # Running headers / footers: the same text (digits ignored) at the top or bottom of 3+ pages
    edge = Counter(re.sub(r"\d+", "#", ln["text"]) for ln in lines
                   if ln["bbox"][1] < 0.07 * ln["ph"] or ln["bbox"][3] > 0.93 * ln["ph"])
    repeated = {t for t, n in edge.items() if n >= 3}

    sections = [{"n": 0, "number": "", "title": "Front matter", "level": 1, "roles": ["doco:FrontMatter"], "page": 0}]
    figures = {}
    paragraphs = []
    current = None  # paragraph being built

    def in_figure(ln):
        r = pymupdf.Rect(ln["bbox"])
        return any(reg.contains(r) or (reg & r).get_area() > 0.6 * r.get_area() for reg in regions[ln["page"]])

    def close():
        nonlocal current
        if current and current["text"].strip():
            paragraphs.append(current)
        current = None

    def start(kind, ln, section, figure=None):
        nonlocal current
        close()
        current = {"kind": kind, "section": section, "figure": figure, "text": "", "parts": [],
                   "size": ln["size"]}

    def add(ln, text=None):
        text = ln["text"] if text is None else text
        if current["text"].endswith("-") and text[:1].islower():
            current["text"] = current["text"][:-1] + text
        else:
            current["text"] = (current["text"] + " " + text).strip()
        part = next((p for p in current["parts"] if p["page"] == ln["page"] and p["block"] == ln["block"]), None)
        if part:
            b = part["bbox"]
            part["bbox"] = [min(b[0], ln["bbox"][0]), min(b[1], ln["bbox"][1]), max(b[2], ln["bbox"][2]),
                            max(b[3], ln["bbox"][3])]
        else:
            current["parts"].append({"page": ln["page"], "block": ln["block"], "bbox": list(ln["bbox"])})

    lines = _join_numbers(lines)
    prev = None
    for k, ln in enumerate(lines):
        if re.sub(r"\d+", "#", ln["text"]) in repeated or re.fullmatch(r"\d{1,4}", ln["text"]):
            continue  # page header / footer / page number / line number
        sec = sections[-1]["n"]
        head = _heading(ln, body, prev["size"] if prev else body) \
            if ln["first"] or (prev and prev["bold"]) or ln["text"].isupper() else None
        if not head and _subheading(ln, lines[k + 1] if k + 1 < len(lines) else None, body) and \
                sections[-1]["roles"] != ["doco:Bibliography"] and not in_figure(ln) and \
                any(len(p["text"]) >= 300 for p in paragraphs + ([current] if current else [])):  # not author names above the abstract
            top = next((x for x in reversed(sections) if x["level"] == 1 and x["n"]), None)
            under = top and (top["number"] or KNOWN.match(top["title"]))  # "Methods" > "Data preparation"
            head = ("", ln["text"].strip(), 2 if under else 1)
        if head and sections[-1]["roles"] != ["doco:Bibliography"] or head and _role(head[1]):
            num, title, level = head
            if prev and prev["page"] == ln["page"] and prev["bold"] and prev["block"] == ln["block"] and \
                    sections[-1]["page"] == ln["page"] and current is None:
                sections[-1]["title"] += " " + title  # heading broken over two lines
                prev = ln
                continue
            close()
            if num and "." in num:  # "2.3" belongs to "2", "A.1" to "A" (if there is one)
                parent = next((s for s in reversed(sections) if s["number"].rstrip(".") == num.rsplit(".", 1)[0]),
                              None)
            else:
                parent = next((s for s in reversed(sections) if s["level"] < level), None) if level > 1 else None
            inherited = [r for r in parent["roles"] if r.startswith("deo:") or r == "doco:Appendix"] \
                if parent and parent["n"] else []
            roles = _role(title) or inherited or (["doco:Appendix"] if re.match(r"[A-H](\.|$)", num) and
                                                  any(r == ["doco:Bibliography"] for r in
                                                      (s["roles"] for s in sections)) else [])
            sections.append({"n": len(sections), "number": num, "title": title, "level": level, "roles": roles,
                             "page": ln["page"], "parent": parent["n"] if parent else None})
            prev = None
            continue
        cap = CAPTION.match(ln["text"]) if ln["first"] or current is None else None
        if cap and (ln["bold"] or ln["lead"] or len(ln["text"]) > 25):
            kind = "table" if cap.group("kind").lower().startswith("tab") else \
                "scheme" if cap.group("kind").lower().startswith(("scheme", "chart")) else "figure"
            label = {"figure": "Figure", "table": "Table", "scheme": "Scheme"}[kind] + " " + cap.group("num")
            if label not in figures:
                figures[label] = {"label": label, "kind": kind, "page": ln["page"], "section": sec,
                                  "box": _nearest_region(regions[ln["page"]], ln["bbox"], kind)}
            start("caption", ln, sec, label)
            add(ln)
            prev = ln
            continue
        if in_figure(ln) and (ln["size"] < body - 0.4 or len(ln["text"]) < 40):  # not body text on a shaded box
            label = _figure_at(figures, regions, ln)
            if current is None or current["kind"] != "figure-text" or current["figure"] != label:
                start("figure-text", ln, sec, label)
            add(ln)
            prev = ln
            continue
        # Run-in heading: "Data preparation. We collected ..." (bold lead ending with a full stop)
        lead = ln["lead"]
        if ln["first"] and lead and lead != ln["text"] and lead.endswith((".", ":")) and len(lead.split()) <= 8 and \
                lead[0].isupper() and len(lead) > 3 and not CAPTION.match(lead):
            parent = next(x for x in reversed(sections) if not x.get("run_in"))  # run-in headings are siblings
            level = parent["level"] + 1
            roles = _role(lead) or [r for r in parent["roles"] if r.startswith("deo:") or r == "doco:Appendix"]
            if re.match(r"(?i)abstract", lead):
                roles = ["doco:Abstract"]
            sections.append({"n": len(sections), "number": "", "title": lead.strip(" .:"), "level": level,
                             "roles": roles, "page": ln["page"], "parent": parent["n"], "run_in": True})
            start("paragraph", ln, len(sections) - 1)
            add(ln, ln["text"][len(lead):].strip())
            prev = ln
            continue
        # Body text: a new block starts a new paragraph, unless it continues a sentence (next column / page)
        continues = current and current["kind"] == "paragraph" and current["section"] == sec and \
            not re.search(r"[.?!:]\W{0,3}$|[\]⟧]$", current["text"]) and ln["text"][:1].islower()
        same_block = current and current["parts"] and current["parts"][-1]["page"] == ln["page"] and \
            current["parts"][-1]["block"] == ln["block"]
        if current is None or current["kind"] != "paragraph" or current["section"] != sec or \
                (ln["first"] and not continues and not same_block):
            start("paragraph", ln, sec)
        add(ln)
        prev = ln
    close()

    _unheaded_parts(sections, paragraphs)

    for para in paragraphs:
        para["sentences"] = split_sentences(para["text"])
    _number(paragraphs)
    for s in sections:
        s.setdefault("parent", None)
    return {"version": VERSION, "ocr_fix": OCR_FIX, "parser": "rules", "sections": sections, "paragraphs": paragraphs,
            "figures": list(figures.values())}


def _unheaded_parts(sections, paragraphs):
    """Abstract and introduction without a heading (ACS, Nature): in the front matter, the first long paragraph
    is the abstract, and when the paper has no introduction heading, the body text after it is the introduction."""
    front = [p for p in paragraphs if p["section"] == 0 and p["kind"] == "paragraph"]
    roles = {r for s in sections for r in s["roles"]}
    abstract = None
    if "doco:Abstract" not in roles:
        abstract = next((p for p in front if len(p["text"]) >= 500 or re.match(r"(?i)abstract\b", p["text"])), None)
        if abstract:
            sections.append({"n": len(sections), "number": "", "title": "Abstract", "level": 1,
                             "roles": ["doco:Abstract"], "page": abstract["parts"][0]["page"], "parent": None,
                             "unheaded": True})
            abstract["section"] = sections[-1]["n"]
    if "deo:Introduction" not in roles and abstract:
        rest = [p for p in front[front.index(abstract) + 1:] if len(p["text"]) >= 200]
        if rest:
            sections.append({"n": len(sections), "number": "", "title": "Introduction", "level": 1,
                             "roles": ["deo:Introduction"], "page": rest[0]["parts"][0]["page"], "parent": None,
                             "unheaded": True})
            for p in front[front.index(rest[0]):]:
                p["section"] = sections[-1]["n"]


def _join_numbers(lines):
    """A section number set as its own line ("3.1" next to "Geometry Optimization") joins its title."""
    out, skip = [], False
    for k, ln in enumerate(lines):
        if skip:
            skip = False
            continue
        nxt = lines[k + 1] if k + 1 < len(lines) else None
        if nxt and re.fullmatch(r"\d{1,2}(\.\d{1,2}){0,3}\.?|[A-H](\.\d{1,2}){1,2}", ln["text"]) and \
                nxt["page"] == ln["page"] and abs(nxt["bbox"][1] - ln["bbox"][1]) < 3 and nxt["text"][:1].isupper():
            out.append({**nxt, "text": ln["text"].rstrip(".") + " " + nxt["text"], "first": ln["first"] or nxt["first"]})
            skip = True
        else:
            out.append(ln)
    return out


def _subheading(ln, nxt, body) -> bool:
    """An unnumbered bold heading on its own line followed by normal text (Nature, Science)."""
    text = ln["text"].strip()
    return ln["first"] and ln["bold"] and ln["size"] >= body - 0.3 and 2 <= len(text.split()) <= 10 and \
        text[:1].isupper() and not text.endswith((".", ",", ";", ":")) and not CAPTION.match(text) and \
        nxt is not None and not nxt["bold"] and not re.search(r"\d{4}|et al|doi|http|@", text)


def _nearest_region(rects, bbox, kind):
    """The figure (image / drawing) a caption belongs to: above a figure caption, below a table caption."""
    cap = pymupdf.Rect(bbox)
    best, dist = None, 1e9
    for r in rects:
        if r.x1 < cap.x0 - 20 or r.x0 > cap.x1 + 20:
            continue
        d = cap.y0 - r.y1 if kind != "table" else r.y0 - cap.y1
        if -5 <= d < dist:
            best, dist = r, d
    return [round(v, 1) for v in best] if best else None


def _figure_at(figures, regions, ln):
    """Label of the figure a line inside a figure region belongs to (the caption under that region), if known."""
    r = pymupdf.Rect(ln["bbox"])
    for f in figures.values():
        if f["page"] == ln["page"] and f["box"] and pymupdf.Rect(f["box"]).intersects(r):
            return f["label"]
    return None


# ---------- Positions ----------

def _tokens(text):
    return [t for t in re.findall(r"\w+", text.lower()) if t]


def _overlap(a, b) -> float:
    a, b = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = a & b
    return inter.get_area() / max(1e-6, min(a.get_area(), b.get_area())) if not inter.is_empty else 0.0


def position(struct: dict, page: int, rects=(), quote: str = "") -> dict | None:
    """Where a located sentence is in the paper: the paragraph containing its rectangles (page is 0-based), or,
    without rectangles, the paragraph whose text contains the quote. Returns a dict with section, roles,
    paragraph (number within the section or figure), sentence (number within the paragraph), figure, kind
    ("paragraph" | "caption" | "figure-text") and a readable label; None if not found."""
    if not struct or not struct.get("paragraphs"):
        return None
    best, score = None, 0.0
    for para in struct["paragraphs"]:
        if rects:
            s = sum(_overlap(part["bbox"], r) for part in para["parts"] if part["page"] == page for r in rects)
        elif quote and page is not None and any(part["page"] == page for part in para["parts"]):
            q = _tokens(quote)
            s = _share(q, _tokens(para["text"]))
        else:
            continue
        if s > score:
            best, score = para, s
    if best is None or (not rects and score < 0.6):
        return None
    sentence = None
    q = _tokens(quote)
    if q and best["sentences"]:
        shares = [_share(q, _tokens(best["text"][a:b])) for a, b in best["sentences"]]
        top = max(shares)
        if top > 0.3:
            sentence = shares.index(top) + 1
    sec = struct["sections"][best["section"]] if best["section"] is not None else None
    path = _path(struct, sec)
    roles = sec["roles"] if sec else []
    out = {"section": sec["n"] if sec else None, "path": path, "roles": roles, "kind": best["kind"],
           "paragraph": best["k"], "sentence": sentence, "figure": best["figure"], "page": page}
    out["label"] = label(out)
    return out


def _share(q, words) -> float:
    if not q:
        return 0.0
    have = Counter(words)
    hit = 0
    for t in q:
        if have[t] > 0:
            have[t] -= 1
            hit += 1
    return hit / len(q)


def _path(struct, sec):
    out = []
    while sec is not None:
        out.insert(0, (sec["number"] + " " + sec["title"]).strip())
        sec = struct["sections"][sec["parent"]] if sec.get("parent") is not None else None
    return out


def label(pos: dict) -> str:
    """'3.2 Oxidative stability (Results) > paragraph 4 > sentence 2' / 'Figure 3 > caption > sentence 1'."""
    sentence = f" > sentence {pos['sentence']}" if pos.get("sentence") else ""
    if pos["kind"] == "caption":
        part = f" paragraph {pos['paragraph']}" if pos["paragraph"] > 1 else ""
        return f"{pos['figure']} > caption{part}{sentence}"
    if pos["kind"] == "figure-text":
        return f"inside {pos['figure']}" if pos.get("figure") else "inside a figure"
    roles = ", ".join(ROLE_NAMES.get(r, r) for r in pos["roles"] if r != "doco:FrontMatter")
    where = (pos["path"][-1] if pos["path"] else "")
    where += f" ({roles})" if roles and roles.lower() not in where.lower() else ""
    return f"{where} > paragraph {pos['paragraph']}{sentence}"


def outline(struct: dict) -> list:
    """Sections in reading order with their level, roles and number of paragraphs (for the paper details)."""
    paras = Counter(p["section"] for p in struct.get("paragraphs", []) if p["kind"] == "paragraph")
    first = {}
    for p in struct.get("paragraphs", []):
        first.setdefault(p["section"], p["n"])
    secs = [s for s in struct.get("sections", []) if s["n"] > 0 or paras.get(0)]
    for s in sorted(struct.get("sections", []), key=lambda s: -s["level"]):   # a heading over subsections only:
        if s["n"] not in first:                                              # just before its first subsection
            sub = [first[c["n"]] for c in struct["sections"] if c.get("parent") == s["n"] and c["n"] in first]
            if sub:
                first[s["n"]] = min(sub) - 0.5
    order = sorted(secs, key=lambda s: (first.get(s["n"], first.get(s["n"] + 1, 1e9) - 0.5)
                                        if not s.get("unheaded") else first.get(s["n"], 1e9) - 0.1, s["n"]))
    return [{"n": s["n"], "number": s["number"], "title": s["title"], "level": s["level"], "roles": s["roles"],
             "page": s["page"], "paragraphs": paras.get(s["n"], 0), "unheaded": bool(s.get("unheaded"))}
            for s in order]
