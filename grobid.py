"""GROBID (https://github.com/kermitt2/grobid, Apache 2.0): a parser made for scholarly PDFs. It runs as a local
server (Docker, see the README) and returns TEI XML: header, abstract, sections with their numbers, paragraphs split
into sentences with their positions on the page, figures and tables, and the reference list.

structure.parse() uses it when the server answers (GROBID_URL in .env, default http://localhost:8070) and falls back
to its own PyMuPDF rules otherwise. This module turns the TEI into the same structure format (structure.py), so
everything that reads structures (positions of mentions and citing sentences, the segment layer, the paper details)
works the same with either parser. On 12 CO2-capture papers GROBID found the subsections the rules missed (2.1.1 ...,
unnumbered subheadings), did not split a preprint's title page into "Title / Authors / Link to VoR" sections and
did not take body text for a "Keywords" section; it drops front matter and author information (not used anyway).
"""
import os
import re
import time
import xml.etree.ElementTree as ET

import requests

T = "{http://www.tei-c.org/ns/1.0}"
TIMEOUT = 300           # seconds per PDF (the first PDF after the server starts takes longer)
_alive = {"t": 0.0, "ok": False}
BACK_TYPES = {"acknowledgement": "Acknowledgements", "availability": "Data availability", "funding": "Funding",
              "annex": "Appendix", "references": "References"}


def url() -> str:
    return (os.environ.get("GROBID_URL") or "http://localhost:8070").rstrip("/")


def available() -> bool:
    """Whether the GROBID server answers (checked at most once a minute). GROBID_URL=off turns it off."""
    if url().lower() in ("off", "none", "no"):
        return False
    if time.time() - _alive["t"] < 60:
        return _alive["ok"]
    try:
        ok = requests.get(url() + "/api/isalive", timeout=3).text.strip().lower() == "true"
    except requests.RequestException:
        ok = False
    _alive.update(t=time.time(), ok=ok)
    return ok


def fulltext(path) -> str:
    with open(path, "rb") as f:
        r = requests.post(url() + "/api/processFulltextDocument", files={"input": f}, timeout=TIMEOUT,
                          data={"teiCoordinates": ["head", "s", "p", "figure", "biblStruct"], "segmentSentences": "1",
                                "consolidateHeader": "0", "consolidateCitations": "0", "includeRawCitations": "1"})
    if r.status_code == 503:   # all workers busy: one more try
        time.sleep(5)
        return fulltext(path)
    r.raise_for_status()
    return r.text


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def _rects(coords: str):
    """GROBID coords "page,x,y,w,h;..." (page 1-based, PDF points from the top left) -> [(page 0-based, bbox)]."""
    out = []
    for c in (coords or "").split(";"):
        v = c.split(",")
        if len(v) == 5:
            p, x, y, w, h = int(v[0]) - 1, *map(float, v[1:])
            out.append((p, [x, y, x + w, y + h]))
    return out


def _parts(rects):
    """Line rectangles -> one box per column piece: consecutive lines on the same page that overlap horizontally."""
    parts = []
    for p, b in rects:
        last = parts[-1] if parts else None
        if last and last["page"] == p and b[0] < last["bbox"][2] and b[2] > last["bbox"][0] and \
                b[1] < last["bbox"][3] + 30:
            lb = last["bbox"]
            last["bbox"] = [min(lb[0], b[0]), min(lb[1], b[1]), max(lb[2], b[2]), max(lb[3], b[3])]
        else:
            parts.append({"page": p, "block": len(parts), "bbox": [round(v, 1) for v in b]})
    for q in parts:
        q["bbox"] = [round(v, 1) for v in q["bbox"]]
    return parts


def _paragraph(p_el, kind, section, figure=None):
    """A TEI <p> (sentences <s> with coords) -> a structure paragraph with sentence offsets."""
    sents = p_el.findall(T + "s")
    text, offsets, rects = "", [], []
    for s in sents or [p_el]:
        t = _text(s)
        if not t:
            continue
        if text:
            text += " "
        offsets.append((len(text), len(text) + len(t)))
        text += t
        rects += _rects(s.get("coords"))
    if not rects:
        rects = _rects(p_el.get("coords"))
    if not text:
        return None
    return {"kind": kind, "section": section, "figure": figure, "text": text, "parts": _parts(rects),
            "sentences": offsets}


def to_structure(tei: str, version: int, role_of) -> dict:
    """TEI XML -> {"version", "parser", "sections", "paragraphs", "figures"} in the format of structure.parse.
    role_of: structure._role (DEO / DoCO role from a section title)."""
    root = ET.fromstring(tei)
    sections = [{"n": 0, "number": "", "title": "Front matter", "level": 1, "roles": ["doco:FrontMatter"], "page": 0,
                 "parent": None}]
    paragraphs, figures = [], []
    covered = []   # areas of headings, figures and tables (for structure._merge_rules: not text GROBID missed)
    heights = {int(x.get("n", 0)) - 1: float(x.get("lry", 0)) for x in root.iter(T + "surface")}

    def at_edge(el):   # a running header / footer GROBID took for a heading ("Industrial & Engineering ...")
        r = _rects(el.get("coords")) if el is not None else []
        return bool(r) and all(b[1] < 0.07 * heights.get(p, 792) or b[3] > 0.93 * heights.get(p, 792) for p, b in r)

    def add_section(number, title, page, unheaded=False, roles=None):
        number = (number or "").rstrip(".")
        # "■ INTRODUCTION" (ACS), "* sı Supporting Information" (icon glyphs) -> "Introduction", "Supporting ..."
        title = re.sub(r"^(?:[^\w\s(]+\s*|\w*[^\x00-\x7f]\w*\s+(?=\w))+", "", title).strip() or title
        if title.isupper() and len(title) > 3:
            title = title.title()
        level = number.count(".") + 1 if number else 1
        if number and "." in number:   # "2.3" belongs to "2"
            parent = next((s for s in reversed(sections) if s["number"] == number.rsplit(".", 1)[0]), None)
        else:
            parent = None
        own = roles or role_of(title)
        if not number and not own:
            # an unnumbered heading without a known role under a known top section ("Results and Discussion" >
            # "Oxidative degradation study") is its subsection and takes its role
            top = next((s for s in reversed(sections) if s["level"] == 1 and s["n"]), None)
            if top and not top["number"] and [r for r in top["roles"] if r.startswith("deo:")]:
                parent, level = top, 2
        if parent and not number:
            level = parent["level"] + 1
        inherited = [r for r in parent["roles"] if r.startswith("deo:") or r == "doco:Appendix"] if parent else []
        s = {"n": len(sections), "number": number, "title": title, "level": level, "roles": own or inherited,
             "page": page, "parent": parent["n"] if parent else None}
        if unheaded:
            s["unheaded"] = True
        sections.append(s)
        return s["n"]

    def page_of(el, default=0):
        r = _rects(el.get("coords")) or [x for s in el.iter(T + "s") for x in _rects(s.get("coords"))]
        return r[0][0] if r else default

    # Abstract
    abstract = root.find(f".//{T}profileDesc/{T}abstract")
    ps = [p for p in abstract.iter(T + "p")] if abstract is not None else []
    if ps:
        n = add_section("", "Abstract", page_of(ps[0]), unheaded=True, roles=["doco:Abstract"])
        paragraphs += [x for x in (_paragraph(p, "paragraph", n) for p in ps) if x]

    def walk(container, back=False):
        current = None
        for div in container.findall(T + "div"):
            if back and div.get("type") == "references":
                continue
            inner = div.findall(T + "div") if back and div.get("type") else [div]
            for d in inner:
                head = d.find(T + "head")
                title = _text(head) if head is not None else ""
                if not title and back:
                    title = BACK_TYPES.get(div.get("type"), "")
                if title and (head is None or not head.get("n")) and                         (len(title.split()) > 10 or title.rstrip().endswith(".")):
                    title = ""   # a sentence GROBID took for a heading: its text stays in the section before
                if title and at_edge(head):
                    title = ""
                if head is not None and head.get("coords"):
                    covered.append({"parts": _parts(_rects(head.get("coords")))})
                if title:
                    current = add_section(head.get("n") if head is not None else "", title,
                                          page_of(head if head is not None and head.get("coords") else d))
                elif current is None:   # body text before the first heading: the introduction
                    has_intro = any("deo:Introduction" in s["roles"] for s in sections)
                    current = 0 if has_intro else add_section("", "Introduction", page_of(d), unheaded=True,
                                                              roles=["deo:Introduction"])
                for p in d.findall(T + "p"):
                    x = _paragraph(p, "paragraph", current)
                    if x:
                        paragraphs.append(x)

    body = root.find(f".//{T}text/{T}body")
    if body is not None:
        # a heading number in a paper without numbered headings is part of the title ("13C NMR results": a
        # superscript 13 read as section 13)
        heads = [h for h in body.iter(T + "head") if h.get("n")]
        if len(heads) < 2:
            for h in heads:
                h.text = h.get("n").rstrip(".") + (h.text or "")
                del h.attrib["n"]
        walk(body)
    back = root.find(f".//{T}text/{T}back")
    if back is not None:
        walk(back, back=True)
        bibl = back.findall(f".//{T}listBibl/{T}biblStruct")
        if bibl:
            n = add_section("", "References", page_of(bibl[0]), roles=["doco:Bibliography"])
            for b in bibl:
                raw = b.find(f"{T}note[@type='raw_reference']")
                text = _text(raw) if raw is not None else _text(b)
                if text:
                    paragraphs.append({"kind": "paragraph", "section": n, "figure": None, "text": text,
                                       "parts": _parts(_rects(b.get("coords"))), "sentences": [(0, len(text))]})

    # Figures and tables with their captions
    seen = set()
    for f in (body.iter(T + "figure") if body is not None else []):
        kind = "table" if f.get("type") == "table" else "figure"
        head, num = _text(f.find(T + "head")), _text(f.find(T + "label"))
        if not num:
            m = re.search(r"(S?\d{1,3}[a-z]?)", head)
            num = m.group(1) if m else ""
        if re.match(r"(?i)scheme", head):
            kind = "scheme"
        label = {"figure": "Figure", "table": "Table", "scheme": "Scheme"}[kind] + (" " + num if num else "")
        if not num or label in seen:
            if f.get("type") == "table":
                covered.append({"parts": _parts(_rects(f.get("coords")))})
            continue
        seen.add(label)
        rects = _rects(f.get("coords"))
        graphic = f.find(T + "graphic")
        # area that is no body text: the graphic of a figure, the whole of a table (a figure's coords can include
        # body text GROBID took for its caption)
        covered.append({"parts": _parts(_rects(graphic.get("coords")) if graphic is not None else
                                        rects if kind == "table" else [])})
        box = _rects(graphic.get("coords")) if graphic is not None else []
        page = rects[0][0] if rects else 0
        figures.append({"label": label, "kind": kind, "page": page, "section": None,
                        "box": box[0][1] if box else (rects[0][1] if rects else None)})
        desc = f.find(T + "figDesc")
        text = (head + " " + _text(desc)).strip() if desc is not None else head
        if text:
            cap = {"kind": "caption", "section": None, "figure": label, "text": text,
                   "parts": _parts(rects), "sentences": []}
            paragraphs.append(cap)

    # Captions and figures belong to the section of the nearest paragraph before them on the page
    for para in paragraphs:
        if para["kind"] == "caption":
            page = para["parts"][0]["page"] if para["parts"] else 0
            before = [q for q in paragraphs if q["kind"] == "paragraph" and q["parts"] and q["parts"][0]["page"] <= page
                      and sections[q["section"]]["roles"] != ["doco:Bibliography"]]
            para["section"] = before[-1]["section"] if before else 0
            for fig in figures:
                if fig["label"] == para["figure"]:
                    fig["section"] = para["section"]
    return {"version": version, "parser": "grobid", "sections": sections, "paragraphs": paragraphs, "figures": figures,
            "_covered": covered}
