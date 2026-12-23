"""layoutsplit: repairs of GROBID's paragraphs from the page layout (no LLM). GROBID sometimes joins two paragraphs
when the second one starts after a citation number or at the top of a column, although the page shows a new
paragraph (indented first line, or extra space above). structure.parse() calls repair() on every GROBID result;
INDENT_SPLIT=off in .env turns it off.

A line starts a new paragraph inside a GROBID paragraph when
  indent  it stands MIN_INDENT to MAX_INDENT points right of the left edge of the lines around it, and the line after
          it is back at the left edge (a whole indented block, such as an abstract in a box, is no new paragraph), or
  gap     the space above it is more than GAP times the usual line distance (papers that do not indent), and nothing
          (formula, figure) stands in that space;
and in both cases the text before it ends a sentence and the line does not start with a small letter (so
superscripts, tall inline formulas and text that goes on after a figure do not count).

RED, no source: MIN_INDENT, MAX_INDENT and GAP are our own values, checked on 20 pages of 10 papers only.

It also puts back the first letter of a sentence where GROBID lost it after a citation number ("[59] owever" ->
"However"), read from the PDF.
"""
import os
import re
import statistics
import unicodedata
from collections import Counter

MIN_INDENT, MAX_INDENT, GAP = 5, 25, 1.35
KEY = 24   # letters and digits of a line's start that are looked up in the paragraph
SENTENCE_BEFORE = re.compile(r"[.?!:][\"'”’)\]]*(\s*[\[(]?\d[\d,–−\-\s]*[\])]?)?\s*$")


def enabled() -> bool:
    return os.environ.get("INDENT_SPLIT", "on").strip().lower() != "off"


def _norm(text):
    """Letters and digits only, lower case, and for each one its position in the text."""
    out, pos = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isalnum():
                out.append(c.lower())
                pos.append(i)
    return "".join(out), pos


def page_lines(doc) -> dict:
    """page -> its visual lines [{"bbox", "text"}] in PDF order (pieces of one line are joined)."""
    pages = {}
    for p, page in enumerate(doc):
        out = []
        for b, block in enumerate(page.get_text("dict")["blocks"]):
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"])
                if not text.strip() or abs(line["dir"][1]) > 0.1:   # empty, or turned by 90 degrees
                    continue
                x0, y0, x1, y1 = line["bbox"]
                last = out[-1] if out else None
                if last and last["block"] == b:
                    q = last["bbox"]
                    if min(q[3], y1) - max(q[1], y0) > 0.5 * min(q[3] - q[1], y1 - y0) and -3 < x0 - q[2] < 25:
                        last["text"] += " " + text
                        last["bbox"] = [q[0], min(q[1], y0), max(q[2], x1), max(q[3], y1)]
                        continue
                out.append({"block": b, "bbox": [x0, y0, x1, y1], "text": text})
        pages[p] = out
    return pages


def _own_lines(para, pages):
    """The lines of a paragraph, part by part: [[(page, line)]]; only lines whose text is in the paragraph."""
    text, _ = _norm(para["text"])
    out = []
    for part in para["parts"]:
        x0, y0, x1, y1 = part["bbox"]
        rows = []
        for ln in pages.get(part["page"], []):
            a, b, c, d = ln["bbox"]
            if a < x0 - 4 or c > x1 + 12 or not y0 - 3 < (b + d) / 2 < y1 + 3:
                continue
            key, _ = _norm(ln["text"])
            if len(key) >= 8 and (key[2:2 + KEY] in text or key[-KEY:-2] in text):
                rows.append((part["page"], ln))
        out.append(sorted(rows, key=lambda r: r[1]["bbox"][1]))
    return out


def _starts(rows, page_rows):
    """Indexes in rows (the lines of one column piece) that look like the first line of a paragraph."""
    if not rows:
        return []
    xs = [r[1]["bbox"][0] for r in rows]
    column = [ln["bbox"][0] for ln in page_rows if ln["bbox"][2] - ln["bbox"][0] > 90 and
              min(xs) - MAX_INDENT < ln["bbox"][0] < min(xs) + MAX_INDENT + 2]
    left = Counter(round(x) for x in (xs if len(xs) >= 5 else column or xs)).most_common(1)[0][0]
    bottoms = [r[1]["bbox"][3] for r in rows]
    steps = [b - a for a, b in zip(bottoms, bottoms[1:]) if 5 < b - a < 30]
    pitch = statistics.median(steps) if steps else 12
    out = []
    for i, (_, ln) in enumerate(rows):
        ind = ln["bbox"][0] - left
        back = i + 1 == len(rows) or rows[i + 1][1]["bbox"][0] - left < 3
        if MIN_INDENT <= ind < MAX_INDENT and back:
            out.append(i)
        elif i and abs(ind) < 3 and bottoms[i] - bottoms[i - 1] > GAP * pitch:
            top, low = bottoms[i - 1], ln["bbox"][1]
            if not any(o is not ln and o["bbox"][0] < ln["bbox"][2] and o["bbox"][2] > ln["bbox"][0] and
                       top - 2 < (o["bbox"][1] + o["bbox"][3]) / 2 < low + 2 for o in page_rows):
                out.append(i)
    return out


def _find(line_text, text, pos, raw, after):
    """(position in the paragraph's text where this line starts, letters GROBID lost there), or None (not found, or
    no start of a sentence)."""
    first = re.search(r"[^\W_]", line_text)
    if not first or first.group().islower():
        return None
    key, kpos = _norm(line_text)
    for skip in (0, 1, 2):   # GROBID can lose the first letter of a sentence
        k = key[skip:skip + KEY]
        if len(k) < 10:
            return None
        hits = [m.start() for m in re.finditer(re.escape(k), text) if pos[m.start()] > after]
        if len(hits) == 1:
            at = pos[hits[0]]
            while at > after + 1 and raw[at - 1] not in " \t":   # an opening bracket or quote belongs to the line
                at -= 1
            lost = line_text[kpos[0]:kpos[skip]] if skip else ""
            return (at, lost) if SENTENCE_BEFORE.search(raw[:at]) else None
    return None


def _cut(para, cuts):
    """A paragraph -> its pieces. cuts: [(text position, lost letters, part number, y where the first line begins)].
    The boxes are cut at that height, so together they cover the same area as before."""
    out = []
    end = (len(para["text"]), "", len(para["parts"]), 0)
    for (a, lost, i, top), (b, _, j, low) in zip([(0, "", 0, None)] + cuts, cuts + [end]):
        raw = para["text"][a:b]
        lead = len(raw) - len(raw.lstrip()) - len(lost)
        text = lost + raw.strip()
        sents = []
        for s, e in para.get("sentences") or []:
            s, e = max(s, a) - a - lead, min(e, b) - a - lead
            s, e = (0 if s <= len(lost) else s), min(len(text), e)
            if e > s:
                sents.append((s, e))
        parts = []
        for k, q in enumerate(para["parts"][i:j + 1], i):
            x0, y0, x1, y1 = q["bbox"]
            y0, y1 = (max(y0, top) if k == i and top is not None else y0), (min(y1, low) if k == j else y1)
            if y1 - y0 > 2:
                parts.append({**q, "block": len(parts), "bbox": [x0, round(y0, 1), x1, round(y1, 1)]})
        out.append({**para, "text": text, "sentences": sents, "parts": parts or para["parts"]})
    return [p for p in out if p["text"]]


def _first_letters(para, whole):
    """Put back first letters GROBID lost: a sentence that starts in the middle of a word of the PDF text."""
    text, sents, shift, n = para["text"], [], 0, 0
    for s, e in para.get("sentences") or []:
        s, e = s + shift, e + shift
        head = text[s:s + 40]
        add = ""
        if head[:1].isalpha() and s:
            hits = {m.group(1) for m in re.finditer(r"(?<![^\W\d_])([A-Z])" + r"\s*".join(map(re.escape, head[:25].split())),
                                                    whole)}
            if len(hits) == 1 and not re.search(r"(?<![^\W\d_])" + r"\s*".join(map(re.escape, head[:25].split())), whole):
                add = hits.pop()
        if add:
            text = text[:s] + add + text[s:]
            shift += 1
            e += 1
            n += 1
        sents.append((s, e))
    if n:
        para["text"], para["sentences"] = text, sents
    return n


def repair(struct, doc) -> dict:
    """Split joined paragraphs and put back lost first letters, in place. Returns the counts."""
    pages = page_lines(doc)
    count = {"split": 0, "letters": 0}
    flat = {p: re.sub(r"\s+", " ", " ".join(ln["text"] for ln in rows)) for p, rows in pages.items()}
    out = []
    for para in struct["paragraphs"]:
        roles = set(struct["sections"][para["section"]].get("roles") or []) if para.get("section") is not None else set()
        if para["kind"] != "paragraph" or not para.get("parts") or "doco:Bibliography" in roles:
            out.append(para)
            continue
        count["letters"] += _first_letters(para, " ".join(flat[p] for p in sorted({x["page"] for x in para["parts"]})
                                                          if p in flat))
        raw = para["text"]
        text, pos = _norm(raw)
        cuts, after = [], 0
        for k, piece in enumerate(_own_lines(para, pages)):
            for i in _starts(piece, pages[piece[0][0]] if piece else []):
                found = _find(piece[i][1]["text"], text, pos, raw, after)
                if found:
                    after = found[0]
                    cuts.append((*found, k, piece[i][1]["bbox"][1]))
        count["split"] += len(cuts)
        out += _cut(para, cuts) if cuts else [para]
    struct["paragraphs"][:] = out
    struct["layout_repair"] = count
    return count
