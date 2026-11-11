"""Find a sentence in the PDF and return the position of its paragraph and lines (for highlighting in the UI).

Sentences copied by the LLM often differ slightly from the PDF text (hyphenation at line ends, the "ﬁ"
ligature, spacing), so this does not do an exact string search: both sides are split into normalised
word sequences and the longest common run is located.
"""
import difflib
import re
import threading
import unicodedata
from functools import lru_cache

import pymupdf


def _norm(word: str) -> str:
    word = unicodedata.normalize("NFKC", word).lower()  # NFKC turns "ﬁ" into "fi"
    return re.sub(r"[^\w]", "", word)


def _tokens(text: str):
    return [t for t in (_norm(w) for w in text.split()) if t]


class PdfIndex:
    """Open a PDF once and cache the words and positions of every page for repeated lookups."""

    def __init__(self, path):
        self.doc = pymupdf.open(path)
        self.pages = []
        for page in self.doc:
            words = []  # (normalised word, block number, line number, Rect, raw word)
            for x0, y0, x1, y1, w, block, line, _ in page.get_text("words"):
                # join words hyphenated at the end of a line ("know-" + "ledge")
                if words and words[-1][4].endswith("-") and (words[-1][1], words[-1][2]) != (block, line):
                    prev = words.pop()
                    words.append((prev[0] + _norm(w), prev[1], prev[2], prev[3] | pymupdf.Rect(x0, y0, x1, y1), w))
                    continue
                n = _norm(w)
                if n:
                    words.append((n, block, line, pymupdf.Rect(x0, y0, x1, y1), w))
            blocks = {b[5]: pymupdf.Rect(b[:4]) for b in page.get_text("blocks")}
            self.pages.append({"words": words, "blocks": blocks,
                               "width": page.rect.width, "height": page.rect.height})
        self.doc.close()

    def _match(self, page_no, quote_tokens):
        """Longest common run on one page: (number of matched words, start index, end index)."""
        page_tokens = [w[0] for w in self.pages[page_no]["words"]]
        sm = difflib.SequenceMatcher(None, page_tokens, quote_tokens, autojunk=False)
        m = sm.find_longest_match(0, len(page_tokens), 0, len(quote_tokens))
        # extend the longest run to the length of the whole sentence
        start = max(0, m.a - m.b)
        end = min(len(page_tokens), start + len(quote_tokens))
        return m.size, start, end

    def locate(self, quote: str, page_hint: int, only_hint=False):
        """Returns {page, width, height, paragraph: [rect], sentence: [rect]}, or None if not found.
        page_hint is 1-based; with only_hint=True, only that page is searched."""
        q = _tokens(quote)
        if not q:
            return None
        need = min(len(q), 4)
        hint = page_hint - 1
        order = [p for p in ((hint,) if only_hint else (hint, hint - 1, hint + 1)) if 0 <= p < len(self.pages)]
        rest = [] if only_hint else [p for p in range(len(self.pages)) if p not in order]
        best = (0, 0, 0, 0)
        for i, p in enumerate(order + rest):
            size, start, end = self._match(p, q)
            if size > best[0]:
                best = (size, p, start, end)
            if i == len(order) - 1 and best[0] >= max(need, len(q) * 0.6):
                break  # already a good match near the hinted page, no need to search the whole paper
        size, p, start, end = best
        if size < need:
            return None

        page = self.pages[p]
        span = page["words"][start:end]
        # sentence: word rectangles merged per line
        lines = {}
        for _, block, line, rect, _ in span:
            key = (block, line)
            lines[key] = lines[key] | rect if key in lines else pymupdf.Rect(rect)
        # paragraph: the text blocks these words are in
        paragraph = [page["blocks"][b] for b in sorted({w[1] for w in span}) if b in page["blocks"]]

        def as_list(r):
            return [round(r.x0, 1), round(r.y0, 1), round(r.x1, 1), round(r.y1, 1)]

        return {"page": p, "width": page["width"], "height": page["height"],
                "paragraph": [as_list(r) for r in paragraph],
                "sentence": [as_list(r) for r in lines.values()]}


_index_lock = threading.Lock()


@lru_cache(maxsize=8)
def _cached_index(path: str, mtime: float) -> PdfIndex:
    return PdfIndex(path)


def index_for(path) -> PdfIndex:
    """A PdfIndex for this file, reused across calls (opening and indexing a PDF takes a moment)."""
    import os
    with _index_lock:
        return _cached_index(str(path), os.path.getmtime(path))


def locate_mentions(pdf_path, meta: dict, node_id) -> list:
    """Locate every quoted sentence of an extraction result in the PDF. node_id is kb.node_id."""
    index = PdfIndex(pdf_path)

    def find(quote, page):
        # If the sentence cannot be found, at least jump to the page the LLM named (approx=True, no highlight)
        last = len(index.pages) - 1
        return index.locate(quote, page) or {"page": min(max(page - 1, 0), last), "approx": True,
                                             "paragraph": [], "sentence": []}

    out = []
    for m in meta.get("entity_mentions", []):
        ref = node_id(m["entity_type"], m["entity"])
        loc = find(m["quote"], m["page"])
        loc["mito"] = mention_type(m["entity"], m["quote"])
        out.append({"ref": ref, "quote": m["quote"], "loc": loc})
    for r in meta.get("relations", []):
        if r.get("evidence"):
            ref = edge_ref(node_id(r["source_type"], r["source"]), r["relation"], node_id(r["target_type"], r["target"]))
            out.append({"ref": ref, "quote": r["evidence"], "loc": find(r["evidence"], r["page"])})
    return out


def mention_type(name: str, quote: str) -> str:
    """MiTO mention type: "explicit" when the sentence names the entity (its name or the abbreviation in
    "Full Name (ACR)"), else "implicit" (the sentence is about it without naming it)."""
    q = " " + " ".join(_tokens(quote)) + " "
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", name)
    names = [name] + ([m.group(1), m.group(2)] if m else [])
    return "explicit" if any(" " + " ".join(_tokens(n)) + " " in q for n in names if _tokens(n)) else "implicit"


def edge_ref(source, relation, target):
    return f"{source}|{relation}|{target}"
