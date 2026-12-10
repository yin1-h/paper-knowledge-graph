"""transcribe: read pages of a scanned PDF again from their image. A scan carries an OCR text layer whose tables and
equations are often unreadable ("4.32 x lo-'' T2 e'L33iT"); the layer model reads the page image instead and writes
tables as Markdown and equations as LaTeX. Only pages that are needed are read (the tables the atomic layer
refers to, atoms.py), up to PAGES_PER_REQUEST page images per request, and every page is stored once.
"""
import base64
import json

import kb

PAGES_PER_REQUEST = 4
DPI = 150

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["pages"], "properties": {
    "pages": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["page", "text"], "properties": {
            "page": {"type": "integer", "description": "the page number as given"},
            "text": {"type": "string", "description": "the transcription"}}}}}}

PROMPT = ("These are scanned pages of a paper (page numbers given before each image). Transcribe each page: every "
          "table as a Markdown table exactly as printed (numbers with their exponents and footnote marks, units in "
          "the header, the table title above it, footnotes below it), every displayed equation in LaTeX, and the "
          "running text as plain text. Copy what is printed; do not correct or complete it.")


def init_table():
    with kb._lock, kb._connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS page_text (paper_id TEXT, page INTEGER, text TEXT, "
                     "PRIMARY KEY (paper_id, page))")
        if "model" not in {r[1] for r in conn.execute("PRAGMA table_info(page_text)")}:   # provenance
            conn.execute("ALTER TABLE page_text ADD COLUMN model TEXT")


def stored(pid) -> dict:
    init_table()
    with kb._connect() as conn:
        return {r[0]: r[1] for r in conn.execute("SELECT page, text FROM page_text WHERE paper_id=?", (pid,))}


def pages(pid, wanted, on_status=lambda text: None) -> dict:
    """{page (1-based): transcription} for the wanted pages of a paper; pages not read yet are read now (LLM)."""
    import pymupdf
    from extractor import complete, last_model
    have = stored(pid)
    todo = sorted({p for p in wanted if p not in have})
    if not todo:
        return {p: have[p] for p in wanted if p in have}
    paper = kb.get_paper(pid)
    path = kb.pdf_path(paper["file_hash"])
    with pymupdf.open(path) as doc:
        for k in range(0, len(todo), PAGES_PER_REQUEST):
            batch = [p for p in todo[k:k + PAGES_PER_REQUEST] if 1 <= p <= len(doc)]
            if not batch:
                continue
            on_status(f"Reading scanned page(s) {', '.join(map(str, batch))} of {paper['title'][:50]} from the image")
            content = [{"type": "text", "text": PROMPT}]
            for p in batch:
                png = doc[p - 1].get_pixmap(dpi=DPI).tobytes("png")
                content += [{"type": "text", "text": f"Page {p}:"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                                                      base64.b64encode(png).decode()}}]
            out = json.loads(complete([{"role": "user", "content": content}], "layer", SCHEMA, timeout_s=600,
                                      label=f"transcribe {paper['title'][:50]}"))
            with kb._lock, kb._connect() as conn:
                for x in out["pages"]:
                    if x["page"] in batch:
                        conn.execute("INSERT OR REPLACE INTO page_text (paper_id, page, text, model) VALUES (?,?,?,?)",
                                     (pid, x["page"], x["text"], last_model()))
    have = stored(pid)
    return {p: have[p] for p in wanted if p in have}
