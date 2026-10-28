"""Bottom layer of the knowledge base: every paragraph (chunk) of every paper in an SQLite FTS5 index
(BM25 ranking).

Runs entirely locally (no cost, no network); searching thousands of paragraphs takes milliseconds.
Every chunk keeps its page and position in the PDF, so search results can be highlighted in the PDF.
"""
import json
import re

import pymupdf

import kb

MIN_CHARS = 60     # very short text blocks (headers, page numbers, figure labels) are not indexed on their own
MERGE_BELOW = 250  # short paragraphs are merged with the next one so sentences are not split apart


def _blocks(path):
    """Paragraphs as (page number, [x0, y0, x1, y1], text)."""
    with pymupdf.open(path) as doc:
        for page_no, page in enumerate(doc):
            pending = None
            for x0, y0, x1, y1, text, _, kind in page.get_text("blocks"):
                if kind != 0:  # image block
                    continue
                text = re.sub(r"-\n(?=[a-z])", "", text)  # words hyphenated at line ends
                text = re.sub(r"\s+", " ", text).strip()
                if pending:  # merge with the previous short paragraph
                    px0, py0, px1, py1, ptext = pending
                    x0, y0, x1, y1 = min(x0, px0), min(y0, py0), max(x1, px1), max(y1, py1)
                    text = ptext + " " + text
                    pending = None
                if len(text) < MERGE_BELOW:
                    pending = (x0, y0, x1, y1, text)
                    continue
                yield page_no, [round(v, 1) for v in (x0, y0, x1, y1)], text
            if pending and len(pending[4]) >= MIN_CHARS:
                yield page_no, [round(v, 1) for v in pending[:4]], pending[4]


def index_paper(pid: str, file_hash: str, path):
    rows = [(text, pid, file_hash, page, json.dumps(bbox)) for page, bbox, text in _blocks(path)]
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM passages WHERE paper_id=?", (pid,))
        conn.executemany("INSERT INTO passages (text, paper_id, file_hash, page, bbox) VALUES (?,?,?,?,?)", rows)
    return len(rows)


def ensure_index():
    """Index papers that are in the knowledge base but not in the full-text index yet."""
    with kb._connect() as conn:
        todo = conn.execute("""SELECT id, file_hash FROM papers
                               WHERE id NOT IN (SELECT DISTINCT paper_id FROM passages)""").fetchall()
    for row in todo:
        path = kb.pdf_path(row["file_hash"])
        if path.exists():
            index_paper(row["id"], row["file_hash"], path)


def _fts_query(query: str) -> str:
    """Turn plain text into an FTS5 query: any word may match (OR); BM25 ranks passages matching more words first."""
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 1]
    return " OR ".join(f'"{w}"' for w in words)


def search(query: str, limit=8, paper_id=None):
    match = _fts_query(query)
    if not match:
        return []
    sql = """SELECT passages.rowid AS id, passages.text, passages.paper_id, passages.file_hash,
                    passages.page, passages.bbox, papers.title
             FROM passages JOIN papers ON papers.id = passages.paper_id
             WHERE passages MATCH ?""" + (" AND passages.paper_id = ?" if paper_id else "") + \
          " ORDER BY bm25(passages) LIMIT ?"
    with kb._connect() as conn:
        rows = conn.execute(sql, (match, paper_id, limit) if paper_id else (match, limit)).fetchall()
    return [_row(r) for r in rows]


def _row(r):
    return {"id": r["id"], "text": r["text"], "paper_id": r["paper_id"], "file_hash": r["file_hash"],
            "page": int(r["page"]), "bbox": json.loads(r["bbox"]), "title": r["title"]}
