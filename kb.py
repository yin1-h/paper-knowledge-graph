"""Knowledge base: SQLite storage for papers, graph nodes (entities) and edges (relations),
plus the processing state of every PDF in the papers folder.

Tables:
  files       every PDF in the papers folder (identified by file hash) and its state:
              pending / preparing (metadata lookup) / processing (LLM reading) / batch (submitted to Batch) /
              done (in the knowledge base) / error / ignored (removed from the knowledge base)
  batches     submitted Batch jobs whose results have not been collected yet
  papers      full metadata of every paper in the knowledge base
  nodes       every entity in the graph (paper, author, method, dataset, ...), id like "method:transformer"
  edges       relations between entities; paper_id records which paper they came from (used for clean-up)
  edge_refs   the cited work (ref_id, a paper node) a relation of paper paper_id rests on, if any
  mentions    verbatim sentences and paragraph positions of entities / relations in the PDF
              (ref is a node id or "source|relation|target")
  passages    bottom layer of the knowledge base: every paragraph (chunk) of every paper, with an FTS5
              full-text index, see search.py
  vectors     vectors of chunks / entities / topic communities, see embed.py
  links       two-way pointers graph <-> chunks: which chunks (chunk_id) a node or edge (ref) occurs in,
              see graphrag.py
  aliases     alternative names merged away during canonicalization -> canonical name, see canon.py
  communities topic communities of the graph and their summaries (like Microsoft GraphRAG community
              summaries), see graphrag.py
  structure   every paper's sections, paragraphs, sentences, figures and tables (DoCO / DEO), see structure.py
Entities with the same (canonical) name become the same node, so papers connect into one large graph.
"""
import json
import re
import shutil
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

DB_PATH = "knowledge_base.db"
PAPERS_DIR = Path("papers")  # the user puts PDFs here
OLD_PDF_DIR = Path("pdfs")   # older versions stored PDFs by hash here; moved to PAPERS_DIR on start
_lock = threading.Lock()     # several jobs may write at the same time
changes = {"n": 0}           # incremented on every write, so the in-memory vector cache knows when to reload
UNKNOWN = "unknown"          # model of LLM content stored before models were recorded (same as extractor.UNKNOWN)

# Name of the edge between a paper and each kind of entity
PAPER_EDGE = {"task": "addresses", "theory": "uses_theory", "dataset": "uses_dataset", "metric": "evaluated_with",
              "result": "reports", "material": "studies", "condition": "has_condition", "concept": "mentions"}


def _connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def now():
    return datetime.now().isoformat(timespec="seconds")


def init_db():
    with _connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY,
            title TEXT, doi TEXT, year TEXT, venue TEXT,
            citation_count INTEGER, citation_source TEXT,
            file_name TEXT, file_hash TEXT UNIQUE,
            metadata_json TEXT, added_at TEXT
        );
        CREATE TABLE IF NOT EXISTS nodes (
            id TEXT PRIMARY KEY, type TEXT, label TEXT, props_json TEXT
        );
        CREATE TABLE IF NOT EXISTS edges (
            source TEXT, target TEXT, relation TEXT, paper_id TEXT,
            UNIQUE(source, target, relation, paper_id)
        );
        CREATE TABLE IF NOT EXISTS edge_refs (
            source TEXT, target TEXT, relation TEXT, paper_id TEXT, ref_id TEXT,
            UNIQUE(source, target, relation, paper_id, ref_id)
        );
        CREATE TABLE IF NOT EXISTS mentions (
            ref TEXT, paper_id TEXT, quote TEXT, loc_json TEXT
        );
        CREATE INDEX IF NOT EXISTS mentions_ref ON mentions(ref);
        CREATE TABLE IF NOT EXISTS files (
            hash TEXT PRIMARY KEY, path TEXT, file_name TEXT, status TEXT, note TEXT,
            batch TEXT, meta_json TEXT, updated TEXT
        );
        CREATE TABLE IF NOT EXISTS batches (
            name TEXT PRIMARY KEY, model TEXT, hashes_json TEXT, created TEXT, state TEXT
        );
        CREATE TABLE IF NOT EXISTS vectors (
            kind TEXT, key TEXT, paper_id TEXT, vec BLOB, PRIMARY KEY (kind, key)
        );
        CREATE TABLE IF NOT EXISTS links (
            ref TEXT, chunk_id INTEGER, paper_id TEXT, how TEXT, UNIQUE (ref, chunk_id)
        );
        CREATE INDEX IF NOT EXISTS links_ref ON links(ref);
        CREATE INDEX IF NOT EXISTS links_chunk ON links(chunk_id);
        CREATE TABLE IF NOT EXISTS aliases (
            type TEXT, alias_norm TEXT, alias TEXT, canonical TEXT, PRIMARY KEY (type, alias_norm)
        );
        CREATE TABLE IF NOT EXISTS communities (
            id INTEGER PRIMARY KEY, members_json TEXT, title TEXT, summary TEXT, signature TEXT
        );
        CREATE TABLE IF NOT EXISTS structure (paper_id TEXT PRIMARY KEY, json TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
            text, paper_id UNINDEXED, file_hash UNINDEXED, page UNINDEXED, bbox UNINDEXED,
            tokenize='porter unicode61'
        );
        """)
        # Files that were being processed when the program was closed go back to the queue
        # (Batch jobs keep running at Google, nothing to do for them)
        conn.execute("UPDATE files SET status='pending', note='' WHERE status IN ('preparing','processing')")
        _drop_chemistry_ontologies(conn)
    PAPERS_DIR.mkdir(exist_ok=True)
    _migrate_old_pdfs()


def _drop_chemistry_ontologies(conn):
    """Knowledge bases of older versions linked entities to chemistry ontologies (ChEBI, RXNO, ...): remove the
    ontology class nodes, their is_a edges, the stored matches and their tables (once)."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='ontology_lookup'").fetchone():
        return
    conn.execute("DELETE FROM edges WHERE paper_id='ontology'")
    conn.execute("DELETE FROM vectors WHERE kind='node' AND key IN (SELECT id FROM nodes WHERE type='class')")
    conn.execute("DELETE FROM nodes WHERE type='class'")
    for row in conn.execute("SELECT id, props_json FROM nodes WHERE props_json LIKE '%\"ontology\"%'").fetchall():
        props = json.loads(row["props_json"])
        props.pop("ontology", None)
        conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), row["id"]))
    conn.execute("DROP TABLE IF EXISTS ontology_lookup")
    conn.execute("DROP TABLE IF EXISTS ontology_terms")


def _migrate_old_pdfs():
    """Older versions stored PDFs as pdfs/<hash>.pdf; move them to the papers folder under their original name."""
    if not OLD_PDF_DIR.exists():
        return
    with _connect() as conn:
        for pdf in OLD_PDF_DIR.glob("*.pdf"):
            h = pdf.stem
            row = conn.execute("SELECT file_name FROM papers WHERE file_hash=?", (h,)).fetchone()
            target = unique_path(PAPERS_DIR / (row["file_name"] if row else pdf.name))
            shutil.move(str(pdf), target)
            conn.execute("INSERT OR REPLACE INTO files (hash, path, file_name, status, updated) VALUES (?,?,?,?,?)",
                         (h, str(target), target.name, "done" if row else "pending", now()))
    if not any(OLD_PDF_DIR.iterdir()):
        OLD_PDF_DIR.rmdir()


def unique_path(path: Path) -> Path:
    """Append (2), (3), ... if the file name already exists."""
    stem, i = path.stem, 2
    while path.exists():
        path = path.with_name(f"{stem} ({i}){path.suffix}")
        i += 1
    return path


def norm(text: str) -> str:
    """Normalise a name so that "BERT" and "bert " get the same key."""
    return re.sub(r"[^\w]+", " ", (text or "").lower()).strip()


def node_id(kind: str, name: str) -> str:
    return f"{kind}:{norm(name)}"


# ---------- File state ----------

def register_file(file_hash: str, path: Path):
    """Called when scanning the folder: new files become pending; known files get their path updated."""
    with _lock, _connect() as conn:
        row = conn.execute("SELECT status FROM files WHERE hash=?", (file_hash,)).fetchone()
        if row is None:
            done = conn.execute("SELECT 1 FROM papers WHERE file_hash=?", (file_hash,)).fetchone()
            conn.execute("INSERT INTO files (hash, path, file_name, status, updated) VALUES (?,?,?,?,?)",
                         (file_hash, str(path), path.name, "done" if done else "pending", now()))
        else:
            # a processed PDF that was missing is back (possibly in another sub-folder): active again
            status = "done" if row["status"] == "missing" else row["status"]
            conn.execute("UPDATE files SET path=?, file_name=?, status=? WHERE hash=?",
                         (str(path), path.name, status, file_hash))


def forget_missing(existing_hashes: set):
    """PDFs no longer in the papers folder: unprocessed ones are simply no longer listed; processed ones are
    marked "missing" (hidden from search, data kept, so putting the PDF back costs nothing)."""
    with _lock, _connect() as conn:
        for row in conn.execute("SELECT hash, status FROM files").fetchall():
            if row["hash"] in existing_hashes:
                continue
            if row["status"] in ("pending", "error", "ignored"):
                conn.execute("DELETE FROM files WHERE hash=?", (row["hash"],))
            elif row["status"] == "done":
                conn.execute("UPDATE files SET status='missing', note='PDF is no longer in the papers folder' "
                             "WHERE hash=?", (row["hash"],))


def active_paper_ids() -> set:
    """Papers whose PDF is in the papers folder (only these are searched)."""
    with _connect() as conn:
        return {r[0] for r in conn.execute(
            "SELECT p.id FROM papers p JOIN files f ON f.hash = p.file_hash WHERE f.status = 'done'")}


def set_file(file_hash: str, **fields):
    fields["updated"] = now()
    with _lock, _connect() as conn:
        conn.execute(f"UPDATE files SET {', '.join(f'{k}=?' for k in fields)} WHERE hash=?",
                     (*fields.values(), file_hash))


def get_file(file_hash: str):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM files WHERE hash=?", (file_hash,)).fetchone()
    return dict(row) if row else None


def list_files(*statuses):
    with _connect() as conn:
        if statuses:
            rows = conn.execute(f"SELECT * FROM files WHERE status IN ({','.join('?' * len(statuses))}) "
                                "ORDER BY file_name", statuses).fetchall()
        else:
            rows = conn.execute("SELECT * FROM files ORDER BY file_name").fetchall()
    return [dict(r) for r in rows]


def pdf_path(file_hash: str) -> Path:
    f = get_file(file_hash)
    return Path(f["path"]) if f else PAPERS_DIR / f"{file_hash}.pdf"


def add_batch(name, model, hashes):
    with _lock, _connect() as conn:
        conn.execute("INSERT INTO batches VALUES (?,?,?,?,?)", (name, model, json.dumps(hashes), now(), "submitted"))


def open_batches():
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM batches WHERE state='submitted'").fetchall()
    return [{**dict(r), "hashes": json.loads(r["hashes_json"])} for r in rows]


def close_batch(name, state):
    with _lock, _connect() as conn:
        conn.execute("UPDATE batches SET state=? WHERE name=?", (state, name))


# ---------- Writing a paper ----------

def _upsert_node(conn, nid, kind, label, props=None):
    row = conn.execute("SELECT props_json FROM nodes WHERE id=?", (nid,)).fetchone()
    if row is None:
        conn.execute("INSERT INTO nodes VALUES (?,?,?,?)", (nid, kind, label, json.dumps(props or {}, ensure_ascii=False)))
    elif props:
        merged = {**json.loads(row["props_json"]), **props}
        conn.execute("UPDATE nodes SET label=?, props_json=? WHERE id=?",
                     (label, json.dumps(merged, ensure_ascii=False), nid))


def _set_per_paper(conn, nid, key, pid, value):
    """Store "what one paper says about this node" in props[key], e.g. {paper id: summary}.
    Keyed by paper so it can be removed when the paper is removed."""
    props = json.loads(conn.execute("SELECT props_json FROM nodes WHERE id=?", (nid,)).fetchone()["props_json"])
    props.setdefault(key, {})[pid] = value
    conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), nid))


def _edge(conn, src, dst, relation, paper_id):
    if src != dst:
        conn.execute("INSERT OR IGNORE INTO edges VALUES (?,?,?,?)", (src, dst, relation, paper_id))


def update_reference_ranks(pid, meta):
    """Store a paper's result again after its references got citation percentiles, and update the reference nodes."""
    with _lock, _connect() as conn:
        conn.execute("UPDATE papers SET metadata_json=? WHERE id=?", (json.dumps(meta, ensure_ascii=False), pid))
        for ref in meta.get("references") or []:
            if ref.get("title") and ref.get("percentile") is not None:
                rid = node_id("paper", ref["title"])
                if conn.execute("SELECT 1 FROM nodes WHERE id=?", (rid,)).fetchone():
                    _upsert_node(conn, rid, "paper", ref["title"], {
                        "percentile": ref["percentile"], "top_1_percent": ref["top_1_percent"], "fwci": ref.get("fwci")})
    changes["n"] += 1


def with_defaults(meta: dict) -> dict:
    """Results stored by older versions may lack some fields."""
    return {"doi": None, "year": None, "venue": None, "summary": "", "authors": [], "research_field": "",
            "keywords": [], "methods": [], "entities": [], "references": [], "relations": [], "roles": [],
            "citations": {"citation_count": None, "source": None}, **meta}


def _ref_note(ref) -> dict:
    """What the citing paper says about one reference: importance (LLM), in-text citation count and citing
    sentences (C4O) and citation types (CiTO), see citations.py."""
    return {"importance": ref.get("importance", "normal"), "reason": ref.get("reason", ""),
            "in_text": ref.get("in_text"), "contexts": ref.get("contexts") or [], "cito": ref.get("cito") or []}


def update_reference_citations(pid, meta):
    """Store a paper's result again after its in-text citations were counted / typed, and update the notes on
    its reference nodes."""
    with _lock, _connect() as conn:
        conn.execute("UPDATE papers SET metadata_json=? WHERE id=?", (json.dumps(meta, ensure_ascii=False), pid))
        for ref in meta.get("references") or []:
            rid = node_id("paper", ref["title"]) if ref.get("title") else None
            if rid and conn.execute("SELECT 1 FROM nodes WHERE id=?", (rid,)).fetchone():
                _set_per_paper(conn, rid, "ref_notes", pid, _ref_note(ref))
    changes["n"] += 1


def add_paper(meta: dict, file_name: str, file_hash: str, mentions: list) -> str:
    """Write one paper (metadata + LLM extraction) into the knowledge base; returns the paper node id."""
    meta = with_defaults(meta)
    pid = node_id("paper", meta["title"])
    cites = meta["citations"]
    with _lock, _connect() as conn:
        _remove_paper(conn, pid)  # when reprocessing, clear the old data first
        conn.executemany("INSERT INTO mentions VALUES (?,?,?,?)",
                         [(m["ref"], pid, m["quote"], json.dumps(m["loc"])) for m in mentions])
        # 1. papers table: full metadata
        conn.execute(
            "INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (pid, meta["title"], meta["doi"], meta["year"], meta["venue"],
             cites["citation_count"], cites["source"], file_name, file_hash,
             json.dumps(meta, ensure_ascii=False), now()),
        )
        # 2. Paper node (if it already exists as someone's reference, it is "upgraded" to a full node here)
        _upsert_node(conn, pid, "paper", meta["title"], {
            "in_kb": True, "year": meta["year"], "doi": meta["doi"],
            "llm_model": meta.get("llm_model") or UNKNOWN,   # the model that extracted this paper's content
            "citation_count": cites["citation_count"], "summary": meta["summary"],
            "roles": list(dict.fromkeys(r["role"] for r in meta["roles"])),
        })

        # 3. Authors / institutions
        for a in meta["authors"]:
            aid = node_id("author", a["name"])
            _upsert_node(conn, aid, "author", a["name"])
            _edge(conn, aid, pid, "authored", pid)
            if a.get("affiliation"):
                iid = node_id("institution", a["affiliation"])
                _upsert_node(conn, iid, "institution", a["affiliation"])
                _edge(conn, aid, iid, "affiliated_with", pid)

        # 4. Venue, field, keywords
        if meta["venue"]:
            vid = node_id("venue", meta["venue"])
            _upsert_node(conn, vid, "venue", meta["venue"])
            _edge(conn, pid, vid, "published_in", pid)
        if meta["research_field"]:
            fid = node_id("field", meta["research_field"])
            _upsert_node(conn, fid, "field", meta["research_field"])
            _edge(conn, pid, fid, "in_field", pid)
        for kw in meta["keywords"]:
            kid = node_id("keyword", kw)
            _upsert_node(conn, kid, "keyword", kw)
            _edge(conn, pid, kid, "has_keyword", pid)

        # 5. Methods (with methodology summaries) and other entities
        for m in meta["methods"]:
            # results stored by older versions may lack some fields
            m = {"description": "", "emphasis": "used", "key_idea": "", "steps": [], **m}
            mid = node_id("method", m["name"])
            _upsert_node(conn, mid, "method", m["name"], {"description": m["description"]})
            _set_per_paper(conn, mid, "summaries", pid, {
                "paper": meta["title"], "emphasis": m["emphasis"], "key_idea": m["key_idea"], "steps": m["steps"]})
            _edge(conn, pid, mid, "proposes" if m["emphasis"] == "proposed" else "uses_method", pid)
        for e in meta["entities"]:
            eid = node_id(e["type"], e["name"])
            _upsert_node(conn, eid, e["type"], e["name"], {"description": e["description"]})
            _edge(conn, pid, eid, PAPER_EDGE.get(e["type"], "mentions"), pid)

        # 6. References -> "cites" edges (cited papers start as placeholder nodes)
        for ref in meta["references"]:
            if not ref["title"]:
                continue
            rid = node_id("paper", ref["title"])
            if conn.execute("SELECT 1 FROM nodes WHERE id=?", (rid,)).fetchone() is None:
                _upsert_node(conn, rid, "paper", ref["title"],
                             {"in_kb": False, "year": ref["year"], "authors": ref["authors"]})
            if ref.get("citation_count") is not None:  # from OpenAlex / Semantic Scholar
                _upsert_node(conn, rid, "paper", ref["title"], {"ref_citation_count": ref["citation_count"]})
            if ref.get("percentile") is not None:  # rank within its field and year (OpenAlex)
                _upsert_node(conn, rid, "paper", ref["title"], {
                    "percentile": ref["percentile"], "top_1_percent": ref["top_1_percent"], "fwci": ref.get("fwci")})
            _set_per_paper(conn, rid, "ref_notes", pid, _ref_note(ref))
            _edge(conn, pid, rid, "cites", pid)

        # 7. Semantic triples from the LLM (relation types come from a fixed set)
        for r in meta["relations"]:
            s = node_id(r["source_type"], r["source"])
            t = node_id(r["target_type"], r["target"])
            _upsert_node(conn, s, r["source_type"], r["source"])
            _upsert_node(conn, t, r["target_type"], r["target"])
            _edge(conn, s, t, r["relation"], pid)
            if r.get("reference") and s != t:  # the cited work the relation rests on (a node from step 6)
                rid = node_id("paper", r["reference"])
                if conn.execute("SELECT 1 FROM nodes WHERE id=?", (rid,)).fetchone():
                    conn.execute("INSERT OR IGNORE INTO edge_refs VALUES (?,?,?,?,?)", (s, t, r["relation"], pid, rid))
    return pid


def merge_nodes(alias_id: str, canonical_id: str, canonical_label: str):
    """Merge node alias_id into canonical_id (used by canonicalization): edges, evidence sentences,
    graph <-> chunk pointers and methodology summaries all move over."""
    if alias_id == canonical_id:
        return
    with _lock, _connect() as conn:
        alias = conn.execute("SELECT * FROM nodes WHERE id=?", (alias_id,)).fetchone()
        if alias is None:
            return
        canon = conn.execute("SELECT * FROM nodes WHERE id=?", (canonical_id,)).fetchone()
        if canon is None:  # the canonical name is not a node yet: just rename
            conn.execute("UPDATE nodes SET id=?, label=? WHERE id=?", (canonical_id, canonical_label, alias_id))
        else:
            a, c = json.loads(alias["props_json"]), json.loads(canon["props_json"])
            for key in ("summaries", "ref_notes"):
                c.setdefault(key, {}).update(a.get(key, {}))
                if not c[key]:
                    c.pop(key)
            if not c.get("description") and a.get("description"):
                c["description"] = a["description"]
            conn.execute("UPDATE nodes SET label=?, props_json=? WHERE id=?",
                         (canonical_label, json.dumps(c, ensure_ascii=False), canonical_id))
            conn.execute("DELETE FROM nodes WHERE id=?", (alias_id,))
        for col in ("source", "target"):  # edges that become duplicates after merging are dropped
            conn.execute(f"UPDATE OR IGNORE edges SET {col}=? WHERE {col}=?", (canonical_id, alias_id))
            conn.execute(f"DELETE FROM edges WHERE {col}=?", (alias_id,))
        conn.execute("DELETE FROM edges WHERE source=target")
        for col in ("source", "target", "ref_id"):
            conn.execute(f"UPDATE OR IGNORE edge_refs SET {col}=? WHERE {col}=?", (canonical_id, alias_id))
            conn.execute(f"DELETE FROM edge_refs WHERE {col}=?", (alias_id,))
        conn.execute("DELETE FROM edge_refs WHERE source=target")
        # refs in evidence / pointers: the node id itself, or a relation "source|relation|target"
        for table in ("mentions", "links"):
            rows = conn.execute(f"SELECT rowid, ref FROM {table} WHERE ref=? OR ref LIKE ? OR ref LIKE ?",
                                (alias_id, alias_id + "|%", "%|" + alias_id)).fetchall()
            for r in rows:
                parts = [canonical_id if p == alias_id else p for p in r["ref"].split("|")]
                conn.execute(f"UPDATE OR IGNORE {table} SET ref=? WHERE rowid=?", ("|".join(parts), r["rowid"]))
            conn.execute(f"DELETE FROM {table} WHERE ref=? OR ref LIKE ? OR ref LIKE ?",
                         (alias_id, alias_id + "|%", "%|" + alias_id))
        conn.execute("DELETE FROM vectors WHERE kind='node' AND key=?", (alias_id,))
        changes["n"] += 1


def _remove_paper(conn, pid: str):
    conn.execute("DELETE FROM mentions WHERE paper_id=?", (pid,))
    conn.execute("DELETE FROM passages WHERE paper_id=?", (pid,))
    conn.execute("DELETE FROM links WHERE paper_id=?", (pid,))
    conn.execute("DELETE FROM vectors WHERE kind='chunk' AND paper_id=?", (pid,))
    changes["n"] += 1
    conn.execute("DELETE FROM papers WHERE id=?", (pid,))
    conn.execute("DELETE FROM edges WHERE paper_id=?", (pid,))
    conn.execute("DELETE FROM edge_refs WHERE paper_id=?", (pid,))
    conn.execute("DELETE FROM structure WHERE paper_id=?", (pid,))
    try:   # its segment layer (segments.py), labelled again with the new structure
        conn.execute("DELETE FROM segments WHERE paper_id=?", (pid,))
    except sqlite3.OperationalError:
        pass
    # Remove what this paper left on other nodes (reference notes, methodology summaries)
    for row in conn.execute("SELECT id, props_json FROM nodes WHERE props_json LIKE ?", (f"%{pid}%",)).fetchall():
        props = json.loads(row["props_json"])
        for key in ("summaries", "ref_notes"):
            props.get(key, {}).pop(pid, None)
        conn.execute("UPDATE nodes SET props_json=? WHERE id=?", (json.dumps(props, ensure_ascii=False), row["id"]))
    # If other papers still cite it, keep it as a placeholder; otherwise delete it with all orphaned nodes
    conn.execute("UPDATE nodes SET props_json=json_set(props_json,'$.in_kb',json('false')) WHERE id=?", (pid,))
    conn.execute("""DELETE FROM nodes WHERE id NOT IN (SELECT source FROM edges)
                    AND id NOT IN (SELECT target FROM edges) AND id NOT IN (SELECT id FROM papers)""")


def delete_paper(pid: str, status="ignored"):
    """Remove a paper from the knowledge base. The PDF stays in the folder; its state becomes
    ignored (or pending = reprocess)."""
    with _lock, _connect() as conn:
        row = conn.execute("SELECT file_hash FROM papers WHERE id=?", (pid,)).fetchone()
        _remove_paper(conn, pid)
        for table in ("method_atoms", "atoms_done", "paragraph_labels", "content_labels"):   # atomic steps, paragraph labels: made again
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
                conn.execute(f"DELETE FROM {table} WHERE paper_id=?", (pid,))
        if row:
            conn.execute("UPDATE files SET status=?, note='' WHERE hash=?", (status, row["file_hash"]))


# ---------- Paper structure (structure.py) ----------

_structures = {}  # (database, paper id) -> (structure, write counter when read)


def set_structure(pid, struct):
    with _lock, _connect() as conn:
        conn.execute("INSERT OR REPLACE INTO structure VALUES (?,?)", (pid, json.dumps(struct, ensure_ascii=False)))
        try:   # the segment layer refers to section numbers: labelled again for the new structure
            conn.execute("DELETE FROM segments WHERE paper_id=?", (pid,))
        except sqlite3.OperationalError:
            pass
    changes["n"] += 1


def get_structure(pid):
    """A paper's structure (sections, paragraphs, sentences, figures), cached until the next write."""
    key = (DB_PATH, pid)
    hit = _structures.get(key)
    if hit and hit[1] == changes["n"]:
        return hit[0]
    try:
        with _connect() as conn:
            row = conn.execute("SELECT json FROM structure WHERE paper_id=?", (pid,)).fetchone()
    except sqlite3.OperationalError:  # older knowledge base opened read-only (MCP server)
        row = None
    struct = json.loads(row["json"]) if row else None
    if len(_structures) > 40:
        _structures.clear()
    _structures[key] = (struct, changes["n"])
    return struct


def add_positions(chunks):
    """Give paragraphs found by search / graph pointers their position in the paper ("3.2 ... > paragraph 4")."""
    import structure
    for c in chunks:
        pos = structure.position(get_structure(c["paper_id"]), c["page"], [c["bbox"]])
        c["pos"] = pos
    return chunks


def update_mention_positions(pid, positions):
    """positions: [(rowid, loc)] of this paper's mentions."""
    with _lock, _connect() as conn:
        conn.executemany("UPDATE mentions SET loc_json=? WHERE rowid=? AND paper_id=?",
                         [(json.dumps(loc), rowid, pid) for rowid, loc in positions])
    changes["n"] += 1


# ---------- Reading ----------

def list_papers():
    """Papers of the knowledge base, newest first; llm_model: the model that extracted the paper's content
    ("unknown" for papers processed before models were recorded)."""
    with _connect() as conn:
        rows = conn.execute("SELECT id, title, year, venue, citation_count, file_name, added_at, "
                            "json_extract(metadata_json, '$.llm_model') AS llm_model "
                            "FROM papers ORDER BY added_at DESC").fetchall()
    return [{**dict(r), "llm_model": r["llm_model"] or UNKNOWN} for r in rows]


def paper_models() -> dict:
    """{paper id: the model that extracted it}: the provenance of every node and edge, which come from papers."""
    return {p["id"]: p["llm_model"] for p in list_papers()}


def get_paper(pid: str):
    with _connect() as conn:
        row = conn.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()
    if row is None:
        return None
    out = dict(row)
    out["metadata"] = json.loads(out.pop("metadata_json"))
    out["llm_model"] = out["metadata"].get("llm_model") or UNKNOWN   # provenance of the extracted content
    return out


def get_mentions(ref: str):
    """Where a node or relation occurs in the papers (verbatim sentences with positions)."""
    with _connect() as conn:
        rows = conn.execute("""SELECT m.quote, m.loc_json, p.id AS paper_id, p.title, p.file_hash
                               FROM mentions m JOIN papers p ON p.id = m.paper_id
                               WHERE m.ref=? ORDER BY p.added_at""", (ref,)).fetchall()
    return [{"quote": r["quote"], "loc": json.loads(r["loc_json"]), "paper_id": r["paper_id"],
             "title": r["title"], "file_hash": r["file_hash"]} for r in rows]


IMPORTANCE = {"normal": 0, "baseline": 1, "core": 2, "foundational": 3}
EMPHASIS = {"baseline": 0, "used": 1, "core": 2, "proposed": 3}


def _annotate(nodes, edges):
    """Importance values for the UI: a reference's importance / how many papers in the knowledge base
    cite it, and a method's emphasis."""
    cited_by = {}
    notes_of = {n["id"]: n.get("ref_notes") or {} for n in nodes}
    for e in edges:
        if e["relation"] == "cites":
            cited_by[e["target"]] = cited_by.get(e["target"], 0) + 1
            note = notes_of.get(e["target"], {}).get(e["source"]) or {}
            e["in_text"], e["cito"] = note.get("in_text"), note.get("cito") or []
    for n in nodes:
        notes = n.get("ref_notes") or {}
        if notes:
            n["importance"] = max((v["importance"] for v in notes.values()), key=lambda k: IMPORTANCE.get(k, 0))
            n["reasons"] = [v["reason"] for v in notes.values() if v.get("reason")]
        n["kb_citers"] = cited_by.get(n["id"], 0)
        summaries = n.get("summaries") or {}
        if summaries:
            n["emphasis"] = max((v["emphasis"] for v in summaries.values()), key=lambda k: EMPHASIS.get(k, 0))


def get_graph():
    with _connect() as conn:
        nodes = [{"id": r["id"], "type": r["type"], "label": r["label"], **json.loads(r["props_json"])}
                 for r in conn.execute("SELECT * FROM nodes")]
        # The same relation may come from several papers: merge into one edge and keep the source papers
        edges = [{"source": r["source"], "target": r["target"], "relation": r["relation"],
                  "papers": r["papers"].split("|")}
                 for r in conn.execute("SELECT source, target, relation, group_concat(paper_id,'|') AS papers "
                                       "FROM edges GROUP BY source, target, relation")]
        # The cited works each relation rests on, per paper that states it
        refs = {}
        try:
            rows = conn.execute("SELECT * FROM edge_refs").fetchall()
        except sqlite3.OperationalError:  # a knowledge base of an older version opened read-only (MCP server)
            rows = []
        for r in rows:
            refs.setdefault((r["source"], r["target"], r["relation"]), []).append(
                {"paper": r["paper_id"], "reference": r["ref_id"]})
    for e in edges:
        if (e["source"], e["target"], e["relation"]) in refs:
            e["references"] = refs[(e["source"], e["target"], e["relation"])]
    _annotate(nodes, edges)
    # provenance: nodes and edges come from papers (edge "papers", node per-paper props); this maps each paper to the
    # model that extracted it
    return {"nodes": nodes, "edges": edges, "models": paper_models()}
