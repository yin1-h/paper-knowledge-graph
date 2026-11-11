"""Graph + vector hybrid retrieval (GraphRAG).

Two layers, each anchoring the other:
  bottom = knowledge base (KB): the original paragraphs (chunks) of every paper, with a full-text index
           (search.py) and a vector index (embed.py)
  top    = knowledge graph (KG): entities and relations (kb.py), used as a semantic index / structural skeleton
  links table = two-way pointers: graph node or edge <-> the chunks it occurs in (chunk_id)

Retrieval (retrieve):
  1. Entity anchoring: entities whose name occurs in the question + entities whose vector is closest
  2. Subgraph expansion: follow semantic relations 1-2 hops from the anchors ("structured relation paths")
  3. Approaches: the research approaches of the project (segments.py, the literature layer) closest to the
     question, with their descriptions, as an overview for broad questions (they replaced the topic communities
     with LLM summaries, which on a project of a dozen papers were one paper each)
  4. Back to the source: follow the pointers of the subgraph's nodes / edges back to their chunks and fuse
     them with vector search and keyword search (Reciprocal Rank Fusion)
  5. Focus sentence: inside every chunk found, the sentence closest to the question, located in the PDF
"""
import json
import re
import threading
from collections import defaultdict

import embed
import extractor
import kb
import locate
import search

SEMANTIC_TYPES = {"method", "task", "theory", "dataset", "metric", "result", "material", "condition", "concept", "keyword",
                  "field"}
STRUCTURAL = {"authored", "affiliated_with", "published_in", "cites", "in_field", "has_keyword"}  # not followed when expanding
MAX_NAME_LINKS = 40     # at most this many chunks per entity and paper (by name; ranked by relevance at query time)
ANCHOR_MIN_SIMILARITY = 0.6  # BGE query <-> entity similarity needed to anchor an entity by meaning
# Passages less similar to the question than this are dropped (measured with BGE: passages that answer a question
# score about 0.69-0.82, off-topic questions 0.39-0.58), so an off-topic question returns nothing instead of
# unrelated paragraphs
RELEVANCE_MIN = 0.62


# ================= Indexing: called after a paper is added =================

def index_paper(pid: str, on_status=lambda text: None):
    """Compute the chunk vectors of one paper and build the graph <-> chunk pointers."""
    with kb._connect() as conn:
        chunks = [dict(r) for r in conn.execute(
            "SELECT rowid AS id, page, bbox, text FROM passages WHERE paper_id=?", (pid,))]
    if not chunks:
        return
    on_status(f"Computing vectors for {len(chunks)} paragraphs (local model)...")
    embed.save("chunk", [c["id"] for c in chunks], embed.encode([c["text"] for c in chunks]), paper_id=pid)
    _build_links(pid, chunks)
    update_node_vectors()


def _overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def _build_links(pid, chunks):
    by_page = defaultdict(list)
    for c in chunks:
        c["rect"] = json.loads(c["bbox"])
        by_page[int(c["page"])].append(c)
    links = set()
    with kb._connect() as conn:
        # a) verbatim evidence from the LLM (entity or relation) -> the chunk it is in
        for m in conn.execute("SELECT ref, loc_json FROM mentions WHERE paper_id=?", (pid,)):
            loc = json.loads(m["loc_json"])
            rects = loc.get("paragraph") or loc.get("sentence") or []
            best = max(by_page.get(loc["page"], []), default=None,
                       key=lambda c: sum(_overlap(c["rect"], r) for r in rects))
            if best and rects and sum(_overlap(best["rect"], r) for r in rects) > 0:
                links.add((m["ref"], best["id"], "evidence"))
        # b) entities of this paper -> chunks that contain their name
        ids = {r[0] for r in conn.execute("SELECT source FROM edges WHERE paper_id=? UNION "
                                          "SELECT target FROM edges WHERE paper_id=?", (pid, pid))}
        nodes = conn.execute(f"SELECT id, type, label FROM nodes WHERE id IN ({','.join('?' * len(ids))})",
                             list(ids)).fetchall() if ids else []
    for n in nodes:
        if n["type"] not in SEMANTIC_TYPES or len(n["label"]) < 3:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(n["label"]) + r"(?!\w)", re.I)
        hits = [c for c in chunks if pattern.search(c["text"])]
        for c in hits[:MAX_NAME_LINKS]:
            links.add((n["id"], c["id"], "mention"))
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM links WHERE paper_id=?", (pid,))
        conn.executemany("INSERT OR IGNORE INTO links (ref, chunk_id, paper_id, how) VALUES (?,?,?,?)",
                         [(ref, cid, pid, how) for ref, cid, how in links])


def _node_text(n):
    desc = n.get("description") or ""
    return f"{n['label']} ({n['type']}). {desc}".strip()


def update_node_vectors():
    """Compute vectors for entities (and papers in the knowledge base) that have none; drop vectors of
    nodes that no longer exist."""
    graph = kb.get_graph()
    wanted = {n["id"]: n for n in graph["nodes"]
              if n["type"] in SEMANTIC_TYPES or (n["type"] == "paper" and n.get("in_kb"))}
    have = embed.existing_keys("node")
    gone = have - set(wanted)
    if gone:
        embed.delete("node", list(gone))
    todo = [n for nid, n in wanted.items() if nid not in have]
    if todo:
        embed.save("node", [n["id"] for n in todo], embed.encode([_node_text(n) for n in todo]))


STOP = threading.Event()  # set when the user switches project: background indexing stops at the next step


class Stopped(Exception):
    """Background indexing was stopped (it continues the next time the project is opened)."""


def _check_stop():
    if STOP.is_set():
        raise Stopped


def ensure_all(on_status=lambda text: None):
    """On start: fill in missing full-text indexes, vectors and pointers. If the embedding model changed, all vectors
    are rebuilt."""
    embed.ensure_model_version()
    search.ensure_index()
    with kb._connect() as conn:
        papers = [r["id"] for r in conn.execute("SELECT id FROM papers")]
    done = _papers_with_vectors()
    for pid in papers:
        if pid not in done:
            _check_stop()
            index_paper(pid, on_status)
    update_node_vectors()


def _papers_with_vectors():
    with kb._connect() as conn:
        return {r[0] for r in conn.execute("SELECT DISTINCT paper_id FROM vectors WHERE kind='chunk'")}


# ================= Retrieval =================

def node_chunks(ref: str, limit=10):
    """Graph -> source: the chunks a node or edge points to."""
    with kb._connect() as conn:
        ids = [r[0] for r in conn.execute(
            "SELECT chunk_id FROM links WHERE ref=? ORDER BY how='evidence' DESC LIMIT ?", (ref, limit))]
    return _chunks_by_id(ids)


def chunk_refs(chunk_id: int):
    """Source -> graph: the nodes and edges that occur in a chunk."""
    with kb._connect() as conn:
        return [r[0] for r in conn.execute("SELECT ref FROM links WHERE chunk_id=?", (chunk_id,))]


def _chunks_by_id(ids):
    if not ids:
        return []
    with kb._connect() as conn:
        rows = conn.execute(f"""SELECT passages.rowid AS id, passages.text, passages.paper_id, passages.file_hash,
                                       passages.page, passages.bbox, papers.title
                                FROM passages JOIN papers ON papers.id = passages.paper_id
                                WHERE passages.rowid IN ({','.join('?' * len(ids))})""", ids).fetchall()
    by_id = {r["id"]: search._row(r) for r in rows}
    return kb.add_positions([by_id[i] for i in ids if i in by_id])


def _sentences(text: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if len(s.strip()) > 20]


def _add_focus(chunks, query_vec):
    """For every chunk, the sentence closest to the question, and where it is in the PDF."""
    per_chunk = [_sentences(c["text"]) or [c["text"]] for c in chunks]
    flat = [s for sents in per_chunk for s in sents]
    if not flat:
        return
    sims = embed.encode(flat) @ query_vec
    i = 0
    for c, sents in zip(chunks, per_chunk):
        best = max(range(len(sents)), key=lambda k: sims[i + k])
        c["focus"] = sents[best]
        c["focus_rects"] = []
        try:
            path = kb.pdf_path(c["file_hash"])
            loc = locate.index_for(path).locate(sents[best], c["page"] + 1, only_hint=True)
            if loc:
                c["focus_rects"] = loc["sentence"]
        except Exception:
            pass  # the PDF may have been moved; the paragraph highlight still works
        i += len(sents)


def retrieve(question: str, k_chunks=10) -> dict:
    qv = embed.encode_query(question)
    graph = kb.get_graph()
    nodes = {n["id"]: n for n in graph["nodes"]}
    adjacency = defaultdict(list)
    for e in graph["edges"]:
        if e["relation"] not in STRUCTURAL:
            adjacency[e["source"]].append(e)
            adjacency[e["target"]].append(e)

    # 1. Entity anchoring: names that occur in the question + entities closest in meaning
    anchors = {}
    q_low = question.lower()
    for n in graph["nodes"]:
        if n["type"] in SEMANTIC_TYPES and len(n["label"]) >= 3 and \
                re.search(r"(?<!\w)" + re.escape(n["label"].lower()) + r"(?!\w)", q_low):
            anchors[n["id"]] = {"score": 1.0, "how": "name match"}
    for key, score in embed.nearest("node", qv, k=8, min_score=ANCHOR_MIN_SIMILARITY):
        if key in nodes and key not in anchors and len(anchors) < 8:
            anchors[key] = {"score": score, "how": f"similar meaning {score:.2f}"}

    # 2. Subgraph expansion: 2 hops of semantic relations from the anchors
    sub_edges, frontier, seen = [], list(anchors), set(anchors)
    for hop in range(2):
        nxt = []
        for nid in frontier:
            for e in adjacency[nid]:
                key = (e["source"], e["relation"], e["target"])
                if key not in {(x["source"], x["relation"], x["target"]) for x in sub_edges}:
                    sub_edges.append({**e, "hop": hop + 1})
                other = e["target"] if e["source"] == nid else e["source"]
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        frontier = nxt
        if len(sub_edges) > 40:
            break
    sub_edges = sorted(sub_edges, key=lambda e: e["hop"])[:40]

    # 3. Approaches of the project closest to the question (an overview for broad questions)
    comms = []
    try:
        import segments
        approaches = segments.approaches()
        if approaches:
            vecs = embed.encode([f"{a['name']}: {a['description']}" for a in approaches])
            sims = vecs @ qv
            comms = [{"id": i, "title": approaches[i]["name"], "summary": approaches[i]["description"]}
                     for i in sims.argsort()[::-1][:2] if sims[i] >= 0.5]
    except Exception:   # no literature layer yet
        comms = []

    # 4. Back to the source + Reciprocal Rank Fusion
    graph_score = defaultdict(float)
    with kb._connect() as conn:
        def follow(ref, weight):
            for r in conn.execute("SELECT chunk_id, how FROM links WHERE ref=?", (ref,)):
                graph_score[r["chunk_id"]] += weight * (1.5 if r["how"] == "evidence" else 1.0)
        for nid, a in anchors.items():
            follow(nid, a["score"])
        for e in sub_edges:
            follow(f"{e['source']}|{e['relation']}|{e['target']}", 0.8 / e["hop"])
    # The graph decides the scope (chunks about the anchored entities); inside that scope, rank by the rest of
    # the question with the entity names removed ("limitations of ARplorer" -> "limitations of").
    # Anchors such as a paper's own method occur in many chunks, so counting pointers alone ranks badly.
    aspect = question
    for nid, a in anchors.items():
        if a["how"] == "name match":
            aspect = re.sub(re.escape(nodes[nid]["label"]), " ", aspect, flags=re.I)
    aspect_vec = embed.encode_query(aspect) if aspect.strip(" ?.,") and aspect != question else qv
    sim = embed.scores("chunk", aspect_vec)
    ranked = {
        "graph": sorted(graph_score, key=lambda c: (sim.get(str(c), 0), graph_score[c]), reverse=True)[:20],
        "vector": [int(k) for k, _ in embed.nearest("chunk", qv, k=20)],
        "keyword": [r["id"] for r in search.search(question, limit=20)],
    }
    fused, via = defaultdict(float), defaultdict(list)
    for name, ids in ranked.items():
        for rank, cid in enumerate(ids):
            fused[cid] += 1 / (60 + rank)
            via[cid].append(name)
    # only papers whose PDF is still in the papers folder
    active = kb.active_paper_ids()
    with kb._connect() as conn:
        paper_of = dict(conn.execute("SELECT rowid, paper_id FROM passages").fetchall())
    full_sim = embed.scores("chunk", qv)
    ranked_ids = [c for c in sorted(fused, key=fused.get, reverse=True)
                  if paper_of.get(c) in active and full_sim.get(str(c), 0) >= RELEVANCE_MIN]
    chunks = _chunks_by_id(ranked_ids[:k_chunks])
    for c in chunks:
        c["via"] = via[c["id"]]
        c["score"] = round(fused[c["id"]] * 60, 3)  # 1.0 ~ top of one list, 3.0 ~ top of all three
        c["similarity"] = round(full_sim.get(str(c["id"]), 0), 3)
    _add_focus(chunks, qv)

    label = lambda nid: nodes[nid]["label"] if nid in nodes else nid
    return {
        "anchors": [{"id": nid, "label": label(nid), "type": nodes[nid]["type"], "how": a["how"]}
                    for nid, a in anchors.items() if nid in nodes],
        "paths": [{"source": label(e["source"]), "relation": e["relation"], "target": label(e["target"]),
                   "source_id": e["source"], "target_id": e["target"]} for e in sub_edges],
        "subgraph": sorted(seen & set(nodes)),
        "communities": comms,   # approaches of the project (key kept for the UI and agent.py)
        "chunks": chunks,
        "best_similarity": round(max((v for k, v in full_sim.items() if paper_of.get(int(k)) in active), default=0), 3),
    }
