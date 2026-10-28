"""Local embeddings: turn text into vectors so passages can be found by meaning, not only by keywords.

Model: BAAI/bge-base-en-v1.5 (English; questions and papers are in English).
Runs on the CPU through fastembed (ONNX): no GPU, no cost, no network after the first download
(about 0.2 GB, cached in the models folder).
Vectors live in the knowledge base's vectors table; searching loads them all into memory and takes a dot
product, which is only tens of milliseconds even for tens of thousands of passages.
"""
import threading
from pathlib import Path

import numpy as np

import kb

MODEL_NAME = "BAAI/bge-base-en-v1.5"
DIM = 768
CACHE_DIR = Path("models")  # relative to the exe / project folder
_model = None
_load_lock = threading.Lock()   # only used while loading the model the first time
_run_lock = threading.Lock()    # ONNX uses all CPU cores, so encode one batch at a time
status = {"text": ""}  # shown in the UI, e.g. "Downloading the local embedding model..."

_cache = {"version": None, "data": {}}  # in-memory vector matrices per kind; reloaded when the knowledge base changes
_cache_lock = threading.Lock()


def model():
    global _model
    with _load_lock:
        if _model is None:
            from fastembed import TextEmbedding
            CACHE_DIR.mkdir(exist_ok=True)
            try:  # already downloaded: load locally without network access
                _model = TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR), local_files_only=True)
            except Exception:
                status["text"] = "First use: downloading the local embedding model (about 0.2 GB, only once)..."
                _model = TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))
            status["text"] = ""
    return _model


def _normalise(vecs):
    vecs = np.array(vecs, dtype=np.float32)
    return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)


def encode(texts: list) -> np.ndarray:
    """Normalised vectors (float32) for passages / names, so a dot product is the cosine similarity."""
    if not texts:
        return np.zeros((0, DIM), dtype=np.float32)
    m = model()
    vecs = []
    for i in range(0, len(texts), 16):  # small steps, so a search question does not wait for a whole paper
        with _run_lock:
            vecs += list(m.embed(texts[i:i + 16], batch_size=16))
    return _normalise(vecs)


def encode_query(text: str) -> np.ndarray:
    """Vector for a search question (BGE adds its retrieval instruction to queries)."""
    m = model()
    with _run_lock:
        return _normalise(list(m.query_embed([text])))[0]


# ---------- Storage ----------
# vectors table: kind = chunk / node / community, key = chunk rowid / node id / community id

def save(kind: str, keys: list, vecs: np.ndarray, paper_id=""):
    with kb._lock, kb._connect() as conn:
        conn.executemany("INSERT OR REPLACE INTO vectors (kind, key, paper_id, vec) VALUES (?,?,?,?)",
                         [(kind, str(k), paper_id, v.tobytes()) for k, v in zip(keys, vecs)])
    _invalidate()


def delete(kind: str, keys=None, paper_id=None):
    with kb._lock, kb._connect() as conn:
        if paper_id is not None:
            conn.execute("DELETE FROM vectors WHERE kind=? AND paper_id=?", (kind, paper_id))
        elif keys is None:
            conn.execute("DELETE FROM vectors WHERE kind=?", (kind,))
        else:
            conn.executemany("DELETE FROM vectors WHERE kind=? AND key=?", [(kind, str(k)) for k in keys])
    _invalidate()


def existing_keys(kind: str) -> set:
    with kb._connect() as conn:
        return {r["key"] for r in conn.execute("SELECT key FROM vectors WHERE kind=?", (kind,))}


def ensure_model_version():
    """If the stored vectors were made with another embedding model, delete them so they are rebuilt."""
    with kb._lock, kb._connect() as conn:
        row = conn.execute("SELECT paper_id FROM vectors WHERE kind='meta' AND key='model'").fetchone()
        if row is None or row["paper_id"] != MODEL_NAME:
            conn.execute("DELETE FROM vectors")
            conn.execute("INSERT INTO vectors (kind, key, paper_id, vec) VALUES ('meta', 'model', ?, x'')",
                         (MODEL_NAME,))
    _invalidate()


def _invalidate():
    kb.changes["n"] += 1


def _load(kind):
    with _cache_lock:
        if _cache["version"] != kb.changes["n"]:
            with kb._connect() as conn:
                rows = conn.execute("SELECT kind, key, vec FROM vectors WHERE kind != 'meta'").fetchall()
            by_kind = {}
            for r in rows:
                by_kind.setdefault(r["kind"], ([], []))
                by_kind[r["kind"]][0].append(r["key"])
                by_kind[r["kind"]][1].append(np.frombuffer(r["vec"], dtype=np.float32))
            _cache["data"] = {k: (ids, np.vstack(vs)) for k, (ids, vs) in by_kind.items()}
            _cache["version"] = kb.changes["n"]
        return _cache["data"].get(kind, ([], np.zeros((0, DIM), dtype=np.float32)))


def scores(kind: str, query_vec: np.ndarray) -> dict:
    """Similarity of every stored vector of this kind to the query: {key: similarity}."""
    ids, matrix = _load(kind)
    return dict(zip(ids, (matrix @ query_vec).tolist())) if ids else {}


def nearest(kind: str, query_vec: np.ndarray, k=10, min_score=0.0):
    """[(key, similarity)], most similar first."""
    ids, matrix = _load(kind)
    if not ids:
        return []
    sims = matrix @ query_vec
    top = np.argsort(-sims)[:k]
    return [(ids[i], float(sims[i])) for i in top if sims[i] >= min_score]
