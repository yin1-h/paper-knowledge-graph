"""Processing pipeline: scan the papers folder -> look up metadata (no LLM) -> LLM extraction (Batch or now)
-> canonicalize entities -> locate source sentences -> write to the knowledge base -> align entities to
ontologies (once per run, ontology.py)."""
import hashlib
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import canon
import embed
import extractor
import graphrag
import kb
import llm_local
import metadata
import ontology
import search
from locate import locate_mentions

# How many papers to process at the same time in "now" mode (the free tier limits requests per minute)
EXECUTOR = ThreadPoolExecutor(max_workers=2)
BATCH_POLL_SECONDS = 60
notice = {"text": ""}           # message shown in the UI, e.g. "Batch not available, switched to now"
index_status = {"text": ""}     # progress of indexing / community summaries
_canon_lock = threading.Lock()
_canon_pending = False          # papers were added without merging synonyms yet (done once at the end of a run)
_reuse_lock = threading.Lock()
_opening = threading.Event()    # set while a newly opened project is scanned and reuses earlier results
recent_merges = []              # recently merged synonyms, shown in the UI
_community_lock = threading.Lock()
started = {}                    # file hash -> start time (to show elapsed seconds)
_select_lock = threading.Lock()
_hash_cache = {}                # (path, mtime, size) -> hash, so large files are not re-read on every scan


# ---------- Scanning the folder ----------

def file_hash(path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _hash_cache:
        _hash_cache[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _hash_cache[key]


def scan():
    hashes = set()
    for path in sorted(kb.PAPERS_DIR.rglob("*.pdf")):
        h = file_hash(path)
        hashes.add(h)
        kb.register_file(h, path)
    kb.forget_missing(hashes)


def busy() -> str:
    """Why the current project cannot be switched right now ("" if it can). Processing runs against the
    current project's database, so switching in the middle would mix projects."""
    if not kb.DB_PATH:
        return ""
    if kb.list_files("preparing", "processing"):
        return "Papers are being processed"
    if _opening.is_set():
        return "The project is being opened"
    if _reuse_lock.locked():
        return "Papers processed in another project are being copied"
    if _canon_lock.locked():
        return "Synonyms are being merged"
    if _community_lock.locked():
        return INDEXING
    return ""


INDEXING = "The knowledge base is being indexed"


def _check_idle(action):
    reason = busy()
    if reason == INDEXING:  # background indexing only: stop it (it continues next time this project is opened)
        graphrag.STOP.set()
        try:
            if _community_lock.acquire(timeout=120):  # a running LLM request is allowed to finish
                _community_lock.release()
        finally:
            graphrag.STOP.clear()
        reason = busy()
    if reason:
        raise RuntimeError(f"{reason}; wait until it is finished, then {action}")


def switch_project(name: str):
    import projects
    _check_idle("switch")
    project = projects.open_project(name)
    _reset()
    return project


def create_project(name: str, folder: str):
    import projects
    _check_idle("create the project")
    project = projects.create(name, folder)
    _reset()
    return project


def _reset(reuse_metas=None):
    """Forget the state of the previous project, then in the background: reuse papers that were already
    processed elsewhere, and index the project."""
    notice["text"] = ""
    started.clear()
    recent_merges.clear()

    def work():
        try:
            scan()
            reuse(reuse_metas)
        finally:
            _opening.clear()
        ensure_index()
    _opening.set()
    threading.Thread(target=work, daemon=True).start()


# ---------- Reusing papers processed in another project ----------

def _done_metas_in(db_path, hashes) -> dict:
    """{file hash: stored extraction result} for papers of another knowledge base."""
    import sqlite3
    out = {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for h in hashes:
            row = conn.execute("SELECT metadata_json FROM papers WHERE file_hash=?", (h,)).fetchone()
            if row and _current_format(json.loads(row[0])):
                out[h] = json.loads(row[0])
        conn.close()
    except Exception:
        traceback.print_exc()
    return out


def _current_format(meta) -> bool:
    """Results of early versions lack the methodology fields; such papers are read again instead of reused."""
    methods = meta.get("methods") or []
    return all("key_idea" in m and "steps" in m for m in methods)


def reuse(metas=None):
    """Pending PDFs of the current project that were already processed in another project (same file) get
    that extraction result copied instead of being sent to the LLM again. Paragraphs, vectors and pointers are
    rebuilt locally. `metas` ({hash: result}) is given when papers are moved between projects."""
    import projects
    global _canon_pending
    with _reuse_lock:
        pending = {f["hash"]: f for f in kb.list_files("pending", "error")}
        found = {h: m for h, m in (metas or {}).items() if h in pending and _current_format(m)}
        for db in projects.other_dbs():
            missing = [h for h in pending if h not in found]
            if not missing:
                break
            found.update(_done_metas_in(db, missing))
        for i, (h, meta) in enumerate(found.items(), 1):
            index_status["text"] = f"Reusing papers already processed in another project ({i}/{len(found)}, no LLM)..."
            kb.set_file(h, status="processing", note="Reusing the result from another project (no LLM)...")
            try:
                ingest(h, meta)
                _canon_pending = True
            except Exception as e:
                traceback.print_exc()
                _fail(h, e)
        index_status["text"] = ""
    if found:
        finish_when_idle()


# ---------- Moving files / folders into a new project ----------

def move_to_new_project(name: str, items: list, parent: str = ""):
    """Move the given files / folders (paths relative to the current project folder) into a new project folder
    <parent>/<name> and open that project. Papers already processed are carried over without the LLM."""
    import shutil
    import projects
    _check_idle("move papers")
    if not items:
        raise ValueError("Select files or folders first")
    root = kb.PAPERS_DIR.resolve()
    parent_dir = Path(parent.strip().strip('"')).expanduser() if parent.strip() else projects.DEFAULT_PARENT
    target = projects.check_new(name, parent_dir / name.strip())
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"The folder {target} already exists and is not empty")
    sources = []
    for item in items:
        src = (root / item).resolve()
        if root not in src.parents or not src.exists():
            raise ValueError(f"Not inside the current project: {item}")
        sources.append(src)
    # Do not move both a folder and something inside it
    sources = [s for s in sources if not any(o in s.parents for o in sources)]

    # 1. Remember what is already processed, then remove these papers from the current project
    moving = [f for f in kb.list_files()
              if any(Path(f["path"]).resolve() == s or s in Path(f["path"]).resolve().parents for s in sources)]
    metas = {}
    for f in moving:
        with kb._connect() as conn:
            row = conn.execute("SELECT id, metadata_json FROM papers WHERE file_hash=?", (f["hash"],)).fetchone()
        if row:
            metas[f["hash"]] = json.loads(row["metadata_json"])
            kb.delete_paper(row["id"])
    with kb._lock, kb._connect() as conn:
        conn.executemany("DELETE FROM files WHERE hash=?", [(f["hash"],) for f in moving])
    kb.changes["n"] += 1

    # 2. Move the files / folders
    target.mkdir(parents=True, exist_ok=True)
    for src in sources:
        shutil.move(str(src), str(kb.unique_path(target / src.name)))

    # 3. Rebuild the old project's graph-wide data, then open the new project and carry the results over
    try:
        graphrag.update_node_vectors()
        graphrag.refresh_communities()
    except Exception:
        traceback.print_exc()
    project = projects.create(name.strip(), target)
    _reset(reuse_metas=metas)
    return {**project, "moved": len(sources), "papers": len(moving), "reused": len(metas)}


def tree() -> list:
    """Every PDF in the papers folder (including sub-folders) with the stages it has completed:
      metadata  looked up in OpenAlex / Semantic Scholar (found or not)
      kg        LLM extraction written to the knowledge graph (number of graph facts)
      kb        parsed into paragraphs with a full-text index (number of paragraphs)
      vectors   paragraph vectors computed (number)
      links     graph <-> paragraph pointers built (number)
    """
    root = kb.PAPERS_DIR.resolve()
    with kb._connect() as conn:
        pid_by_hash = {r["file_hash"]: r["id"] for r in conn.execute("SELECT id, file_hash FROM papers")}
        counts = {}
        for name, sql in (("kg", "SELECT paper_id, COUNT(*) FROM edges GROUP BY paper_id"),
                          ("kb", "SELECT paper_id, COUNT(*) FROM passages GROUP BY paper_id"),
                          ("vectors", "SELECT paper_id, COUNT(*) FROM vectors WHERE kind='chunk' GROUP BY paper_id"),
                          ("links", "SELECT paper_id, COUNT(*) FROM links GROUP BY paper_id")):
            counts[name] = {r[0]: r[1] for r in conn.execute(sql)}
    out = []
    for f in kb.list_files():
        try:
            rel = Path(f["path"]).resolve().relative_to(root).as_posix()
        except ValueError:
            continue  # not inside the papers folder
        meta = json.loads(f["meta_json"]) if f["meta_json"] else None
        pid = pid_by_hash.get(f["hash"])
        out.append({
            "path": rel, "hash": f["hash"], "status": f["status"], "note": f["note"] or "", "paper_id": pid,
            "elapsed": round(time.time() - started[f["hash"]]) if f["hash"] in started else None,
            "stages": {
                "metadata": None if meta is None and not pid else (meta or {}).get("found", True),
                **{k: counts[k].get(pid, 0) if pid else 0 for k in ("kg", "kb", "vectors", "links")},
            },
        })
    return out


def status() -> dict:
    files = kb.list_files()
    counts = {}
    for f in files:
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    active = [{"hash": f["hash"], "file_name": f["file_name"], "status": f["status"], "note": f["note"] or "",
               "elapsed": round(time.time() - started[f["hash"]]) if f["hash"] in started else None}
              for f in files if f["status"] != "done"]
    return {"counts": counts, "files": active, "notice": notice["text"],
            "index": index_status["text"] or embed.status["text"] or llm_local.status["text"],
            "folder": str(kb.PAPERS_DIR.resolve()), "llm_ready": extractor.configured(),
            "batches": len(kb.open_batches())}


# ---------- Update ----------

def update(mode: str, hashes=None) -> int:
    """Process pending / failed PDFs: all of them, or only those in `hashes` (selected in the UI).
    mode = "batch" (half price, up to 24 h) or "now". Returns the number of papers."""
    scan()
    with _select_lock:  # so a double click does not submit the same paper twice
        files = kb.list_files("pending", "error")
        if hashes is not None:  # selected in the UI: papers removed from the knowledge base can come back
            wanted = set(hashes)
            files = [f for f in kb.list_files("pending", "error", "ignored") if f["hash"] in wanted]
        for f in files:
            kb.set_file(f["hash"], status="preparing", note="Looking up metadata...")
    if files:
        notice["text"] = ""
        threading.Thread(target=_run_update, args=([f["hash"] for f in files], mode), daemon=True).start()
    return len(files)


def _prepare(h):
    """Look up metadata (OpenAlex / Semantic Scholar) and store it; Batch results need it later."""
    started[h] = time.time()
    try:
        api = metadata.lookup(kb.pdf_path(h))
    except Exception as e:  # network problems etc.: continue without metadata, the LLM fills in title and references
        traceback.print_exc()
        api = {"found": False, "title": kb.pdf_path(h).stem, "authors": [], "year": "", "venue": "", "doi": "",
               "arxiv_id": "", "abstract": "", "references": [],
               "citations": {"citation_count": None, "influential_citation_count": None,
                             "source": "not found", "url": None},
               "meta_source": f"lookup failed ({type(e).__name__})"}
    kb.set_file(h, meta_json=json.dumps(api, ensure_ascii=False))
    return api


def _needs(api):
    return {"need_refs": not api["references"], "need_title": not api["found"]}


def _run_update(hashes, mode):
    apis = dict(zip(hashes, ThreadPoolExecutor(max_workers=4).map(_prepare, hashes)))
    if mode == "batch":
        if not extractor.batch_supported():
            notice["text"] = "Batch is only available when KG_MODEL is a Gemini model; switched to processing now."
        else:
            try:
                for h in hashes:
                    kb.set_file(h, status="preparing", note="Uploading to Batch...")
                items = [{"path": kb.pdf_path(h), **_needs(apis[h])} for h in hashes]
                name = extractor.submit_gemini_batch(items)
                kb.add_batch(name, extractor.model(), hashes)
                for h in hashes:
                    kb.set_file(h, status="batch", batch=name, note="Submitted to Batch; Google finishes within 24 h")
                    started.pop(h, None)
                return
            except extractor.BatchUnavailable:
                notice["text"] = ("This API key cannot use Batch (the free tier does not include it; enable billing "
                                  "in AI Studio). Switched to processing now.")
            except Exception as e:
                traceback.print_exc()
                notice["text"] = f"Submitting the Batch failed ({type(e).__name__}: {e}); switched to processing now."
    for h in hashes:
        kb.set_file(h, status="processing", note="Queued...")
        EXECUTOR.submit(_process_now, h, apis[h])


def _process_now(h, api):
    """Read one paper and write it to the knowledge base right away. Synonyms are merged once for the whole
    run when every paper is done (finish_when_idle), not after each paper: that saves about one LLM request
    and up to a minute per paper."""
    global _canon_pending
    started[h] = time.time()
    try:
        data = kb.pdf_path(h).read_bytes()
        llm = extractor.extract_paper(data, **_needs(api), on_status=lambda text: kb.set_file(h, note=text))
        ingest(h, combine(api, llm))
        _canon_pending = True
    except Exception as e:
        traceback.print_exc()
        _fail(h, e)
    finish_when_idle()


def _fail(h, e):
    msg = str(e)
    if "API key not valid" in msg or "authentication" in msg.lower():
        msg = "Invalid API key: open the .env file in the program folder, check the key, then restart the program"
    kb.set_file(h, status="error", note=msg[:300])
    started.pop(h, None)


# ---------- Batch results ----------

def poll_batches():
    """Check submitted Batch jobs; when one is done, write its results. Runs on start and every minute."""
    for b in kb.open_batches():
        try:
            state, results = extractor.poll_gemini_batch(b["name"])
        except Exception:
            traceback.print_exc()
            continue  # network problem, try again next time
        if state == "JOB_STATE_SUCCEEDED":
            # Parse the whole batch first, canonicalize all of it together (one LLM request), then build the graph
            ready = []
            for h, res in zip(b["hashes"], results):
                try:
                    if isinstance(res, Exception):
                        raise res
                    api = json.loads(kb.get_file(h)["meta_json"])
                    ready.append((h, combine(api, extractor.gemini_response_to_dict(res, **_needs(api)))))
                except Exception as e:
                    traceback.print_exc()
                    _fail(h, e)
            with _canon_lock:
                for h, _ in ready:
                    kb.set_file(h, note=f"Canonicalizing entities (all {len(ready)} papers of the batch together)...")
                try:
                    _record_merges(canon.canonicalize([m for _, m in ready], log=_log))
                except Exception:
                    traceback.print_exc()
                for h, meta in ready:
                    try:
                        ingest(h, meta)
                    except Exception as e:
                        traceback.print_exc()
                        _fail(h, e)
            kb.close_batch(b["name"], state)
            finish_when_idle()
        elif state in ("JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"):
            for h in b["hashes"]:
                _fail(h, RuntimeError(f"The Batch did not finish ({state}); click Update again"))
            kb.close_batch(b["name"], state)


def start_batch_poller():
    def loop():
        while True:
            try:
                if kb.DB_PATH:  # only the open project's batches are checked
                    poll_batches()
            except Exception:
                traceback.print_exc()
            time.sleep(BATCH_POLL_SECONDS)
    threading.Thread(target=loop, daemon=True).start()


# ---------- Combining and writing ----------

def _similar(a, b):
    """Whether two reference titles are the same paper. The LLM sometimes returns a whole citation
    (authors + title + journal), so containment also counts."""
    a, b = metadata.norm_title(a), metadata.norm_title(b)
    if a == b or SequenceMatcher(None, a, b).ratio() > 0.9:
        return True
    shorter, longer = sorted((a, b), key=len)
    return len(shorter) >= 20 and shorter in longer


def combine(api: dict, llm: dict) -> dict:
    """Metadata comes from the databases (api), content from the LLM; the reference list comes from the
    databases, with the importance judged by the LLM."""
    meta = {k: api[k] for k in ("title", "authors", "year", "venue", "doi", "arxiv_id", "abstract",
                                "citations", "meta_source")}
    if not api["found"] and llm.get("title"):
        meta["title"] = llm["title"]
    for k in ("summary", "research_field", "problem", "keywords", "methods", "entities", "contributions",
              "key_findings", "limitations", "relations", "entity_mentions"):
        meta[k] = llm[k]

    refs = [dict(r) for r in api["references"]] or \
        [{**r, "citation_count": None} for r in llm.get("references", [])]
    for key in llm["key_references"]:
        match = next((r for r in refs if _similar(r["title"], key["title"])), None)
        if match is None:  # not in the database list (title written differently etc.): add it
            match = {"title": key["title"], "authors": "", "year": "", "citation_count": None}
            refs.append(match)
        match["importance"], match["reason"] = key["importance"], key["reason"]
    for r in refs:
        r.setdefault("importance", "normal")
        r.setdefault("reason", "")
    meta["references"] = refs
    return meta


def ingest(h, meta: dict):
    """meta: metadata and LLM content already combined and canonicalized."""
    meta = kb.with_defaults(meta)
    f = kb.get_file(h)
    kb.set_file(h, note="Locating source sentences in the PDF...")
    mentions = locate_mentions(f["path"], meta, kb.node_id)
    pid = kb.add_paper(meta, f["file_name"], h, mentions)
    search.index_paper(pid, h, f["path"])  # bottom layer: paragraphs + full-text index
    graphrag.index_paper(pid, on_status=lambda text: kb.set_file(h, note=text))  # chunk vectors + graph<->chunk pointers
    kb.set_file(h, status="done", note="")
    started.pop(h, None)


def _log(text):
    notice["text"] = text


def _record_merges(merges):
    recent_merges[:0] = merges
    del recent_merges[200:]


def _merge_synonyms():
    """Canonicalize all entities in the knowledge base (1-2 LLM requests), then update entity vectors."""
    with _canon_lock:
        index_status["text"] = "Merging synonyms across all papers (1-2 LLM requests)..."
        try:
            merges = canon.merge_existing(log=_log)
            _record_merges(merges)
            graphrag.update_node_vectors()
        finally:
            index_status["text"] = ""
    return merges


def canonicalize_all():
    """"Merge synonyms" button."""
    global _canon_pending
    merges = _merge_synonyms()
    _canon_pending = False
    finish_when_idle()
    return merges


def finish_when_idle():
    """When no paper is being processed any more: merge synonyms once for all papers added in this run,
    then update the topic communities (communities whose members did not change are not rewritten)."""
    global _canon_pending
    if kb.list_files("preparing", "processing"):
        return
    if not _community_lock.acquire(blocking=False):
        return
    try:
        if _canon_pending:
            _canon_pending = False
            try:
                _merge_synonyms()
            except Exception:
                traceback.print_exc()
        link_ontologies()
        graphrag.refresh_communities(on_status=lambda text: index_status.update(text=text))
    except graphrag.Stopped:
        pass
    except Exception:
        traceback.print_exc()
    finally:
        index_status["text"] = ""
        _community_lock.release()


def backfill_percentiles():
    """Papers processed before percentiles were stored: look up the field / year percentile of their references
    (OpenAlex, by DOI; no LLM) and update the stored result and the reference nodes."""
    for p in kb.list_papers():
        paper = kb.get_paper(p["id"])
        meta = paper["metadata"]
        refs = meta.get("references") or []
        if not any(r.get("doi") and "percentile" not in r for r in refs):
            continue
        if graphrag.STOP.is_set():
            return
        index_status["text"] = f"Looking up citation percentiles of references: {meta.get('title', '')[:60]}"
        if not metadata.add_percentiles(refs):
            return  # OpenAlex not available now; try again next start
        kb.update_reference_ranks(p["id"], meta)


def link_ontologies():
    """Align entities to ontology terms (only entities not looked up yet need the network; at most one LLM
    request for uncertain matches), rebuild the ontology layer of the graph and give new class nodes vectors."""
    try:
        counts = ontology.link_all(on_status=lambda text: index_status.update(text=text), stop=graphrag.STOP.is_set)
        if counts:
            graphrag.update_node_vectors()
            print("Ontology alignment:", counts)
    except Exception:
        traceback.print_exc()


def ensure_index():
    """Runs in the background on start: build missing chunk vectors, pointers, ontology links and topic
    communities."""
    with _community_lock:
        try:
            backfill_percentiles()
        except Exception:
            traceback.print_exc()
        link_ontologies()
        try:
            graphrag.ensure_all(on_status=lambda text: index_status.update(text=text))
        except graphrag.Stopped:
            pass
        except Exception:
            traceback.print_exc()
        finally:
            index_status["text"] = ""


def reprocess(pid: str):
    """Remove a paper from the knowledge base and let the LLM read it again right away (e.g. after a schema
    change)."""
    paper = kb.get_paper(pid)
    if paper is None:
        raise ValueError("Paper not found")
    kb.delete_paper(pid, status="pending")
    update("now", [paper["file_hash"]])
