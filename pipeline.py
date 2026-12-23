"""Processing pipeline: scan the papers folder -> look up metadata (no LLM) -> LLM extraction (Batch or now)
-> canonicalize entities -> locate source sentences -> count and type in-text citations (citations.py) -> write
to the knowledge base."""
import hashlib
import json
import os
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import background
import canon
import citations
import embed
import extractor
import graphrag
import grobid
import kb
import llm_local
import checks
import evidence_check
import metadata
import search
import paragraphs
import segments
import structure
from locate import locate_mentions, mention_type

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
_quota_pause = {"until": 0.0}   # the LLM quota is used up: queued papers wait (pending) until this time
WAITING_NOTE = "Waiting: the LLM quota is used up for today; processed automatically when it is available again"
QUOTA_TEXT = re.compile(r"quota|rate.?limit|limit (exceeded|reached)|too many requests|messages? / ?1 ?day", re.I)
AUTO_CHECK_S = 600              # how often waiting papers and new Zotero PDFs are checked (AUTO_PROCESS)
QUOTA_RETRY_S = 3600            # after a quota error, the next try at the earliest
_select_lock = threading.Lock()
_hash_cache = {}                # (path, mtime, size) -> hash, so large files are not re-read on every scan


# ---------- Scanning the folder ----------

def file_hash(path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key not in _hash_cache:
        _hash_cache[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _hash_cache[key]


# Processed PDFs that sit in the project folder itself (or in downloaded/) are moved into the folder of their main
# role; PDFs the user put into other sub-folders stay where they are. SORT_BY_ROLE=off in .env turns this off.
ROLE_FOLDERS = {"problem": "Problem", "theory": "Theory", "method": "Method", "benchmark": "Benchmark",
                "review": "Review"}
_sort_lock = threading.Lock()


def _sort_by_role(h, roles):
    """Move the PDF with hash h into <project>/<main role>/ (the main role is the first one the LLM gives)."""
    if os.environ.get("SORT_BY_ROLE", "on").strip().lower() == "off" or not roles:
        return
    f = kb.get_file(h)
    if not f:
        return
    path = Path(f["path"])
    if path.parent.resolve() not in {kb.PAPERS_DIR.resolve(), (kb.PAPERS_DIR / "downloaded").resolve()}:
        return
    folder = kb.PAPERS_DIR / ROLE_FOLDERS.get(roles[0]["role"], "Other")
    folder.mkdir(exist_ok=True)
    dest = kb.unique_path(folder / path.name)
    try:
        shutil.move(path, dest)
    except OSError:  # e.g. the PDF is open in another program: it stays where it is
        return
    kb.set_file(h, path=str(dest), file_name=dest.name)


def sort_existing():
    """Sort the processed papers that are not in a role folder yet (papers processed before roles existed
    have none and stay until they are reprocessed)."""
    with _sort_lock:
        for paper in kb.list_papers():
            p = kb.get_paper(paper["id"])
            if p and p["file_hash"]:
                _sort_by_role(p["file_hash"], p["metadata"].get("roles") or [])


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
            sort_existing()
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
    sort_existing()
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


SUPPLEMENT_NAME = re.compile(r"suppl|supporting.?info|(^|[ _.-])(SI|ESI)([ _.-]|$)", re.I)
SUPPLEMENT_TEXT = re.compile(r"supplement(ary|al) (material|information|data)|supporting information", re.I)
SUPPLEMENT_NOTE = "Supplement of a paper that is already in the knowledge base"


def _is_supplement(h, api) -> bool:
    """A supplement usually carries the title of its paper, so it would get the same paper id and replace the paper's
    text (Doentgen 2015, 2026-12-22). True when another PDF with this title is in the knowledge base and the file
    name, or the first words of page 1 (ACS papers print "Supporting Information" further down), says that this one is
    the supplement."""
    paper = kb.get_paper(kb.node_id("paper", api.get("title") or ""))
    if paper is None or paper["file_hash"] == h:
        return False
    path = kb.pdf_path(h)
    return bool(SUPPLEMENT_NAME.search(path.stem) or
                SUPPLEMENT_TEXT.search(metadata.read_front(path)["front"].lstrip()[:60]))


def _run_update(hashes, mode):
    apis = dict(zip(hashes, ThreadPoolExecutor(max_workers=4).map(_prepare, hashes)))
    for h in [h for h in hashes if _is_supplement(h, apis[h])]:
        kb.set_file(h, status="ignored", note=SUPPLEMENT_NOTE)
        started.pop(h, None)
        hashes = [x for x in hashes if x != h]
    if not hashes:
        return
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
    structs = _label_first(hashes, apis) if extractor.input_mode() == "text" else {}
    for h in hashes:
        kb.set_file(h, status="processing", note="Queued...")
        EXECUTOR.submit(_process_now, h, apis[h], structs.get(h))


def _label_first(hashes, apis) -> dict:
    """Text input (Claude / OpenAI): read the structure of the new papers and label their sections on the
    literature level (segments.label_files: approaches, roles, sections no approach needs) BEFORE the extraction,
    so the extraction reads only the sections that are needed. Returns {hash: structure}."""
    for h in hashes:
        kb.set_file(h, status="processing", note="Reading the structure of the paper (sections, paragraphs, figures)...")
    structs = dict(zip(hashes, ThreadPoolExecutor(max_workers=4).map(lambda h: _parse(kb.pdf_path(h)), hashes)))
    items = {h: {"title": apis[h].get("title") or kb.pdf_path(h).stem, "struct": structs[h]} for h in hashes}
    try:
        segments.label_files(items, on_status=lambda text: [kb.set_file(h, note=text) for h in hashes])
    except Exception:
        traceback.print_exc()   # the extraction then skips only what the rules skip
    return structs


def _process_now(h, api, struct=None):
    """Read one paper and write it to the knowledge base right away. Synonyms are merged once for the whole
    run when every paper is done (finish_when_idle), not after each paper: that saves about one LLM request
    and up to a minute per paper. struct: the paper's structure when it was read before (text input)."""
    global _canon_pending
    if time.time() < _quota_pause["until"]:   # the quota ran out while this paper was queued: it waits
        kb.set_file(h, status="pending", note=WAITING_NOTE)
        started.pop(h, None)
        finish_when_idle()
        return
    started[h] = time.time()
    try:
        path = kb.pdf_path(h)
        text = None
        # paragraph labels (paragraphs.py) come with the extraction: the text marks every paragraph [¶n]
        approaches = segments.approaches() if paragraphs.enabled() else None
        if extractor.input_mode() == "text":   # Claude / OpenAI: the paper's text costs less than the PDF
            if struct is None:
                kb.set_file(h, note="Reading the structure of the paper (sections, paragraphs, figures)...")
                struct = _parse(path)
            text = paper_text(struct, **_needs(api), seg=segments.pending(h),
                              numbered=approaches is not None) if struct else None
        llm = extractor.extract_paper(path.read_bytes(), **_needs(api), on_status=lambda text: kb.set_file(h, note=text),
                                      label=path.name, text=text, approaches=approaches if text else None)
        ingest(h, combine(api, llm), struct=struct)
        _canon_pending = True
    except Exception as e:
        if isinstance(e, extractor.QuotaUsedUp) or QUOTA_TEXT.search(str(e)):
            # not a problem of this paper: it and the papers still queued wait until the quota is back
            _quota_pause["until"] = time.time() + QUOTA_RETRY_S
            kb.set_file(h, status="pending", note=WAITING_NOTE)
            started.pop(h, None)
            print(f"LLM quota used up; waiting papers are tried again from {time.strftime('%H:%M', time.localtime(_quota_pause['until']))}")
        else:
            traceback.print_exc()
            _fail(h, e)
    finish_when_idle()


def waiting_papers() -> list:
    """Hashes of the papers that wait for processing: new PDFs (pending) and papers stopped by a used-up quota."""
    return [f["hash"] for f in kb.list_files("pending", "error")
            if f["status"] == "pending" or QUOTA_TEXT.search(f.get("note") or "")]


def auto_process_loop():
    """AUTO_PROCESS (on by default): every AUTO_CHECK_S, process the waiting papers of the current project - new
    PDFs in its folder and papers stopped because the daily LLM quota was used up - when nothing else runs and no
    quota error happened in the last QUOTA_RETRY_S. A still used-up quota costs one failed request per try."""
    import projects
    import zotero_import
    import zotero_sync
    time.sleep(60)
    while True:
        try:
            if kb.DB_PATH and not busy():
                # the project's papers as items of its Zotero collection (zotero_sync.py; with ZOTERO_API_KEY)
                try:
                    added = zotero_sync.sync_project(projects.current.get("name"))
                    if added:
                        print(f"Added {added} paper(s) to the Zotero collection")
                except Exception as e:
                    print(f"Zotero sync skipped ({type(e).__name__}: {str(e)[:120]})")
            if os.environ.get("AUTO_PROCESS", "on").strip().lower() != "off" and kb.DB_PATH and \
                    time.time() >= _quota_pause["until"] and not busy():
                # PDFs saved into the Zotero collection named like the project (zotero_import.py)
                import discover
                new = zotero_import.import_new(projects.current.get("name"), kb.PAPERS_DIR,
                                               wanted=discover.list_manual())   # papers the project still wants
                if new:
                    print(f"Copied {len(new)} new PDF(s) from Zotero")
                scan()
                todo = waiting_papers()
                if todo:
                    print(f"Processing {len(todo)} waiting paper(s) automatically")
                    update("now", todo)
                elif _community_lock.acquire(blocking=False):
                    try:
                        atomize_methods()
                    finally:
                        _community_lock.release()
        except Exception:
            traceback.print_exc()
        _new_work.wait(AUTO_CHECK_S)   # sooner when the atomization stopped for new papers
        _new_work.clear()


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
                    ready.append((h, combine(api, extractor.gemini_response_to_dict(res, **_needs(api),
                                                                                   llm_model=b.get("model") or ""))))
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
    meta.update(work_type=api.get("work_type", ""), source_type=api.get("source_type", ""))  # for FaBiO
    if not api["found"] and llm.get("title"):
        meta["title"] = llm["title"]
    for k in ("summary", "research_field", "problem", "keywords", "methods", "entities", "contributions",
              "key_findings", "limitations", "relations", "entity_mentions"):
        meta[k] = llm[k]
    meta["roles"] = llm.get("roles", [])
    # provenance: the model that read the paper (summary, methods, entities, relations, roles, key references)
    meta["llm_model"] = llm.get("llm_model") or extractor.UNKNOWN
    if llm.get("paragraphs"):
        meta["paragraphs"] = llm["paragraphs"]   # paragraph labels, stored apart by ingest (paragraphs.py)

    refs = [dict(r) for r in api["references"]] or \
        [{**r, "citation_count": None} for r in llm.get("references", [])]
    for key in llm["key_references"]:
        match = next((r for r in refs if _similar(r["title"], key["title"])), None)
        if match is None:  # not in the database list (title written differently etc.): add it
            match = {"title": key["title"], "authors": "", "year": "", "citation_count": None}
            refs.append(match)
        match["importance"], match["reason"] = key["importance"], key["reason"]
    # A relation that rests on a cited work points to that reference (same title, so the same graph node)
    for rel in meta["relations"]:
        title = (rel.get("reference") or "").strip()
        if not title:
            rel["reference"] = ""
            continue
        match = next((r for r in refs if _similar(r["title"], title)), None)
        if match is None:
            match = {"title": title, "authors": "", "year": "", "citation_count": None}
            refs.append(match)
        rel["reference"] = match["title"]
    for r in refs:
        r.setdefault("importance", "normal")
        r.setdefault("reason", "")
    meta["references"] = refs
    return meta


def ingest(h, meta: dict, struct=None):
    """meta: metadata and LLM content already combined and canonicalized; struct: the paper's structure when it
    was already read for the extraction (text input)."""
    labels = meta.pop("paragraphs", None)
    meta = kb.with_defaults(meta)
    with _sort_lock:  # before the PDF is opened for indexing (Windows cannot move an open file)
        _sort_by_role(h, meta["roles"])
    f = kb.get_file(h)
    kb.set_file(h, note="Locating source sentences in the PDF...")
    mentions = locate_mentions(f["path"], meta, kb.node_id)
    # every quoted sentence must be in the PDF: claims whose quote the paper does not contain are dropped
    evidence_check.score_mentions(f["path"], mentions)
    meta, mentions, dropped = evidence_check.drop_unsupported(meta, mentions, kb.node_id)
    if dropped:
        print(f"{f['file_name']}: dropped {len(dropped)} claim(s) whose quoted sentence is not in the paper")
    kb.set_file(h, note="Reading the structure of the paper (sections, paragraphs, figures)...")
    struct = parse_structure(f["path"], meta, struct)
    for m in mentions:
        m["loc"]["pos"] = _position(struct, m["loc"], m["quote"])
    annotate_citations(f["path"], meta, on_status=lambda text: kb.set_file(h, note=text), struct=struct)
    pid = kb.add_paper(meta, f["file_name"], h, mentions)
    if struct:
        kb.set_structure(pid, struct)
        if labels:
            paragraphs.save(pid, labels, struct, meta.get("llm_model"))   # which approach / role each paragraph serves
    segments.adopt(h, pid)   # literature-layer labels made before the extraction (text input)
    atomize_paper(h, pid)   # its methods' steps -> one-line operations with their sentences (atoms.py)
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
        label_segments()
        classify_background()
        atomize_methods()
        index_status["text"] = "Checking evidence sentences and relation rules (no LLM)..."
        checks.run()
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


def parse_structure(path, meta, struct=None):
    """The paper's structure (DoCO / DEO, structure.py), its FaBiO type and the version of this PDF (stored in
    meta). Returns the structure (struct when it was read already), or None if the PDF could not be read."""
    try:
        meta["fabio_type"] = metadata.fabio_type(meta)
        meta["version"] = metadata.version_of(metadata.read_front(path)["front"], meta)
        return struct or structure.parse(path)
    except Exception as e:
        print(f"Structure not read ({type(e).__name__}: {str(e)[:150]})")
        return None


def _parse(path):
    try:
        return structure.parse(path)
    except Exception as e:
        print(f"Structure not read ({type(e).__name__}: {str(e)[:150]})")
        return None


MIN_TEXT = 3000   # characters; less (a scanned PDF, a poster) and the PDF itself is sent


def paper_text(struct, need_refs=False, need_title=False, seg=None, numbered=False) -> str | None:
    """The text the extraction model reads instead of the PDF (extractor.input_mode() "text"): the paragraphs and
    figure / table captions in reading order, with [Page n] where a PDF page begins and ## section headings.
    Left out: the sections the literature layer skips by rule (references, acknowledgements, author information,
    front matter ...), except the references when the databases have no reference list (need_refs) and the front
    matter when they do not know the paper (need_title); and, when the paper was labelled before (seg, from
    segments.label_files), the sections no approach needs (proofs, instrument lists ...). None when too little
    text is left (e.g. a scanned PDF); the PDF is sent then. numbered: every paragraph starts with [¶n], its
    number in the structure, so the model can label paragraphs (paragraphs.py)."""
    keep_roles = {"doco:Bibliography"} if need_refs else set()
    if need_title:
        keep_roles.add("doco:FrontMatter")
    skip = set()
    units = (seg or {}).get("units") or segments.by_rule(struct)
    for u in units.values():
        roles = set(struct["sections"][u["section"]].get("roles") or [])
        if u["how"] in ("skip", "unneeded") and not roles & keep_roles:
            skip.add(u["section"])
    body = sum(len(p["text"]) for p in struct["paragraphs"] if p["kind"] == "paragraph" and p["section"] not in skip)
    if body < MIN_TEXT:
        # a mis-read heading can put the whole body under a skipped title (ACS "Cite This:" box, "Keywords"):
        # skip then only what the rhetorical role says is not body text (references, author information ...)
        skip = {s["n"] for s in struct["sections"]
                if set(s.get("roles") or []) & segments.SKIP and not set(s.get("roles") or []) & keep_roles}
    out, page, section = [], None, None
    for p in struct["paragraphs"]:
        if p["kind"] not in ("paragraph", "caption") or p["section"] in skip or not (p.get("text") or "").strip():
            continue
        pg = min((x["page"] for x in p.get("parts") or []), default=page)
        if pg is not None and pg != page:
            out.append(f"\n[Page {pg + 1}]")
            page = pg
        if p["section"] != section:
            section = p["section"]
            s = struct["sections"][section] if section is not None and section < len(struct["sections"]) else None
            if s and (s.get("title") or "").strip():
                out.append(f"## {(s.get('number', '') + ' ' + s['title']).strip()}")
        out.append((f"[¶{p['n']}] " if numbered else "") + p["text"].strip())
    text = "\n".join(out).strip()
    body = sum(len(p["text"]) for p in struct["paragraphs"] if p["kind"] == "paragraph" and p["section"] not in skip)
    return text if body >= MIN_TEXT else None


def _position(struct, loc, quote):
    """Position of a located sentence (loc from locate.py) in the paper structure."""
    if not struct:
        return None
    rects = [] if loc.get("approx") else (loc.get("sentence") or loc.get("paragraph") or [])
    return structure.position(struct, loc.get("page", 0), rects, quote)


def backfill_structure():
    """Papers stored before the structure was read (or by an older version, or by the rules while GROBID was not
    running): read it (no LLM), give their evidence sentences and citing sentences a position, and look up their
    FaBiO type (OpenAlex, by DOI) and PDF version."""
    with kb._connect() as conn:
        done = {r[0]: json.loads(r[1]) for r in conn.execute("SELECT paper_id, json FROM structure")}
        labels = {r[0]: r[1] for r in conn.execute("SELECT id, label FROM nodes")}
    for p in kb.list_papers():
        if graphrag.STOP.is_set():
            return
        old = done.get(p["id"]) or {}
        paper = kb.get_paper(p["id"])
        f = kb.get_file(paper["file_hash"])
        if not f or not os.path.exists(f["path"]):
            continue
        # a scanned PDF read by the rules before the OCR fix (its text was taken for figure text): parsed again
        ocr_old = old.get("parser") == "rules" and old.get("ocr_fix", 0) < structure.OCR_FIX and             structure.has_ocr_layer(f["path"])
        if old.get("version") == structure.VERSION and not ocr_old and not (
                old.get("parser") == "rules" and not old.get("grobid_error") and grobid.available()):
            continue   # current; parsed by the rules only because GROBID was not running: parsed again now
        meta = paper["metadata"]
        index_status["text"] = f"Reading the structure of: {meta.get('title', '')[:60]}"
        if meta.get("doi") and "work_type" not in meta:
            found = metadata.work_type(meta["doi"])
            if found:
                meta["work_type"], meta["source_type"] = found
        struct = parse_structure(f["path"], meta)
        if not struct:
            continue
        with kb._connect() as conn:
            rows = conn.execute("SELECT rowid, ref, quote, loc_json FROM mentions WHERE paper_id=?",
                                (p["id"],)).fetchall()
        updates = []
        for r in rows:
            loc = json.loads(r["loc_json"])
            loc["pos"] = _position(struct, loc, r["quote"])
            if "|" not in r["ref"] and r["ref"] in labels:
                loc["mito"] = mention_type(labels[r["ref"]], r["quote"])
            updates.append((r["rowid"], loc))
        kb.update_mention_positions(p["id"], updates)
        citations.add_positions(meta.get("references") or [], struct)
        kb.update_reference_citations(p["id"], meta)
        seg = segments.get(p["id"])   # set_structure drops the section labels: they are carried over, not asked again
        kb.set_structure(p["id"], struct)
        if old.get("paragraphs"):   # the approach evidence points at paragraph / sentence numbers: find them again
            segments.renumber_evidence(p["id"], struct)
            segments.carry(p["id"], seg, old, struct)
            import atoms
            atoms.renumber(p["id"], struct)
            paragraphs.renumber(p["id"], old, struct)


def atomize_paper(h, pid):
    """The atomic layer of a newly extracted paper's key methods (one LLM request). A used-up quota does not stop
    the paper: its atoms wait and atomize_methods does them when the quota is back."""
    import atoms
    try:
        n = atoms.atomize_paper(pid, on_status=lambda text: kb.set_file(h, note=text))
        if n:
            print(f"Atomized {n} method(s)")
    except Exception as e:
        if isinstance(e, extractor.QuotaUsedUp) or QUOTA_TEXT.search(str(e)):
            _quota_pause["until"] = time.time() + QUOTA_RETRY_S
            print("LLM quota used up; the atomic steps of this paper wait")
        else:
            traceback.print_exc()


_new_work = threading.Event()   # atomization stopped for new papers: auto_process_loop looks again at once


def _new_papers_waiting() -> bool:
    """Checked between two papers of the atomization: new papers come first. True (and the auto loop is woken) when
    papers wait in the project folder or the project's new Zotero PDFs were just copied in (zotero_import.py)."""
    found = bool(waiting_papers())
    if not found:
        try:
            import discover
            import projects
            import zotero_import
            found = bool(zotero_import.import_new(projects.current.get("name"), kb.PAPERS_DIR,
                                                  wanted=discover.list_manual()))
        except Exception as e:
            print(f"Zotero check skipped ({type(e).__name__}: {str(e)[:120]})")
    if found:
        _new_work.set()
    return found


def atomize_methods():
    """Papers processed before (or whose atomization waited for the quota): atomize their key methods, one request
    per paper, until the quota is used up (then the rest waits, like the extraction)."""
    import atoms
    if time.time() < _quota_pause["until"] or not atoms.waiting():
        return
    try:
        n = atoms.atomize_all(on_status=lambda text: index_status.update(text=text),
                              stop=lambda: graphrag.STOP.is_set() or bool(kb.list_files("preparing", "processing"))
                              or _new_papers_waiting())
        if n["papers"]:
            print("Atomic steps:", n)
    except Exception as e:
        if isinstance(e, extractor.QuotaUsedUp) or QUOTA_TEXT.search(str(e)):
            _quota_pause["until"] = time.time() + QUOTA_RETRY_S
            print("LLM quota used up; the remaining atomic steps wait")
        else:
            traceback.print_exc()
    finally:
        index_status["text"] = ""


def label_segments():
    """Literature layer (segments.py): the approaches, what each new paper offers them and which of its sections
    serve which approach and role - by rule, plus one LLM request per group of up to 15 related papers. Papers
    labelled before their extraction (text input) are done already. Papers whose request failed are tried again."""
    try:
        counts = segments.label_all(on_status=lambda text: index_status.update(text=text))
        if counts.get("papers"):
            print("Segments:", counts)
    except Exception:
        traceback.print_exc()


def classify_background():
    """Put the material / concept / condition entities into the ontology classes of the project's questions
    (background.py; only entities not classified for the current set of classes; at most a few LLM requests)."""
    try:
        counts = background.classify(on_status=lambda text: index_status.update(text=text))
        if counts.get("entities"):
            print("Background classes:", counts)
    except Exception:
        traceback.print_exc()


def _paper_of_ref(ref):
    """The knowledge-base paper a reference points to: by DOI first (titles differ in small ways, e.g. a lost
    hyphen: "Ethylvs." / "Ethyl‐ vs."), else by title."""
    doi = (ref.get("doi") or "").strip().lower()
    if doi:
        with kb._connect() as conn:
            row = conn.execute("SELECT id FROM papers WHERE lower(doi)=?", (doi,)).fetchone()
        if row:
            return kb.get_paper(row["id"])
    paper = kb.get_paper(kb.node_id("paper", ref.get("title") or ""))
    if paper:
        return paper
    compact = lambda t: re.sub(r"[\W_]+", "", (t or "").lower())   # spaces and punctuation left out
    key = compact(ref.get("title"))
    if len(key) >= 30:
        for p in kb.list_papers():
            if compact(p["title"]) == key:
                return kb.get_paper(p["id"])
    return None


def _findings(ref):
    """The findings of a cited paper that is itself in the knowledge base (for citation statements)."""
    paper = _paper_of_ref(ref)
    if not paper:
        return []
    meta = paper["metadata"]
    return list(meta.get("key_findings") or []) + list(meta.get("contributions") or [])[:3]


def _cited_in_kb(meta) -> list:
    """Ids of the cited papers that are in the knowledge base with findings (their claims can be linked)."""
    out = set()
    for ref in meta.get("references") or []:
        paper = _paper_of_ref(ref) if ref.get("contexts") else None
        if paper and _findings(ref):
            out.add(paper["id"])
    return sorted(out)


def annotate_citations(path, meta, on_status=lambda text: None, llm=True, struct=None) -> bool:
    """In-text citation counts and citing sentences (C4O) and citation types (CiTO) of meta["references"].
    Returns False when the LLM step failed (no model / quota): counts are kept, the types are tried again later."""
    try:
        citations.annotate(path, meta, on_status=on_status, llm=llm, struct=struct, claims_of=_findings)
        if llm:   # which cited papers were in the knowledge base (with findings) when the claims were linked
            meta["claims_from"] = _cited_in_kb(meta)
        return True
    except Exception as e:
        print(f"Citation types not added ({type(e).__name__}: {str(e)[:150]})")
        return False


def backfill_citations():
    """Papers processed before in-text citations were counted: count them in the PDF and type them (1 LLM request
    per paper). After 3 LLM failures in a row (no model, quota used up) only the counting goes on; the types are
    added on a later start."""
    failures = 0
    for p in kb.list_papers():
        if graphrag.STOP.is_set():
            return
        paper = kb.get_paper(p["id"])
        meta = paper["metadata"]
        llm = failures < 3
        # also again when papers it cites were added since its claims were linked (a paper processed before the
        # papers it cites, e.g. in a full rebuild, could link none)
        new_cited = not set(_cited_in_kb(meta)) <= set(meta.get("claims_from") or [])
        if meta.get("in_text_version") == citations.VERSION and \
                (not llm or meta.get("cito_version") == citations.CITO_VERSION and not new_cited):
            continue
        if llm and new_cited:
            meta.pop("cito_version", None)   # citations.annotate types the sentences again
        f = kb.get_file(paper["file_hash"])
        if not f or not os.path.exists(f["path"]):
            continue
        index_status["text"] = f"Counting in-text citations: {meta.get('title', '')[:60]}"
        ok = annotate_citations(f["path"], meta, on_status=lambda text: index_status.update(text=text), llm=llm,
                                struct=kb.get_structure(p["id"]))
        failures = 0 if ok and llm else failures + (not ok)
        kb.update_reference_citations(p["id"], meta)


def ensure_index():
    """Runs in the background on start: count in-text citations of older papers, build missing chunk vectors,
    pointers and topic communities."""
    with _community_lock:
        try:
            backfill_percentiles()
        except Exception:
            traceback.print_exc()
        try:
            backfill_structure()
        except Exception:
            traceback.print_exc()
        try:
            backfill_citations()
        except Exception:
            traceback.print_exc()
        label_segments()
        classify_background()
        atomize_methods()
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
    kb.delete_paper(pid, status="pending")   # also its atomic steps
    update("now", [paper["file_hash"]])
