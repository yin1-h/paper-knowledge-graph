"""Web server + launcher: serves the web UI and the API.

Start with PaperKG.bat (= python app.py); it opens the browser. build_exe.bat can optionally pack it into one exe.
Each project is a folder of PDFs (sub-folders are fine); choose or create projects in the UI and click "Update".
"""
import json
import os
import queue
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path

import pymupdf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import agent
import autodownload
import canon
import checks
import discover
import graphrag
import kb
import llm_local
import background
import question
import rdf
import segments
import structure
import paragraphs
import pipeline
import projects
import extractor

PORT = int(os.environ.get("PAPERKG_PORT", 8765))  # another port only for tests
if getattr(sys, "frozen", False):  # running as the packaged exe
    DATA_DIR = Path(sys.executable).parent  # .env, knowledge base, papers and models folders sit next to the exe
    STATIC_DIR = Path(sys._MEIPASS) / "static"  # the web page is packed inside the exe
else:
    DATA_DIR = Path(__file__).parent
    STATIC_DIR = DATA_DIR / "static"
if os.environ.get("PAPERKG_HOME"):  # optional: keep projects.json, .env and models somewhere else (e.g. for tests)
    DATA_DIR = Path(os.environ["PAPERKG_HOME"])
os.chdir(DATA_DIR)


def load_dotenv():
    """Read the .env file (API keys and model settings)."""
    env = DATA_DIR / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))


load_dotenv()
extractor.setup_tracing()  # optional Langfuse monitoring of every LLM request (also PaperQA2's), see .env
projects.start()  # opens the last project, if any (projects exist only when the user creates them)
if kb.DB_PATH:
    threading.Thread(target=pipeline.ensure_index, daemon=True).start()  # fill in missing vectors and pointers
# waiting papers (new PDFs, papers stopped by a used-up daily quota) are processed automatically (AUTO_PROCESS)
threading.Thread(target=pipeline.auto_process_loop, daemon=True).start()
# once a day: download the recommended papers' open-access PDFs and process them (autodownload.py; switch in the UI)
threading.Thread(target=autodownload.loop, daemon=True).start()
app = FastAPI(title="Paper KG")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
NO_PROJECT_OK = ("/api/projects", "/api/pick-folder", "/api/engines")


@app.middleware("http")
async def need_project(request: Request, call_next):
    """Everything that reads or writes a knowledge base needs an open project."""
    path = request.url.path
    if path.startswith("/api/") and not kb.DB_PATH and not path.startswith(NO_PROJECT_OK):
        return JSONResponse({"detail": "no project", "no_project": True}, status_code=409)
    return await call_next(request)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})  # always the current UI


# ---------- Projects ----------

class NewProject(BaseModel):
    name: str
    folder: str


@app.get("/api/projects")
def list_projects():
    return {**projects.list_projects(), "busy": pipeline.busy()}


def _zotero_collection(name):
    """The project's Zotero collection, created right away (zotero_sync.py; only with ZOTERO_API_KEY)."""
    import zotero_sync
    try:
        zotero_sync.ensure_collection(name)
    except Exception as e:
        print(f"Zotero: collection not created ({type(e).__name__}: {str(e)[:120]})")


@app.post("/api/projects")
def create_project(p: NewProject):
    try:
        out = pipeline.create_project(p.name, p.folder)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    threading.Thread(target=_zotero_collection, args=(p.name,), daemon=True).start()
    return out


@app.post("/api/projects/switch")
def switch_project(name: str):
    try:
        out = pipeline.switch_project(name)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    threading.Thread(target=_zotero_collection, args=(name,), daemon=True).start()
    return out


@app.post("/api/projects/rename")
def rename_project(name: str, to: str):
    """Rename a project (only its name in the list; the folder stays as it is)."""
    try:
        projects.rename(name, to)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return projects.list_projects()


@app.delete("/api/projects")
def remove_project(name: str):
    """Remove a project from the list (its folder and knowledge base stay on disk)."""
    if name == projects.list_projects()["current"]:
        reason = pipeline.busy()
        if reason:
            raise HTTPException(400, f"{reason}; wait until it is finished")
        projects.remove(name)
        projects.current["name"] = None
        kb.DB_PATH = None
    else:
        projects.remove(name)
    return projects.list_projects()


class MoveRequest(BaseModel):
    name: str
    items: list          # files / folders relative to the current project folder
    parent: str = ""     # folder in which the new project folder is created (default: "projects" in the program folder)


@app.post("/api/projects/move")
def move_to_new_project(m: MoveRequest):
    """Move selected files / folders into a new project (already processed papers are carried over, no LLM)."""
    try:
        return pipeline.move_to_new_project(m.name, m.items, m.parent)
    except (ValueError, RuntimeError, OSError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/pick-folder")
def pick_folder():
    """Open the Windows folder dialog on this computer and return the chosen folder."""
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # show the dialog in front of the browser
    folder = filedialog.askdirectory(title="Choose a folder")
    root.destroy()
    return {"folder": str(Path(folder)) if folder else ""}


# ---------- Papers folder ----------

@app.get("/api/folder")
def folder_status():
    """Processing state plus the folder tree with the stages every PDF has completed."""
    pipeline.scan()
    return {**pipeline.status(), "tree": pipeline.tree()}


class Selection(BaseModel):
    hashes: list | None = None  # None = every PDF that is not processed yet


@app.post("/api/update")
def update(mode: str = "now", selection: Selection | None = None):
    """Process the PDFs of the folder that are not in the knowledge base yet: all of them, or only the
    selected ones. mode=batch (half price, up to 24 h) or now."""
    hashes = selection.hashes if selection else None
    return {"count": pipeline.update("batch" if mode == "batch" else "now", hashes)}


@app.post("/api/check-batches")
def check_batches():
    pipeline.poll_batches()
    return pipeline.status()


@app.post("/api/open-folder")
def open_folder():
    os.startfile(kb.PAPERS_DIR.resolve())  # open in Windows Explorer
    return {"ok": True}


# ---------- Knowledge graph ----------

@app.get("/api/graph")
def graph():
    """The knowledge graph; papers recommended for download (discover.recommended) are marked, and those that
    are no node yet (not cited by any paper here) are added as paper nodes."""
    g = kb.get_graph()
    try:
        recs = discover.recommended(g)
    except Exception as e:
        print(f"Recommendations skipped ({type(e).__name__}: {str(e)[:120]})")
        return g
    nodes = {n["id"]: n for n in g["nodes"]}
    for rank, r in enumerate(recs, 1):
        n = nodes.get(r["node"])
        if n is None:
            n = {"id": r["node"], "type": "paper", "label": r["title"], "in_kb": False, "year": r["year"]}
            g["nodes"].append(n)
        n.update(recommended=r["reasons"], rec_rank=rank, rec_manual=r["manual"], rec_doi=r["doi"],
                 rec_url=r["url"], rec_key=r["key"])
    return g


@app.get("/api/recommended")
def recommended():
    """Papers to download next, best first (manual list, missing details of atomic steps, much-cited references)."""
    return discover.recommended()


@app.get("/api/node-chunks")
def node_chunks(ref: str):
    """Graph -> source: the original paragraphs a node or edge points to."""
    return graphrag.node_chunks(ref)


@app.post("/api/canonicalize")
def canonicalize():
    """Canonicalize all entities already in the knowledge base (merge synonyms)."""
    return {"merges": pipeline.canonicalize_all()}


@app.get("/api/export/rdf")
def export_rdf():
    """The knowledge graph as RDF Turtle, with citations in CiTO and C4O (see rdf.py)."""
    name = projects._load().get("current") or "project"
    return Response(rdf.export_turtle(name), media_type="text/turtle", headers={
        "Content-Disposition": f'attachment; filename="{"".join(c if c.isalnum() else "_" for c in name)}.ttl"'})


@app.get("/api/merges")
def merges():
    return pipeline.recent_merges


@app.get("/api/aliases")
def aliases(type: str, label: str):
    """The names merged into this node, each with the model that decided the merge: [{"alias", "model"}]."""
    return canon.aliases_with_models(type, label)




@app.get("/api/mentions")
def mentions(ref: str):
    return kb.get_mentions(ref)


@app.get("/api/pdf/{file_hash}/info")
def pdf_info(file_hash: str):
    path = kb.pdf_path(file_hash)
    if not path.exists():
        raise HTTPException(404, "The PDF is no longer in the papers folder")
    with pymupdf.open(path) as doc:
        return {"pages": [[p.rect.width, p.rect.height] for p in doc]}


@app.get("/api/pdf/{file_hash}/roles")
def pdf_roles(file_hash: str):
    """For the PDF viewer's overlay: which paragraph serves which approach in which role (segments.py). Boxes are
    PDF points of the paragraph's parts (structure.py); "evidence" lists the sentences of the paragraph an approach
    was taken from (approach_evidence: defines = describes the algorithm, serves = how this paper serves it)."""
    with kb._connect() as conn:
        row = conn.execute("SELECT id FROM papers WHERE file_hash=?", (file_hash,)).fetchone()
    pid = row["id"] if row else None
    seg = segments.get(pid) if pid else None
    struct = kb.get_structure(pid) if pid else None
    if not seg or not struct:
        return {"paper": pid, "approaches": [], "boxes": [], "paper_approaches": {},
                "reason": "not in the knowledge base yet" if not pid else "the sections are not labelled yet"}
    order = segments.approaches()
    index = {a["name"]: i for i, a in enumerate(order)}
    stage = {a["name"]: a.get("stage") or "" for a in order}
    titles = {s["n"]: s["title"] for s in struct["sections"]}
    evidence = {}
    with kb._connect() as conn:
        for r in conn.execute("SELECT approach, kind, para, text, model FROM approach_evidence "
                              "WHERE paper_key IN (?, ?)", (pid, file_hash)):
            evidence.setdefault(r["para"], []).append({"approach": r["approach"], "kind": r["kind"], "text": r["text"],
                                                       "model": r["model"] or extractor.UNKNOWN})
    unit_of = {}
    for u in seg.get("units", {}).values():
        first, last = u["paras"]
        for n in range(first, last + 1):
            unit_of[n] = u
    # paragraph labels (paragraphs.py, judged from the paragraph itself) win over the section labels; a paper that
    # has them leaves out the paragraphs the model gave no label
    labels = paragraphs.by_paragraph(pid)
    # provenance: the model of the paragraph labels, or of the section labels (segments.py)
    seg_model, para_model = extractor.model_of(seg), paragraphs.model(pid) if labels else ""
    boxes = []
    for p in struct["paragraphs"]:
        u = unit_of.get(p["n"]) or {}
        ev = list(evidence.get(p["n"], []))
        lab = labels.get(p["n"])
        if labels:
            if not lab:
                continue
            if lab["evidence"] and lab["from"] <= p["n"] <= lab["to"] and \
                    lab["evidence"][:60] in (p.get("text") or ""):
                ev.append({"approach": ", ".join(lab["approaches"]), "kind": "paragraph", "text": lab["evidence"],
                           "model": para_model})
            names = list(dict.fromkeys(lab["approaches"]))
            roles, how = lab["roles"], "paragraph"
        else:
            names = list(dict.fromkeys((u.get("approaches") or []) + [e["approach"] for e in ev]))
            roles, how = u.get("roles") or [], u.get("how") or ""
            if how == "skip" or not (names or roles):
                continue
        for k, part in enumerate(p.get("parts") or []):
            boxes.append({"para": p["n"], "first": k == 0, "page": part["page"], "bbox": part["bbox"],
                          "section": titles.get(p["section"], ""), "approaches": names,
                          "roles": roles, "how": how, "evidence": ev,
                          "model": para_model if how == "paragraph" else seg_model,
                          "unneeded": u.get("how") == "unneeded"})
    used = sorted({a for b in boxes for a in b["approaches"]}, key=lambda a: index.get(a, 999))
    return {"paper": pid, "boxes": boxes, "paper_approaches": seg.get("approaches", {}), "paragraph_labels": bool(labels),
            "models": {"sections": seg_model, **({"paragraphs": para_model} if labels else {})},
            "approaches": [{"name": a, "i": index.get(a, len(order)), "stage": stage.get(a, "")} for a in used]}


@app.get("/api/pdf/{file_hash}/page/{page_no}.png")
def pdf_page(file_hash: str, page_no: int, dpi: int = 144):
    """Render one PDF page as an image. When zoomed in, the UI asks for a higher dpi."""
    dpi = min(max(dpi, 72), 300)
    path = kb.pdf_path(file_hash)
    if not path.exists():
        raise HTTPException(404)
    with pymupdf.open(path) as doc:
        png = doc[page_no].get_pixmap(dpi=dpi).tobytes("png")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


# ---------- Questions ----------

class Question(BaseModel):
    question: str
    engine: str = "local"  # local = model on this computer (free, offline); gemini = cloud LLM; deep = PaperQA2


@app.post("/api/find")
def find(q: Question):
    """The passages that answer a question (local hybrid retrieval, no LLM)."""
    if not q.question.strip():
        raise HTTPException(400, "Empty question")
    return agent.find(q.question)


@app.post("/api/summarize")
def summarize(q: Question):
    """Optional summary of the found passages, streamed as one JSON event per line (status / token / done / error)."""
    engine = q.engine if q.engine in ("gemini", "deep") else "local"

    def events():
        try:
            for event in agent.summarize_stream(q.question, engine):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except Exception as e:
            traceback.print_exc()
            yield json.dumps({"type": "error", "text": str(e)[:300]}, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/api/engines")
def engines():
    """Whether the local model has been downloaded (shown in the UI)."""
    return {"local_ready": llm_local.available(), "local_model": llm_local.model_path().name}


# ---------- Finding papers for a task ----------

class PaperSearch(BaseModel):
    task: str
    year_from: int | None = None
    question_id: int | None = None  # search with this question template (question.py)


def _plan(q: PaperSearch):
    if not q.question_id:
        return None
    template = question.load(q.question_id)
    if template is None:
        raise HTTPException(404, "Question template not found")
    return question.compile_queries(template)


@app.post("/api/discover")
def discover_papers(q: PaperSearch):
    """Papers for a research task from Semantic Scholar, OpenAlex, arXiv and Crossref, ranked by meaning."""
    if not q.task.strip():
        raise HTTPException(400, "Describe the task first")
    return discover.search(q.task, q.year_from, plan=_plan(q))


class QuestionText(BaseModel):
    text: str


class QuestionTemplate(BaseModel):
    template: dict


@app.post("/api/question")
def structure_question(q: QuestionText):
    """Fill the question template from free text (1 LLM request), link its concepts to ontology terms, check it
    (SHACL) and store it as a small knowledge graph of the project."""
    if not q.text.strip():
        raise HTTPException(400, "Write the question first")
    try:
        out = question.prepare(question.fill(q.text))
    except Exception as e:
        raise HTTPException(503, f"Could not fill the template: {str(e)[:200]}")
    _schema_changed()
    return out


def _schema_changed():
    """A question may add background classes: place the entities into them in the background."""
    threading.Thread(target=pipeline.classify_background, daemon=True).start()


@app.get("/api/approaches")
def approach_table():
    """The approach x role table and the algorithm pool (segments.matrix)."""
    return segments.matrix()


@app.get("/api/approach_nodes")
def approach_nodes():
    """Which graph nodes belong to which approach (colours and filter in the graph)."""
    return segments.approach_nodes()


# ---------- Checks (checks.py): evidence sentences, relation rules, reproductions; no LLM ----------
@app.get("/api/checks")
def checks_summary():
    return checks.summary()


@app.get("/api/checks/approaches")
def checks_by_approach():
    """approach name -> reproductions of its papers' results"""
    return checks.by_approach()


@app.get("/api/checks/approach-graph")
def checks_approach_graph():
    """All approaches as a directed graph (stages, reproduction status, which approach builds on which)."""
    return checks.approach_graph()


@app.get("/api/checks/approach")
def checks_approach(name: str):
    """Every validation one approach went through, with its evidence (paper, page, quote, highlight position)."""
    try:
        return checks.approach_validations(name)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.post("/api/checks/run")
def checks_run():
    if checks.status["running"]:
        return {"started": False}
    threading.Thread(target=checks.run, daemon=True).start()
    return {"started": True}


@app.post("/api/checks/atom-review")
def checks_atom_review(body: dict):
    """An expert's verdict on one atom of the methodology layer: {key, verdict: correct | wrong | unclear, note}."""
    import atomcheck
    try:
        v = atomcheck.record_review(body.get("key", ""), body.get("verdict", ""), body.get("note", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    atomcheck.run()   # new risk and ranking (A1-A4 are cached, a few seconds)
    return v


@app.post("/api/checks/atom-llm")
def checks_atom_llm(body: dict):
    """A5: the LLM judges the highest-ranked atoms against their sentences (paid; about one request per 20 atoms)."""
    import atomcheck
    if checks.status["running"]:
        return {"started": False}

    def work():
        checks.status["running"] = True
        try:
            atomcheck.llm_review(int(body.get("limit", 40)), progress=lambda t: checks.status.update(text=t))
        except Exception as e:  # quota used up, no model: shown in the status line
            checks.status["text"] = f"LLM check stopped: {e}"
            return
        finally:
            checks.status["running"] = False
        checks.status["text"] = ""

    threading.Thread(target=work, daemon=True).start()
    return {"started": True}


@app.post("/api/checks/apply-evidence")
def checks_apply_evidence():
    """Remove fabricated quotes (relations left without a quote go with them) and mark weak ones."""
    try:
        return checks.apply_evidence()
    except ValueError as e:
        raise HTTPException(400, str(e))


# ---------- Atomic layer of a method (atoms.py): steps -> one-line operations, as a hypergraph ----------
# ---------- Report website (report/build_report.py): one benchmark run -> the hover-code website ----------
REPORT_JOBS = {}   # run name -> {"state": "running" | "done" | "error", "path": ..., "error": ...}


def _bench_root():
    """The benchmark folder of the current project: parent of its first code_dirs entry (the approaches folder)."""
    import codelinks
    dirs = codelinks.code_dirs()
    if not dirs:
        raise HTTPException(404, "This project has no code_dirs in projects.json")
    return dirs[0].parent


def _report_runs():
    root = _bench_root()
    return {d.name: d for d in sorted((root / "runs_local").glob("*_report")) if (d / "summary.json").exists()}


@app.get("/api/report/runs")
def report_runs():
    out = []
    for name, d in _report_runs().items():
        sa = d / "website" / "report_standalone.html"
        out.append({"run": name, "dir": str(d), "built": sa.exists(),
                    "built_at": time.strftime("%Y-%m-%d %H:%M", time.localtime(sa.stat().st_mtime)) if sa.exists() else None,
                    "job": REPORT_JOBS.get(name)})
    return {"bench": str(_bench_root()), "runs": out, "repro": REPORT_JOBS.get("__repro")}


@app.post("/api/report/build")
def report_build(run: str):
    runs = _report_runs()
    if run not in runs:
        raise HTTPException(404, "unknown run")
    if (REPORT_JOBS.get(run) or {}).get("state") == "running":
        return REPORT_JOBS[run]
    import subprocess
    REPORT_JOBS[run] = {"state": "running"}

    def work():
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).parent / "report" / "build_report.py"), str(runs[run]),
                                str(_bench_root())], capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=1800)
            if r.returncode:
                REPORT_JOBS[run] = {"state": "error", "error": (r.stderr or r.stdout)[-2000:]}
            else:
                REPORT_JOBS[run] = {"state": "done", "path": r.stdout.strip().splitlines()[-1]}
        except Exception as e:  # noqa: BLE001
            REPORT_JOBS[run] = {"state": "error", "error": str(e)}
    threading.Thread(target=work, daemon=True).start()
    return REPORT_JOBS[run]


@app.post("/api/report/repro-update")
def report_repro_update():
    """Run benchmark/repro_kg/update_kg.py: judge the cluster reproductions and write them into this project's checks."""
    import subprocess
    script = _bench_root() / "repro_kg" / "update_kg.py"
    if not script.exists():
        raise HTTPException(404, "no repro_kg/update_kg.py in the benchmark folder")
    if (REPORT_JOBS.get("__repro") or {}).get("state") == "running":
        return REPORT_JOBS["__repro"]
    REPORT_JOBS["__repro"] = {"state": "running"}

    def work():
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=3600)
        REPORT_JOBS["__repro"] = {"state": "error" if r.returncode else "done", "log": (r.stdout + r.stderr)[-4000:],
                                  "at": time.strftime("%Y-%m-%d %H:%M")}
    threading.Thread(target=work, daemon=True).start()
    return REPORT_JOBS["__repro"]


@app.get("/api/report/file")
def report_file(run: str):
    runs = _report_runs()
    f = runs[run] / "website" / "report_standalone.html" if run in runs else None
    if not f or not f.exists():
        raise HTTPException(404, "not built yet")
    return FileResponse(f, media_type="text/html")


@app.get("/api/atoms/list")
def atoms_list():
    """The methods with an atomic layer, each with "code": how many of its atoms have an implementing function
    (codelinks.py)."""
    import atoms
    import codelinks
    done = {}
    for x in codelinks.implementations():
        done.setdefault((x["paper_id"], x["method"]), set()).add(x["atom"])
    return [{**r, "code": len(done.get((r["paper_id"], r["method"]), ()))} for r in atoms.listing()]


@app.get("/api/atoms")
def atoms_get(paper_id: str, method: str):
    import atoms
    d = atoms.get(paper_id, method)
    return {"atoms": d, "graph": atoms.subgraph(d) if d else None}


@app.get("/api/atoms/code")
def atoms_code(paper_id: str, method: str):
    """The functions that implement the atoms of a method (codelinks.py: @atom decorators in the project's
    code_dirs), by atom id."""
    import codelinks
    return {"dirs": [str(d) for d in codelinks.code_dirs()], "atoms": codelinks.for_method(paper_id, method)}


@app.post("/api/atoms/build")
def atoms_build(paper_id: str, method: str):
    """Atomize one method (one LLM request with the layer model; takes a minute or two)."""
    import atoms
    from extractor import QuotaUsedUp
    try:
        d = atoms.build(paper_id, method)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except QuotaUsedUp as e:
        raise HTTPException(429, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    return {"atoms": d, "graph": atoms.subgraph(d)}


@app.get("/api/background")
def background_classes():
    """The project's background classes (from its questions) and how many entities each has."""
    cls = background.classes()
    counts = {}
    for n in kb.get_graph()["nodes"]:
        b = n.get("background") or {}
        if b.get("iri"):
            counts[b["iri"]] = counts.get(b["iri"], 0) + 1
    return {"version": background.version(cls), "classes": [{**c, "entities": counts.get(c["iri"], 0)} for c in cls]}


@app.post("/api/question/{qid}")
def update_question(qid: int, q: QuestionTemplate):
    """The template after the user corrected it: link the concepts again, check and store."""
    out = question.prepare(q.template, qid)
    _schema_changed()
    return out


@app.get("/api/question/{qid}")
def get_question(qid: int):
    """A stored question template, checked again (no new lookups)."""
    template = question.load(qid)
    if template is None:
        raise HTTPException(404)
    return question.prepare(template, qid, regrounded=False)


@app.get("/api/question/{qid}/ttl")
def question_turtle(qid: int):
    template = question.load(qid)
    if template is None:
        raise HTTPException(404)
    name = projects._load().get("current") or "project"
    ttl = question.to_graph(template, question.iri(qid, name)).serialize(format="turtle")
    return Response(ttl, media_type="text/turtle",
                    headers={"Content-Disposition": f'attachment; filename="question_{qid}.ttl"'})


@app.post("/api/discover/key")
def discover_key(q: PaperSearch):
    """The 5-10 key papers for a question (query expansion, citation snowball, LLM choice; about 2 LLM requests),
    streamed as one JSON event per line: status ... then done (or error)."""
    if not q.task.strip():
        raise HTTPException(400, "Describe the task first")
    plan = _plan(q)
    events = queue.Queue()

    def work():
        try:
            result = discover.key_papers(q.task, q.year_from, plan=plan,
                                         on_status=lambda text: events.put({"type": "status", "text": text}))
            events.put({"type": "done", **result})
        except Exception as e:
            traceback.print_exc()
            events.put({"type": "error", "text": str(e)[:300]})

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while True:
            event = events.get()
            yield json.dumps(event, ensure_ascii=False) + "\n"
            if event["type"] != "status":
                return

    return StreamingResponse(stream(), media_type="application/x-ndjson")


class PaperItems(BaseModel):
    items: list[dict]
    process: bool = True


@app.post("/api/discover/download")
def discover_download(body: PaperItems):
    """Download the selected papers' open-access PDFs into <project>/downloaded and process them; papers that
    cannot be downloaded go on the "download manually" list."""
    results = discover.download(body.items)
    paths = [Path(r["path"]) for r in results if r["ok"]]
    queued = pipeline.update("now", [pipeline.file_hash(p) for p in paths]) if body.process and paths else 0
    # the ones without a free PDF go into the project's Zotero collection, to be completed there (zotero_sync.py)
    failed = [item for item, r in zip(body.items, results) if not r["ok"]]
    name = projects.current.get("name")
    threading.Thread(target=_zotero_candidates, args=(name, failed), daemon=True).start()
    return {"results": results, "queued": queued}


def _zotero_candidates(name, items):
    import zotero_sync
    try:
        n = zotero_sync.add_candidates(name, items)
        if n:
            print(f"Added {n} paper(s) without a free PDF to the Zotero collection {name}")
    except Exception as e:
        print(f"Zotero: candidates not added ({type(e).__name__}: {str(e)[:120]})")


# ---------- Daily automatic download (autodownload.py) ----------
class AutoDownloadSettings(BaseModel):
    enabled: bool | None = None
    per_day: int | None = None
    max_waiting: int | None = None
    hour: int | None = None
    search: int | None = None
    search_years: int | None = None


@app.get("/api/autodownload")
def autodownload_state():
    return {"settings": autodownload.settings(), "status": autodownload.status,
            "history": autodownload.history()[-10:][::-1] if kb.DB_PATH else []}


@app.post("/api/autodownload")
def autodownload_set(body: AutoDownloadSettings):
    return autodownload.save_settings({k: v for k, v in body.model_dump().items() if v is not None})


@app.post("/api/autodownload/run")
def autodownload_run():
    """Run the automatic download now (in the background)."""
    if autodownload.status["running"]:
        return {"started": False}
    threading.Thread(target=autodownload.run_once, args=("manual",), daemon=True).start()
    return {"started": True}


@app.get("/api/manual")
def manual_list():
    return discover.list_manual()


@app.post("/api/manual")
def manual_add(body: PaperItems):
    for item in body.items:
        discover.add_manual(item)
    return discover.list_manual()


@app.delete("/api/manual")
def manual_remove(key: str):
    discover.remove_manual(key)
    return discover.list_manual()


# ---------- Papers ----------

@app.get("/api/papers")
def papers():
    return kb.list_papers()


@app.get("/api/papers/{paper_id:path}")
def paper(paper_id: str):
    p = kb.get_paper(paper_id)
    if p is None:
        raise HTTPException(404)
    struct = kb.get_structure(paper_id)  # sections and their DEO roles, figures and tables (structure.py)
    p["outline"] = structure.outline(struct) if struct else []
    p["figures"] = [{k: f[k] for k in ("label", "kind", "page")} for f in struct["figures"]] if struct else []
    p["segments"] = segments.for_paper(paper_id)  # approaches and roles of its sections (segments.py)
    return p


@app.post("/api/reprocess/{paper_id:path}")
def reprocess(paper_id: str):
    """Let the LLM read a paper again right away (its current results are replaced)."""
    try:
        pipeline.reprocess(paper_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    return {"ok": True}


@app.delete("/api/papers/{paper_id:path}")
def delete(paper_id: str):
    kb.delete_paper(paper_id)
    return {"ok": True}


def port_in_use() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def open_browser_when_ready():
    for _ in range(100):
        if port_in_use():
            break
        time.sleep(0.1)
    webbrowser.open(f"http://127.0.0.1:{PORT}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # make sure any console can print the output
        if stream:
            stream.reconfigure(encoding="utf-8", errors="replace")
    if port_in_use():  # already running: just open the browser
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        sys.exit()
    print("Paper Knowledge Graph is running. Close this window to quit.\n")
    print(f"Project: {projects.current['name'] or '(none yet: create one in the browser)'}")
    if not extractor.configured():
        print(f"WARNING: no LLM is chosen yet. Open {DATA_DIR / '.env'} in Notepad, set KG_MODEL and its API key "
              "(see .env.example), then restart the program.\n")
    pipeline.start_batch_poller()
    threading.Thread(target=open_browser_when_ready, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
