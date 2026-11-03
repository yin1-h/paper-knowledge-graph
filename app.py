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
import canon
import discover
import graphrag
import kb
import llm_local
import ontology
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
projects.start()  # opens the last project, if any (projects exist only when the user creates them)
if kb.DB_PATH:
    threading.Thread(target=pipeline.ensure_index, daemon=True).start()  # fill in missing vectors, pointers, communities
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
    return FileResponse(STATIC_DIR / "index.html")


# ---------- Projects ----------

class NewProject(BaseModel):
    name: str
    folder: str


@app.get("/api/projects")
def list_projects():
    return {**projects.list_projects(), "busy": pipeline.busy()}


@app.post("/api/projects")
def create_project(p: NewProject):
    try:
        return pipeline.create_project(p.name, p.folder)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/projects/switch")
def switch_project(name: str):
    try:
        return pipeline.switch_project(name)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))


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
    return kb.get_graph()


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
    """The knowledge graph as RDF Turtle, with ontology alignments as skos:exactMatch / skos:closeMatch."""
    name = projects._load().get("current") or "project"
    return Response(ontology.export_turtle(name), media_type="text/turtle", headers={
        "Content-Disposition": f'attachment; filename="{"".join(c if c.isalnum() else "_" for c in name)}.ttl"'})


@app.get("/api/merges")
def merges():
    return pipeline.recent_merges


@app.get("/api/aliases")
def aliases(type: str, label: str):
    return canon.aliases_of(type, label)


@app.get("/api/communities")
def communities():
    return graphrag.list_communities()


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


@app.post("/api/discover")
def discover_papers(q: PaperSearch):
    """Papers for a research task from Semantic Scholar, OpenAlex, arXiv and Crossref, ranked by meaning."""
    if not q.task.strip():
        raise HTTPException(400, "Describe the task first")
    return discover.search(q.task, q.year_from)


class PaperItems(BaseModel):
@app.post("/api/discover/key")
def discover_key(q: PaperSearch):
    """The 5-10 key papers for a question (query expansion, citation snowball, LLM choice; about 2 LLM requests),
    streamed as one JSON event per line: status ... then done (or error)."""
    if not q.task.strip():
        raise HTTPException(400, "Describe the task first")
    events = queue.Queue()

    def work():
        try:
            result = discover.key_papers(q.task, q.year_from,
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


    items: list[dict]
    process: bool = True


@app.post("/api/discover/download")
def discover_download(body: PaperItems):
    """Download the selected papers' open-access PDFs into <project>/downloaded and process them; papers that
    cannot be downloaded go on the "download manually" list."""
    results = discover.download(body.items)
    paths = [Path(r["path"]) for r in results if r["ok"]]
    queued = pipeline.update("now", [pipeline.file_hash(p) for p in paths]) if body.process and paths else 0
    return {"results": results, "queued": queued}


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
