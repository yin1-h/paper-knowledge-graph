"""Projects: any folder on disk can be a project, and projects exist only when the user creates them.
Projects are completely independent: each has its own knowledge base (paragraphs, vectors, graph, synonyms,
topic communities) stored inside its folder in a hidden ".paperkg" sub-folder, so a project folder can be moved
or copied as a whole.

projects.json in the program folder keeps the list of projects, the current one, and every knowledge base ever used
("known_dbs"). Known knowledge bases let a new project reuse papers that were already processed elsewhere
(same PDF file), so they are not sent to the LLM again. Only the models folder is shared between projects.
"""
import json
from pathlib import Path

import kb

DATA_SUBDIR = ".paperkg"
REGISTRY = Path("projects.json")  # relative to the program folder (the working directory)
DEFAULT_PARENT = Path("projects")  # where "Move to new project" creates project folders unless another is chosen
current = {"name": None}


def _load() -> dict:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    reg.setdefault("projects", [])
    reg.setdefault("current", None)
    reg.setdefault("known_dbs", [])
    return reg


def _save(reg: dict):
    REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")


def db_of(folder) -> Path:
    return Path(folder) / DATA_SUBDIR / "knowledge_base.db"


def list_projects() -> dict:
    reg = _load()
    for p in reg["projects"]:
        p["exists"] = Path(p["folder"]).is_dir()
    return {"projects": reg["projects"], "current": current["name"],
            "default_parent": str(DEFAULT_PARENT.resolve())}


def _find(reg, name):
    return next((p for p in reg["projects"] if p["name"] == name), None)


def open_project(name: str):
    """Point the knowledge base at this project's folder and database."""
    reg = _load()
    p = _find(reg, name)
    if p is None:
        raise ValueError(f"No project named {name!r}")
    folder = Path(p["folder"])
    if not folder.is_dir():
        raise ValueError(f"The folder of project {name!r} does not exist: {folder}")
    db_of(folder).parent.mkdir(exist_ok=True)
    kb.PAPERS_DIR = folder
    kb.DB_PATH = str(db_of(folder))
    kb.init_db()
    kb.changes["n"] += 1  # in-memory vector caches belong to the previous project
    reg["current"] = name
    if str(db_of(folder)) not in reg["known_dbs"]:
        reg["known_dbs"].append(str(db_of(folder)))
    _save(reg)
    current["name"] = name
    return p


def _check_name(name: str, reg: dict) -> str:
    name = name.strip()
    if not name:
        raise ValueError("Give the project a name")
    if any(c in name for c in '\\/:*?"<>|'):
        raise ValueError('A project name cannot contain \\ / : * ? " < > |')
    if _find(reg, name):
        raise ValueError(f"A project named {name!r} already exists")
    return name


def rename(name: str, to: str):
    """Only the name in the list changes; the folder and its knowledge base stay where they are."""
    reg = _load()
    p = _find(reg, name)
    if p is None:
        raise ValueError(f"No project named {name!r}")
    p["name"] = _check_name(to, reg)
    if reg["current"] == name:
        reg["current"] = p["name"]
    if current["name"] == name:
        current["name"] = p["name"]
    _save(reg)


def check_new(name: str, folder) -> Path:
    """Validate a new project; returns the resolved folder."""
    folder = Path(str(folder).strip().strip('"')).expanduser()
    reg = _load()
    _check_name(name, reg)
    folder = folder.resolve()
    for p in reg["projects"]:
        other = Path(p["folder"]).resolve()
        if other == folder or other in folder.parents or folder in other.parents:
            raise ValueError(f"This folder overlaps with project {p['name']!r} ({other}); projects must not share PDFs")
    return folder


def create(name: str, folder) -> dict:
    folder = check_new(name, folder)
    if not folder.is_dir():
        raise ValueError(f"Folder not found: {folder}")
    reg = _load()
    reg["projects"].append({"name": name.strip(), "folder": str(folder)})
    _save(reg)
    return open_project(name.strip())


def remove(name: str):
    """Remove a project from the list. Its folder and knowledge base (.paperkg) are NOT deleted, and its
    knowledge base stays known, so its processed papers can still be reused by other projects."""
    reg = _load()
    reg["projects"] = [p for p in reg["projects"] if p["name"] != name]
    if reg["current"] == name:
        reg["current"] = None
    _save(reg)


def other_dbs() -> list:
    """Knowledge bases of all other projects (current and removed ones) that still exist on disk."""
    mine = Path(kb.DB_PATH).resolve() if kb.DB_PATH else None
    return [Path(d) for d in _load()["known_dbs"] if Path(d).exists() and Path(d).resolve() != mine]


def start():
    """On start: open the last project, if there is one. There is no automatic default project.
    An earlier version created a project "Default" for the papers folder in the program folder; it is removed from the
    list once (its knowledge base stays known, so its processed papers are reused when you create projects)."""
    reg = _load()
    if not reg.get("default_removed"):
        legacy = [p for p in reg["projects"] if p["name"] == "Default"]
        for p in legacy:
            if str(db_of(p["folder"])) not in reg["known_dbs"]:
                reg["known_dbs"].append(str(db_of(p["folder"])))
        reg["projects"] = [p for p in reg["projects"] if p["name"] != "Default"]
        if reg["current"] == "Default":
            reg["current"] = None
        old_db = Path("knowledge_base.db")  # from versions before projects existed
        if old_db.exists() and str(old_db.resolve()) not in reg["known_dbs"]:
            reg["known_dbs"].append(str(old_db.resolve()))
        reg["default_removed"] = True
        _save(reg)
    name = reg["current"] if _find(reg, reg["current"] or "") else None
    if name is None:
        name = next((p["name"] for p in reg["projects"] if Path(p["folder"]).is_dir()), None)
    if name:
        try:
            return open_project(name)
        except ValueError:
            pass
    current["name"] = None
    kb.DB_PATH = None
    return None
