"""Import PDFs from Zotero: the collection named like the current project (case and spaces ignored), so the only
manual step for a paywalled paper is one click on the Zotero Connector icon on its publisher page (saved into that
collection). New PDFs are copied into <project folder>/zotero/; pipeline.auto_process_loop then processes them like
any new PDF (AUTO_PROCESS).

Zotero is read, never changed: its database (zotero.sqlite in ZOTERO_DIR, default ~/Zotero) is copied to a
temporary file first (Zotero keeps the original open), and a PDF attachment "storage:<file>" lies in
<ZOTERO_DIR>/storage/<attachment key>/<file>. Sub-collections count as part of their collection. Linked files
(attached from elsewhere, not stored by Zotero) are taken from their own path. ZOTERO_IMPORT=off turns it off.
"""
import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path

FOLDER = "zotero"   # inside the project folder


def zotero_dir() -> Path:
    return Path(os.environ.get("ZOTERO_DIR") or Path.home() / "Zotero")


def enabled() -> bool:
    return os.environ.get("ZOTERO_IMPORT", "on").strip().lower() != "off" and (zotero_dir() / "zotero.sqlite").exists()


def _key(name):
    return re.sub(r"[\W_]+", "", (name or "").lower())


def _copy_db(src: Path, tmp: str):
    """Copy zotero.sqlite with its write-ahead log: Zotero keeps recent changes (e.g. items saved minutes ago with the
    Connector) in zotero.sqlite-wal until it checkpoints, so the main file alone can be weeks old."""
    shutil.copy2(src, tmp)
    wal = Path(str(src) + "-wal")
    if wal.exists():
        shutil.copy2(wal, tmp + "-wal")


def collection_pdfs(project_name: str) -> list:
    """Paths of the PDFs in the Zotero collection named like the project (and its sub-collections)."""
    src = zotero_dir() / "zotero.sqlite"
    fd, tmp = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    try:
        _copy_db(src, tmp)
        conn = sqlite3.connect(tmp)
        try:
            cols = conn.execute("SELECT collectionID, collectionName, parentCollectionID FROM collections").fetchall()
            roots = {cid for cid, name, _ in cols if _key(name) == _key(project_name)}
            if not roots:
                return []
            wanted, changed = set(roots), True
            while changed:   # sub-collections
                new = {cid for cid, _, parent in cols if parent in wanted} - wanted
                wanted |= new
                changed = bool(new)
            marks = ",".join("?" * len(wanted))
            rows = conn.execute(
                "SELECT i.key, ia.path FROM itemAttachments ia JOIN items i ON i.itemID = ia.itemID "
                "WHERE ia.contentType = 'application/pdf' AND ia.path IS NOT NULL AND ("
                f" ia.parentItemID IN (SELECT itemID FROM collectionItems WHERE collectionID IN ({marks}))"
                f" OR ia.itemID IN (SELECT itemID FROM collectionItems WHERE collectionID IN ({marks})))",
                list(wanted) * 2).fetchall()
        finally:
            conn.close()
    finally:
        for f in (tmp, tmp + "-wal", tmp + "-shm"):
            try:
                os.remove(f)
            except OSError:
                pass
    paths = []
    for key, path in rows:
        p = zotero_dir() / "storage" / key / path[len("storage:"):] if path.startswith("storage:") else Path(path)
        if p.exists():
            paths.append(p)
    return paths


def wanted_pdfs(wanted: list) -> list:
    """PDFs anywhere in Zotero whose item matches a paper the project still wants (its "download manually" list:
    dicts with "title" and "doi"), by DOI or by normalised title. No collection needed: saving the paper with the
    Zotero Connector is enough."""
    dois = {(w.get("doi") or "").strip().lower() for w in wanted if w.get("doi")}
    titles = {_key(w.get("title")) for w in wanted if len(_key(w.get("title"))) >= 15}
    if not (dois or titles):
        return []
    src = zotero_dir() / "zotero.sqlite"
    fd, tmp = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    try:
        _copy_db(src, tmp)
        conn = sqlite3.connect(tmp)
        try:
            rows = conn.execute(
                "SELECT i.key, ia.path, "
                " (SELECT v.value FROM itemData d JOIN fields f ON f.fieldID = d.fieldID JOIN itemDataValues v "
                "  ON v.valueID = d.valueID WHERE d.itemID = ia.parentItemID AND f.fieldName = 'title'), "
                " (SELECT v.value FROM itemData d JOIN fields f ON f.fieldID = d.fieldID JOIN itemDataValues v "
                "  ON v.valueID = d.valueID WHERE d.itemID = ia.parentItemID AND f.fieldName = 'DOI') "
                "FROM itemAttachments ia JOIN items i ON i.itemID = ia.itemID "
                "WHERE ia.contentType = 'application/pdf' AND ia.path IS NOT NULL").fetchall()
        finally:
            conn.close()
    finally:
        for f in (tmp, tmp + "-wal", tmp + "-shm"):
            try:
                os.remove(f)
            except OSError:
                pass
    out = []
    for key, path, title, doi in rows:
        if (doi or "").strip().lower() in dois or _key(title) in titles:
            p = zotero_dir() / "storage" / key / path[len("storage:"):] if path.startswith("storage:") else Path(path)
            if p.exists():
                out.append(p)
    return out


def _hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def import_new(project_name: str, project_dir, wanted=()) -> list:
    """Copy into the project folder the Zotero PDFs that belong to the project and are not there yet (same content
    anywhere in the folder counts): those of the collection named like the project, and those of papers the
    project still wants (wanted: its "download manually" list). Returns the new paths."""
    if not enabled() or not project_name or not project_dir:
        return []
    pdfs = list(dict.fromkeys(collection_pdfs(project_name) + wanted_pdfs(list(wanted))))
    if not pdfs:
        return []
    project_dir = Path(project_dir)
    present = [p for p in project_dir.rglob("*.pdf") if ".paperkg" not in p.parts]
    have = {_hash(p) for p in present}
    # Zotero names its files "<authors> - <year> - <title>": a file of that name in the folder is the same paper
    # even when the PDF differs (another download of it), so it is not copied twice
    names = {_key(re.sub(r" \(\d+\)$", "", p.stem)) for p in present}
    target = project_dir / FOLDER
    out = []
    for p in pdfs:
        if _hash(p) in have or _key(p.stem) in names:
            continue
        target.mkdir(exist_ok=True)
        dst = target / p.name
        i = 1
        while dst.exists():
            dst = target / f"{p.stem} ({i}){p.suffix}"
            i += 1
        shutil.copy2(p, dst)
        have.add(_hash(dst))
        names.add(_key(p.stem))
        out.append(dst)
    return out
