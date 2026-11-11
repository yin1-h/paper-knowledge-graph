"""Zotero as the library that manages the papers: every project has a Zotero collection of the same name, and every
paper of the project is an item in it (metadata only; the PDF stays in the project folder and the item links to it).

Through the Zotero Web API (api.zotero.org, needs ZOTERO_API_KEY with library and write access, and ZOTERO_USER_ID,
both in .env); Zotero desktop shows the changes after its next sync. The local Zotero database is never written:
it is in use while Zotero runs, and writing into it can corrupt the library.

  ensure_collection(name)   the project's collection (created when missing)
  sync_project(name)        every paper of the knowledge base that is not in the collection yet becomes an item,
                            with a link to its PDF ("PDF in project folder", a file:// link attachment)
  add_candidates(items)     papers chosen in "Find papers" that could not be downloaded: items without a file, so
                            they can be completed in Zotero (Find Full Text, or the Connector on the publisher page);
                            zotero_import.py then copies the PDF into the project

Items are matched by DOI, else by normalised title, so nothing is added twice.
"""
import os
import re
from pathlib import Path

import requests

import kb

API = "https://api.zotero.org"
TIMEOUT = 30
_collections = {}   # name key -> collection key (this run)


def enabled() -> bool:
    return bool(os.environ.get("ZOTERO_API_KEY", "").strip() and os.environ.get("ZOTERO_USER_ID", "").strip())


def _base():
    return f"{API}/users/{os.environ['ZOTERO_USER_ID'].strip()}"


def _headers():
    return {"Zotero-API-Key": os.environ["ZOTERO_API_KEY"].strip(), "Zotero-API-Version": "3"}


def _key(text):
    return re.sub(r"[\W_]+", "", (text or "").lower())


def _get_all(path, params=None):
    """All results of a list request (the API returns at most 100 per page)."""
    out, start = [], 0
    while True:
        r = requests.get(_base() + path, headers=_headers(), params={**(params or {}), "limit": 100, "start": start},
                         timeout=TIMEOUT)
        r.raise_for_status()
        page = r.json()
        out += page
        if len(page) < 100:
            return out
        start += 100


def ensure_collection(name: str) -> str | None:
    """Key of the Zotero collection named like the project (case and spaces ignored); created when missing."""
    if not enabled() or not name:
        return None
    k = _key(name)
    if k in _collections:
        return _collections[k]
    for c in _get_all("/collections"):
        if _key(c["data"]["name"]) == k:
            _collections[k] = c["key"]
            return c["key"]
    r = requests.post(_base() + "/collections", headers=_headers(), json=[{"name": name}], timeout=TIMEOUT)
    r.raise_for_status()
    created = r.json().get("successful", {}).get("0", {})
    _collections[k] = created.get("key")
    return _collections[k]


def _existing(collection):
    """DOIs and title keys of the items in the collection."""
    dois, titles = set(), set()
    for it in _get_all(f"/collections/{collection}/items/top"):
        d = it["data"]
        if d.get("DOI"):
            dois.add(d["DOI"].strip().lower())
        titles.add(_key(d.get("title")))
    return dois, titles


def _creators(authors):
    out = []
    for a in authors or []:
        name = a.get("name") if isinstance(a, dict) else str(a)
        parts = (name or "").strip().split()
        if not parts:
            continue
        out.append({"creatorType": "author", "lastName": parts[-1], "firstName": " ".join(parts[:-1])}
                   if len(parts) > 1 else {"creatorType": "author", "name": parts[0]})
    return out


def _item(meta, collection):
    venue = meta.get("venue") or ""
    arxiv = meta.get("arxiv_id") or ""
    kind = "preprint" if arxiv and not meta.get("doi") else "journalArticle"
    it = {"itemType": kind, "title": meta.get("title") or "", "creators": _creators(meta.get("authors")),
          "date": str(meta.get("year") or ""), "DOI": meta.get("doi") or "", "url": meta.get("url") or "",
          "collections": [collection], "tags": [{"tag": "Paper KG"}]}
    if kind == "journalArticle":
        it["publicationTitle"] = venue
    else:
        it["repository"] = "arXiv"
        it["archiveID"] = f"arXiv:{arxiv}" if arxiv else ""
    if not it["DOI"]:
        it.pop("DOI")
    return it


def _post(items):
    """Create items (50 per request); returns the keys in order (None where one failed)."""
    keys = []
    for i in range(0, len(items), 50):
        r = requests.post(_base() + "/items", headers=_headers(), json=items[i:i + 50], timeout=TIMEOUT)
        r.raise_for_status()
        ok = r.json().get("successful", {})
        keys += [ok.get(str(j), {}).get("key") for j in range(len(items[i:i + 50]))]
    return keys


def _link_pdf(parent, path: Path):
    """A link attachment to the PDF in the project folder (the file stays there, no Zotero storage is used)."""
    att = {"itemType": "attachment", "linkMode": "linked_url", "title": "PDF in project folder",
           "url": path.resolve().as_uri(), "parentItem": parent, "contentType": "application/pdf",
           "tags": [{"tag": "Paper KG"}]}
    requests.post(_base() + "/items", headers=_headers(), json=[att], timeout=TIMEOUT).raise_for_status()


def sync_project(name: str) -> int:
    """Add the knowledge base's papers that are not in the project's collection yet. Returns how many."""
    if not enabled() or not kb.DB_PATH:
        return 0
    collection = ensure_collection(name)
    if not collection:
        return 0
    dois, titles = _existing(collection)
    todo = []
    for p in kb.list_papers():
        paper = kb.get_paper(p["id"])
        meta = paper["metadata"]
        doi = (meta.get("doi") or "").strip().lower()
        if (doi and doi in dois) or _key(meta.get("title")) in titles:
            continue
        f = kb.get_file(paper["file_hash"])
        todo.append((meta, Path(f["path"]) if f and f.get("path") else None))
    if not todo:
        return 0
    keys = _post([_item(meta, collection) for meta, _ in todo])
    for key, (_, path) in zip(keys, todo):
        if key and path and path.exists():
            try:
                _link_pdf(key, path)
            except requests.RequestException:
                pass
    return sum(1 for k in keys if k)


def add_candidates(name: str, items: list) -> int:
    """Papers from "Find papers" (discover.py items) as Zotero items without a file. Returns how many were added."""
    if not enabled() or not items:
        return 0
    collection = ensure_collection(name)
    if not collection:
        return 0
    dois, titles = _existing(collection)
    new = [i for i in items if not ((i.get("doi") or "").lower() in dois and i.get("doi")) and
           _key(i.get("title")) not in titles]
    if not new:
        return 0
    return sum(1 for k in _post([_item(i, collection) for i in new]) if k)
