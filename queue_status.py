"""Read-only overview of the LLM work waiting in every project (for the scheduled queue check).

For each project in projects.json: PDFs in its folder, papers done / waiting / stopped by the quota, papers added
today, and literature-layer labels still to do. Also whether the program runs (port 8765), whether it is busy and
its current notice (e.g. a used-up quota). Opens the knowledge bases read-only; changes nothing.

  python queue_status.py          table
  python queue_status.py --json   the same as JSON
"""
import json
import re
import sqlite3
import sys
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUOTA_TEXT = re.compile(r"quota|rate.?limit|limit (exceeded|reached)|too many requests|messages? / ?1 ?day", re.I)
URL = "http://127.0.0.1:8765"


def _get(path):
    try:
        with urllib.request.urlopen(URL + path, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def project_state(p: dict) -> dict:
    folder = Path(p["folder"])
    pdfs = [f for f in folder.rglob("*.pdf") if ".paperkg" not in f.parts] if folder.is_dir() else []
    out = {"name": p["name"], "pdfs": len(pdfs), "done": 0, "pending": 0, "quota_stopped": 0, "error": 0,
           "unregistered": 0, "added_today": 0, "layer_todo": 0}
    db = folder / ".paperkg" / "knowledge_base.db"
    if not db.exists():
        out["unregistered"] = len(pdfs)
        return out
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    files = conn.execute("SELECT status, note, path FROM files").fetchall()
    known = set()
    for status, note, path in files:
        known.add(Path(path or "").name)
        if status == "done":
            out["done"] += 1
        elif status == "pending":
            out["pending"] += 1
        elif status == "error":
            out["quota_stopped" if QUOTA_TEXT.search(note or "") else "error"] += 1
    out["unregistered"] = sum(1 for f in pdfs if f.name not in known)
    today = date.today().isoformat()
    try:
        out["added_today"] = conn.execute("SELECT COUNT(*) FROM papers WHERE added_at >= ?", (today,)).fetchone()[0]
    except sqlite3.Error:
        pass
    try:
        for (js,) in conn.execute("SELECT json FROM segments"):
            if not (json.loads(js or "{}") or {}).get("complete"):
                out["layer_todo"] += 1
    except sqlite3.Error:
        pass                         # no literature layer yet
    out["waiting"] = out["pending"] + out["quota_stopped"] + out["unregistered"]
    return out


def main():
    reg = json.loads((ROOT / "projects.json").read_text(encoding="utf-8"))
    rows = [project_state(p) for p in reg["projects"]]
    for r in rows:
        r.setdefault("waiting", r["pending"] + r["quota_stopped"] + r["unregistered"])
    server = _get("/api/projects")
    folder = _get("/api/folder") if server else None
    state = {"server_running": server is not None, "busy": (server or {}).get("busy"),
             "current": reg.get("current"), "notice": (folder or {}).get("notice", ""),
             "projects": rows}
    if "--json" in sys.argv:
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return
    print(f"server running: {state['server_running']}, busy: {state['busy']}, current: {state['current']}")
    print(f"notice: {state['notice'] or '-'}")
    print(f"{'project':<28}{'pdfs':>5}{'done':>6}{'wait':>6}{'quota':>6}{'err':>5}{'new':>5}{'today':>7}{'layer':>7}")
    for r in rows:
        print(f"{r['name']:<28}{r['pdfs']:>5}{r['done']:>6}{r['pending']:>6}{r['quota_stopped']:>6}{r['error']:>5}"
              f"{r['unregistered']:>5}{r['added_today']:>7}{r['layer_todo']:>7}")


if __name__ == "__main__":
    main()
