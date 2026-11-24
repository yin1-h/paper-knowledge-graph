"""Daily automatic download of the papers the "📥 To download" tab recommends, then processing.

Once a day (from DAILY_HOUR on, while the program runs) for the current project:
  1. budget = per_day, but only as many as keep the processing queue at most max_waiting papers long (the LLM quota
     processes about 60 papers a day; a longer queue only waits) and nothing while the quota is used up
  2. candidates: first the `search` best new papers of a web search with the project's research question (last
     `search_years` years, no LLM), then discover.recommended(), best first (new approaches, the download list,
     missing method details); a paper the automatic download tried before is not tried again
  3. discover.download_one: the publishers' APIs (Elsevier, Wiley, Springer Nature; subscribed papers from the
     university network or VPN), then open-access PDFs (the paper's own links, Unpaywall, Semantic Scholar, arXiv,
     ACL, OpenAlex, CORE); the PDF is kept only when its first pages carry the paper's title. A paper without a free PDF
     goes on the download list (and into the project's Zotero collection), as with the button
  4. the downloaded PDFs are queued for processing (pipeline.update "now")
No site's robot protection is bypassed: a PDF behind a login or a bot check is reported as not downloadable.

Switch and numbers: the box at the top of the To download tab (stored in autodownload.json in the program folder).
History per project: <project>/.paperkg/autodownload.json (date, budget, each paper with the reason it was chosen
and the result).
"""
import json
import threading
import time
from datetime import date, datetime
from pathlib import Path

import kb

SETTINGS = Path("autodownload.json")          # in the program folder (the working directory)
DEFAULTS = {"enabled": True, "per_day": 5, "max_waiting": 10, "hour": 6, "search": 2, "search_years": 2}
CHECK_S = 1800
status = {"running": False, "text": ""}
_lock = threading.Lock()


def settings() -> dict:
    try:
        return {**DEFAULTS, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return dict(DEFAULTS)


def save_settings(new: dict) -> dict:
    s = settings()
    s["enabled"] = bool(new.get("enabled", s["enabled"]))
    for key, lo, hi in (("per_day", 0, 50), ("max_waiting", 0, 200), ("hour", 0, 23), ("search", 0, 20),
                        ("search_years", 0, 30)):
        if key in new:
            s[key] = max(lo, min(hi, int(new[key])))
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


def _log_path() -> Path:
    return Path(kb.DB_PATH).resolve().parent / "autodownload.json"


def history() -> list:
    try:
        return json.loads(_log_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def _save_history(runs: list):
    _log_path().write_text(json.dumps(runs[-200:], indent=1, ensure_ascii=False), encoding="utf-8")


def ran_today(runs=None) -> bool:
    today = date.today().isoformat()
    return any(r["date"].startswith(today) and r.get("kind") == "daily" for r in (runs or history()))


def _search_new(s: dict, run: dict) -> list:
    """Web search with the project's research question(s) (segments.project_goal; no LLM: the program's own search
    over Semantic Scholar, OpenAlex, arXiv and Crossref, ranked by meaning): the `search` most relevant papers of the
    last `search_years` years that are not in the project, marked important ones first."""
    import discover
    import segments
    if not s.get("search"):
        return []
    goal = [q.lstrip("- ").strip() for q in segments.project_goal().splitlines() if q.strip()]
    if not goal:
        run["search"] = "no research question in this project (ask one in the Question box to enable the search)"
        return []
    year_from = date.today().year - s["search_years"] if s.get("search_years") else None
    found = []
    for q in goal[:2]:
        status["text"] = "Searching the web for new papers on the project's question…"
        try:
            res = discover.search(q, year_from=year_from)["results"]
        except Exception as e:
            run["search"] = f"search failed: {type(e).__name__}: {str(e)[:120]}"
            continue
        for r in res:
            if r.get("in_project") or r.get("relevance", 0) < discover.RELEVANT:
                continue
            r["reasons"] = [f"new paper found by the daily search for the project's question "
                            f"(relevance {r.get('relevance', 0):.2f}{', ' + r['important'] if r.get('important') else ''})"]
            found.append(r)
    found.sort(key=lambda r: (not r.get("important"), -r.get("relevance", 0)))
    seen, out = set(), []
    for r in found:
        if r["key"] not in seen:
            seen.add(r["key"])
            out.append(r)
    run["search_found"] = len(out)
    return out[: s["search"]]


def run_once(kind="daily") -> dict:
    """One automatic download for the current project (kind "daily" from the loop, "manual" from Run now)."""
    import discover
    import pipeline
    if not kb.DB_PATH:
        return {"skipped": "no project"}
    if not _lock.acquire(blocking=False):
        return {"skipped": "already running"}
    status.update(running=True, text="Choosing papers to download…")
    try:
        s = settings()
        runs = history()
        run = {"date": datetime.now().isoformat(timespec="minutes"), "kind": kind, "items": []}
        waiting = len(pipeline.waiting_papers())
        budget = max(0, min(s["per_day"], s["max_waiting"] - waiting))
        run.update(waiting_before=waiting, budget=budget)
        if time.time() < pipeline._quota_pause["until"]:
            run["skipped"] = "the LLM quota is used up for now; nothing is downloaded until it is back"
        elif budget == 0:
            run["skipped"] = f"{waiting} papers already wait for processing (limit {s['max_waiting']})"
        else:
            # tried once is enough, except when it failed only because the computer was off the university
            # network (the publisher's API would give it from the VPN): those are tried again the next day
            tried = {i["key"] for r in runs for i in r.get("items", []) if i["ok"] or "VPN" not in i.get("reason", "")}
            todo = [r for r in _search_new(s, run) + discover.recommended() if r["key"] not in tried]
            got = []
            for r in todo:
                if len(got) >= budget or len(run["items"]) >= budget * 3:
                    break
                status["text"] = f"Downloading {len(got) + 1} / {budget}: {r['title'][:70]}"
                try:
                    res = discover.download_one(r)
                except Exception as e:                       # network error: try again another day
                    res = {"ok": False, "reason": f"{type(e).__name__}: {str(e)[:150]}"}
                run["items"].append({"key": r["key"], "title": r["title"], "doi": r.get("doi", ""),
                                     "why": r["reasons"][0] if r.get("reasons") else "", "ok": res["ok"],
                                     "path": res.get("path", ""), "url": res.get("url", ""), "reason": res.get("reason", "")})
                if res["ok"]:
                    got.append(Path(res["path"]))
            if got:
                status["text"] = "Queueing the downloaded papers for processing…"
                run["queued"] = pipeline.update("now", [pipeline.file_hash(p) for p in got])
            if not run["items"]:
                run["skipped"] = "no recommended paper left that was not tried before"
        runs.append(run)
        _save_history(runs)
        return run
    finally:
        status.update(running=False, text="")
        _lock.release()


def loop():
    """Started by app.py: once a day, from settings()["hour"] on, while the program runs."""
    time.sleep(120)
    while True:
        try:
            s = settings()
            if s["enabled"] and kb.DB_PATH and datetime.now().hour >= s["hour"] and not ran_today():
                import pipeline
                if not pipeline.busy():
                    run_once("daily")
        except Exception as e:
            print(f"Automatic download skipped ({type(e).__name__}: {str(e)[:150]})")
        time.sleep(CHECK_S)
