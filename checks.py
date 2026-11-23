"""The "Checks" tab: deterministic verification of the current project, kept in <project>/.paperkg/checks/.

  evidence.json        evidence_check.audit(): is every quoted sentence in its PDF (grounded / weak / fabricated)
  kg_rules.json        kg_rules.run(): rules K1-K5 over every relation (numbers, species, evidence, names, quote)
  reproductions.json   reproduction of paper results by code (written by examples/verify_reactions.py, layer 5),
                       keyed by approach, so the Approaches tab can show which approaches are reproduced
  reactions.json       layers 1-4 of examples/verify_reactions.py for generated reactions (amine + OH)

run() is called after each processing run (pipeline.finish_when_idle) and by the "Run checks" button; it only reads
the knowledge base. apply_evidence() is the only step that changes it: it removes fabricated quotes (and relations
left with no quote) and marks weak ones; it needs the button and a confirmation in the UI.
"""
import json
import threading
import time

import evidence_check
import kg_rules

status = {"text": "", "running": False}
_lock = threading.Lock()


def _read(name: str):
    p = kg_rules.checks_dir() / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(name: str, data):
    (kg_rules.checks_dir() / name).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def run():
    """Evidence audit + relation rules (read-only; about 10 s for 50 papers)."""
    if not _lock.acquire(blocking=False):
        return
    status["running"] = True
    try:
        ev = evidence_check.audit(progress=lambda t: status.update(text=t))
        ev["at"] = time.strftime("%Y-%m-%d %H:%M")
        _write("evidence.json", ev)
        kg = kg_rules.run(progress=lambda t: status.update(text=t))
        kg["at"] = ev["at"]
        _write("kg_rules.json", kg)
    finally:
        status.update(text="", running=False)
        _lock.release()


def apply_evidence() -> dict:
    """Remove fabricated quotes and mark weak ones, from the last audit; then check again."""
    ev = _read("evidence.json")
    if not ev:
        raise ValueError("Run the checks first")
    done = evidence_check.purge(ev)
    run()
    return done


def summary() -> dict:
    """Everything the Checks tab shows."""
    ev = _read("evidence.json")
    if ev:
        ev = dict(ev, papers=[p for p in ev["papers"] if p.get("items") or p.get("error")])
    return {"status": status, "evidence": ev, "rules": _read("kg_rules.json"),
            "reproductions": _read("reproductions.json"), "reactions": _read("reactions.json")}


def by_approach() -> dict:
    """approach name -> its reproductions (for the Approaches tab)."""
    rep = _read("reproductions.json") or {}
    out = {}
    for r in rep.get("items", []):
        for a in r.get("approaches", []):
            out.setdefault(a, []).append(r)
    return out
