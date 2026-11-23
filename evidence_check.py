"""Check that every sentence the LLM quotes as evidence is really in the paper, and drop what is made up.

The extraction asks the LLM for one verbatim sentence per entity mention and per relation (extractor.py). locate.py
finds it in the PDF for highlighting; when it was not found, the old behaviour kept the claim and only jumped to the
page. Here every quote gets a match score:

  match = share of the quote's content words (not "the", "of" ...) found in order in the paper, around the
          longest run it shares with a page (a page is joined with the next one, for sentences over a page break)

  grounded     match >= GROUNDED    the sentence is in the paper (apart from line breaks, ligatures, OCR noise)
  weak         FABRICATED <= match < GROUNDED   kept, but marked as weakly supported in the graph
  fabricated   match < FABRICATED   the paper does not contain the sentence: the claim is dropped

Thresholds from the test on the 2,556 quotes of the project "Amine OH reactions" (2026-11-23): quotes of the paper
itself: none fabricated, 12 weak (ligatures lost by the PDF, a sentence over a page break); 300 quotes checked
against another paper: median 0.12, 298 below 0.5; 200 sentences made of half a real quote and half invented text:
median 0.56, 51 fabricated, 136 weak, 13 grounded. When the text layer glues words together, letters are compared
instead of words (minimum shared run of 10 characters).

New papers (pipeline.ingest): relations and entity mentions with a fabricated quote are dropped before they reach the
knowledge base; an entity left with no mention and no relation in that paper is dropped too. The dropped items stay
in the paper's metadata ("dropped_unsupported").
Papers processed before: audit() grades their stored quotes again (read-only); purge() removes the fabricated ones
of the current knowledge base and marks the weak ones (the "Check evidence" panel).
"""
import difflib
import json

import kb
import locate

GROUNDED = 0.7
FABRICATED = 0.5
STOP = set("""a an the of and or in on at to for from by with as is are was were be been being this that these those
it its which who whom whose than then there their them they we our us not no but if so such into onto over under
between both each other also can could may might will would should has have had do does did more most less""".split())


def grade(match: float) -> str:
    return "grounded" if match >= GROUNDED else "weak" if match >= FABRICATED else "fabricated"


def _coverage(tokens: list, q: list) -> float:
    """Share of the quote's content words matched in order within the stretch of `tokens` around their longest
    common run: tolerates a formula, footnote mark or running head inside a sentence, not a different sentence."""
    sm = difflib.SequenceMatcher(None, tokens, q, autojunk=False)
    m = sm.find_longest_match(0, len(tokens), 0, len(q))
    if m.size == 0:
        return 0.0
    lo = max(0, m.a - m.b - 40)
    hi = min(len(tokens), m.a + (len(q) - m.b) + 40)
    hit = [False] * len(q)
    for b in difflib.SequenceMatcher(None, tokens[lo:hi], q, autojunk=False).get_matching_blocks():
        for j in range(b.b, b.b + b.size):
            hit[j] = True
    content = [j for j, t in enumerate(q) if t not in STOP and len(t) > 2] or list(range(len(q)))
    return sum(hit[j] for j in content) / len(content)


def _char_coverage(text: str, q: str) -> float:
    """Character-level coverage, for PDFs whose text layer glues words together ("adoptedtosimulatedaily")."""
    sm = difflib.SequenceMatcher(None, text, q, autojunk=False)
    m = sm.find_longest_match(0, len(text), 0, len(q))
    if m.size < 20:
        return 0.0
    lo, hi = max(0, m.a - m.b - 200), min(len(text), m.a + (len(q) - m.b) + 200)
    return sum(b.size for b in difflib.SequenceMatcher(None, text[lo:hi], q, autojunk=False).get_matching_blocks()
               if b.size >= 10) / len(q)


def match_of(index: "locate.PdfIndex", quote: str, page_hint: int) -> float:
    """Best coverage of the quote over the pages of the PDF; page_hint (1-based) only sets the search order."""
    q = locate._tokens(quote or "")
    if not q:
        return 0.0
    n = len(index.pages)
    words = [[w[0] for w in pg["words"]] for pg in index.pages]
    best = 0.0
    seen = set()
    order = [p for p in [page_hint - 1, page_hint - 2, page_hint] + list(range(n)) if 0 <= p < n]
    for p in order:
        if p in seen:
            continue
        seen.add(p)
        best = max(best, _coverage(words[p] + (words[p + 1] if p + 1 < n else []), q))
        if best >= 0.98:
            break
    if best < GROUNDED:      # words glued together in the text layer: compare the letters instead
        qs = "".join(q)
        for p in dict.fromkeys(order):
            best = max(best, _char_coverage("".join(words[p] + (words[p + 1] if p + 1 < n else [])), qs))
            if best >= GROUNDED:
                break
    return best


def score_mentions(pdf_path, mentions: list):
    """Add loc["match"] and loc["evidence"] (grounded / weak / fabricated) to mentions from locate_mentions."""
    index = locate.index_for(pdf_path)
    for m in mentions:
        page = m["loc"].get("page", 0) + 1
        m["loc"]["match"] = round(match_of(index, m["quote"], page), 3)
        m["loc"]["evidence"] = grade(m["loc"]["match"])
    return mentions


def drop_unsupported(meta: dict, mentions: list, node_id) -> tuple[dict, list, list]:
    """For a new paper: remove relations and entity mentions whose quote is fabricated (scored mentions)."""
    fake = {m["ref"] for m in mentions if m["loc"].get("evidence") == "fabricated"}
    dropped, keep_rel = [], []
    for r in meta.get("relations", []):
        ref = locate.edge_ref(node_id(r["source_type"], r["source"]), r["relation"], node_id(r["target_type"], r["target"]))
        if r.get("evidence") and ref in fake:
            dropped.append({"kind": "relation", "item": f"{r['source']} --{r['relation']}--> {r['target']}",
                            "quote": r["evidence"], "page": r.get("page")})
        else:
            keep_rel.append(r)
    for m in mentions:
        if m["loc"].get("evidence") == "fabricated" and "|" not in m["ref"]:
            dropped.append({"kind": "mention", "item": m["ref"], "quote": m["quote"], "page": m["loc"].get("page", 0) + 1})
    kept = [m for m in mentions if m["loc"].get("evidence") != "fabricated"]
    # an entity whose every mention was fabricated and that is in no kept relation goes too
    supported = {m["ref"] for m in kept}
    for r in keep_rel:
        supported |= {node_id(r["source_type"], r["source"]), node_id(r["target_type"], r["target"])}
    mentioned = {node_id(m["entity_type"], m["entity"]) for m in meta.get("entity_mentions", [])}
    keep_ent = []
    for e in meta.get("entities", []):
        eid = node_id(e["type"], e["name"])
        if eid in mentioned and eid not in supported:
            dropped.append({"kind": "entity", "item": eid, "quote": "", "page": None})
        else:
            keep_ent.append(e)
    meta = dict(meta, relations=keep_rel, entities=keep_ent,
                entity_mentions=[m for m in meta.get("entity_mentions", [])
                                 if node_id(m["entity_type"], m["entity"]) in supported],
                dropped_unsupported=dropped)
    return meta, kept, dropped


# ---------------------------------------------------------------- papers processed before

def audit(progress=None) -> dict:
    """Grade every stored quote of the current knowledge base again (opens each PDF once; changes nothing)."""
    out = {"papers": [], "quotes": 0, "grounded": 0, "weak": 0, "fabricated": 0, "thresholds":
           {"grounded": GROUNDED, "fabricated": FABRICATED}}
    with kb._connect() as conn:
        papers = conn.execute("SELECT p.id, p.title, f.path FROM papers p JOIN files f ON f.hash = p.file_hash").fetchall()
        for i, p in enumerate(papers):
            if progress:
                progress(f"Checking evidence sentences: paper {i + 1} / {len(papers)}")
            try:
                index = locate.index_for(p["path"])
            except Exception as e:                      # PDF moved or unreadable
                out["papers"].append({"paper_id": p["id"], "title": p["title"], "error": str(e)[:200], "items": []})
                continue
            items = []
            for m in conn.execute("SELECT rowid, ref, quote, loc_json FROM mentions WHERE paper_id=?", (p["id"],)):
                loc = json.loads(m["loc_json"] or "{}")
                score = match_of(index, m["quote"], (loc.get("page") or 0) + 1)
                g = grade(score)
                out["quotes"] += 1
                out[g] += 1
                if g != "grounded":
                    items.append({"rowid": m["rowid"], "ref": m["ref"], "kind": "relation" if "|" in m["ref"] else "mention",
                                  "grade": g, "quote": m["quote"], "match": round(score, 2),
                                  "page": (loc.get("page") or 0) + 1})
            n = conn.execute("SELECT COUNT(*) FROM mentions WHERE paper_id=?", (p["id"],)).fetchone()[0]
            out["papers"].append({"paper_id": p["id"], "title": p["title"], "quotes": n, "items": items})
    return out


def purge(report: dict) -> dict:
    """Apply an audit: remove fabricated quotes (and a relation edge of that paper when no quote of it is left),
    mark weak quotes in their loc_json. Nodes left without any edge are removed as in kb._remove_paper."""
    done = {"relations_removed": 0, "mentions_removed": 0, "marked_weak": 0}
    with kb._lock, kb._connect() as conn:
        for p in report["papers"]:
            fake = [b for b in p["items"] if b["grade"] == "fabricated"]
            for b in p["items"]:
                if b["grade"] == "weak":
                    row = conn.execute("SELECT loc_json FROM mentions WHERE rowid=?", (b["rowid"],)).fetchone()
                    if row:
                        loc = dict(json.loads(row["loc_json"] or "{}"), match=b["match"], evidence="weak")
                        conn.execute("UPDATE mentions SET loc_json=? WHERE rowid=?", (json.dumps(loc), b["rowid"]))
                        done["marked_weak"] += 1
            for b in fake:
                conn.execute("DELETE FROM mentions WHERE rowid=? AND paper_id=?", (b["rowid"], p["paper_id"]))
                if b["kind"] == "mention":
                    done["mentions_removed"] += 1
                    continue
                if conn.execute("SELECT 1 FROM mentions WHERE ref=? AND paper_id=?", (b["ref"], p["paper_id"])).fetchone():
                    continue             # another quote of the same triple in this paper is still there
                s, rel, t = b["ref"].split("|")
                conn.execute("DELETE FROM edges WHERE source=? AND relation=? AND target=? AND paper_id=?",
                             (s, rel, t, p["paper_id"]))
                conn.execute("DELETE FROM edge_refs WHERE source=? AND relation=? AND target=? AND paper_id=?",
                             (s, rel, t, p["paper_id"]))
                conn.execute("DELETE FROM links WHERE ref=? AND paper_id=?", (b["ref"], p["paper_id"]))
                done["relations_removed"] += 1
            if fake:
                row = conn.execute("SELECT metadata_json FROM papers WHERE id=?", (p["paper_id"],)).fetchone()
                meta = json.loads(row["metadata_json"])
                meta.setdefault("dropped_unsupported", []).extend(
                    {"kind": b["kind"], "item": b["ref"], "quote": b["quote"], "page": b["page"]} for b in fake)
                conn.execute("UPDATE papers SET metadata_json=? WHERE id=?",
                             (json.dumps(meta, ensure_ascii=False), p["paper_id"]))
        conn.execute("""DELETE FROM nodes WHERE id NOT IN (SELECT source FROM edges)
                        AND id NOT IN (SELECT target FROM edges) AND id NOT IN (SELECT id FROM papers)""")
        kb.changes["n"] += 1
    return done
