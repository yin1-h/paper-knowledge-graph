"""steptrace: trace a method step to where its details are: papers often describe a step briefly ("rate constants were
calculated with variational transition state theory [12]") and leave the details to the work they cite. For each
step of a method (extractor: methods[].steps), this module follows the sentence-level citation graph:

  hop 0  the sentences of the paper that describe the step (word overlap with the step and the method name, in
         body sections: methods, model, results ...), and the works these sentences and their neighbours cite
         (citations.py stores every citing sentence; segments._same_sentence matches the two parsers' text)
  hop 1  in a cited work that is in the knowledge base: its sentences that describe the step, and what they cite
  hop 2  the same once more

Works cited for the step that are not in the knowledge base are listed as missing; with add_missing=True they go
on the project's "download manually" list (discover.py), which the Zotero import (zotero_import.py) and the
automatic processing then pick up. Citations typed usesMethodIn / usesDataFrom / extends (CiTO) come first: there
the details usually are. No LLM request; only the stored structure and citations are read.
"""
import re

import content_labels
import kb
import segments

FOLLOW_FIRST = ("usesMethodIn", "usesDataFrom", "extends", "usesConclusionsFrom")
NOT_BODY = {"doco:Bibliography", "doco:FrontMatter", "doco:BackMatter", "deo:Acknowledgements",
            "deo:AuthorContribution"}
STOP = set("the and for with from that this were was are using used use into onto their which these those then than "
           "each all its our were been has have had not can also both such per via based".split())
MIN_SCORE = 0.35   # share of the step's words a sentence must contain
PER_HOP = 3        # sentences kept per paper and hop


def _words(text):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", (text or "").lower()) if w not in STOP}


def describing_sentences(pid, query, k=PER_HOP, min_score=MIN_SCORE) -> list:
    """The k body sentences of a paper that share most words with the query (a step and its method):
    [{"para", "sent", "text", "section", "page", "score"}] best first (method paragraphs earlier when labelled)."""
    st = kb.get_structure(pid) or {}
    q = _words(query)
    if not q or not st.get("paragraphs"):
        return []
    secs = st.get("sections") or []
    out = []
    for p in st["paragraphs"]:
        if p["kind"] != "paragraph" or p["section"] is None or p["section"] >= len(secs):
            continue
        sec = secs[p["section"]]
        if set(sec.get("roles") or []) & NOT_BODY:
            continue
        for i, text in enumerate(segments._para_sentences(p), 1):
            score = len(q & _words(text)) / len(q)
            if score >= min_score:
                out.append({"para": p["n"], "sent": i, "text": text, "section": sec.get("title", ""),
                            "page": (min(x["page"] for x in p["parts"]) + 1) if p.get("parts") else None,
                            "score": round(score, 2)})
    # labelled papers (content_labels.py): sentences in paragraphs on steps and settings come earlier
    return content_labels.prefer_method(pid, st, sorted(out, key=lambda s: -s["score"]))[:k]


def cited_by(pid, sentence) -> list:
    """The works a sentence of the paper cites, also through its neighbours in the paragraph:
    [{"ref": reference dict, "cito": [...], "via": "sentence" | "nearby"}], typed method / data citations first."""
    paper = kb.get_paper(pid)
    st = kb.get_structure(pid) or {}
    refs = paper["metadata"].get("references") or [] if paper else []
    para = next((p for p in st.get("paragraphs", []) if p["n"] == sentence["para"]), None)
    sents = segments._para_sentences(para) if para else []
    k = sentence["sent"] - 1
    texts = [(sentence["text"], "sentence")] + [(sents[j], "nearby") for j in (k - 1, k + 1) if 0 <= j < len(sents)]
    out, seen = [], set()
    for text, how in texts:
        for ref in refs:
            if not ref.get("title") or ref["title"] in seen:
                continue
            hits = [c for c in ref.get("contexts") or [] if segments._same_sentence(text, c.get("text"))]
            if hits:
                seen.add(ref["title"])
                out.append({"ref": ref, "cito": sorted({t for c in hits for t in c.get("cito") or []}), "via": how})
    first = lambda c: (not any(t in FOLLOW_FIRST for t in c["cito"]), c["via"] != "sentence")
    return sorted(out, key=first)


def _paper_of(ref):
    import pipeline   # DOI first, then title, then the title without spaces and punctuation
    return pipeline._paper_of_ref(ref)


def _ref_info(ref):
    return {"title": ref.get("title"), "year": ref.get("year"), "doi": ref.get("doi") or ""}


def trace_step(pid, step, method="", hops=2, _seen=None, k=PER_HOP, min_score=MIN_SCORE) -> dict:
    """Where the details of a step are: {"paper", "sentences": [...], "cites": [{"work", "cito", "via",
    "in_kb", "next": <the same for the cited work> | None}], "missing": [works not in the knowledge base]}."""
    seen = _seen if _seen is not None else {pid}
    paper = kb.get_paper(pid)
    sentences = describing_sentences(pid, f"{step} {method}", k, min_score)
    node = {"paper": paper["title"] if paper else pid, "paper_id": pid, "sentences": sentences, "cites": [],
            "missing": []}
    for s in sentences:
        for c in cited_by(pid, s):
            info = {**_ref_info(c["ref"]), "cito": c["cito"], "via": c["via"], "from_sentence": s["text"][:200]}
            if any(x.get("title") == info["title"] for x in node["cites"]):
                continue
            target = _paper_of(c["ref"])
            info["in_kb"] = bool(target)
            info["next"] = None
            if target and hops > 0 and target["id"] not in seen:
                seen.add(target["id"])
                info["next"] = trace_step(target["id"], step, method, hops - 1, seen, k, min_score)
            elif not target:
                node["missing"].append(_ref_info(c["ref"]) | {"cito": c["cito"]})
            node["cites"].append(info)
    return node


def trace_method(pid, method_name, hops=2, add_missing=False) -> dict:
    """Every step of a method of the paper (the first method whose name contains method_name), traced."""
    paper = kb.get_paper(pid)
    methods = paper["metadata"].get("methods") or [] if paper else []
    m = next((x for x in methods if method_name.lower() in (x.get("name") or "").lower()), None)
    if not m:
        return {"error": f"no method '{method_name}' in this paper",
                "methods": [x.get("name") for x in methods]}
    steps = m.get("steps") or [m.get("key_idea") or m.get("description") or m["name"]]
    out = {"paper": paper["title"], "method": m["name"], "steps": []}
    missing = {}
    for step in steps:
        t = trace_step(pid, step, m["name"], hops)
        out["steps"].append({"step": step, **t})
        stack = [t]
        while stack:   # missing works of every hop
            n = stack.pop()
            for w in n["missing"]:
                missing.setdefault((w["doi"] or w["title"] or "").lower(), w)
            stack += [c["next"] for c in n["cites"] if c.get("next")]
    out["missing"] = list(missing.values())
    if add_missing and out["missing"]:
        import discover
        for w in out["missing"]:
            discover.add_manual({"key": (w["doi"] or w["title"]).lower(), "title": w["title"], "doi": w["doi"],
                                 "year": w.get("year") or "", "venue": "", "link": f"https://doi.org/{w['doi']}"
                                 if w["doi"] else ""}, reason=f"cited for a method step ({', '.join(w['cito']) or 'cited'})")
    return out
