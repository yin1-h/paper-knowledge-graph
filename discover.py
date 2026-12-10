"""Find papers for a research task and download the open-access ones into the project folder.

Search (no LLM, about 5-15 seconds):
  - Semantic Scholar paper search (relevance ranking; SEMANTIC_SCHOLAR_API_KEY in .env avoids its shared limit)
  - OpenAlex search (broad coverage, field/year citation percentile, open-access locations)
  - OpenAlex search by meaning (as Elicit does: the whole question is embedded and compared with the embedded
    title + abstract of every work, so papers are found even when they use other words; $0.001 per search from
    the free $1-per-day budget of an OpenAlex API key)
  - arXiv (preprints, usually the newest work)
  - Crossref, journal articles of the last RECENT_DAYS days (DOIs are registered when a paper is published, so
    this finds new journal papers that OpenAlex / Semantic Scholar have not indexed yet)
Results are merged by DOI / arXiv id / title and ranked by meaning: local BGE similarity between the task and
title + abstract. Each result says whether a free PDF is known and whether it looks important:
  - top 1% by citations in its field and year (OpenAlex), or
  - many citations per year, or
  - recent paper in a leading journal (its citations cannot show importance yet)
Important papers without a free PDF are the ones to download by hand (e.g. with the university's access).

Download: first the publishers' APIs, when their keys are in .env (Elsevier: ELSEVIER_API_KEY, optional
ELSEVIER_INSTTOKEN; Wiley: WILEY_TDM_TOKEN or WILEY_API_KEY; Springer Nature: SPRINGER_API_KEY or
Springer_Meta_API_KEY). Subscribed full text needs the university network or VPN; only papers the university
licenses, for research use (see the publishers' TDM terms). Then every
known open-access PDF (publisher, repository, arXiv, Semantic Scholar; Unpaywall when UNPAYWALL_EMAIL is set in
.env) and keeps the first response that really is a PDF of this paper. Files go to
<project folder>/downloaded/; papers that cannot be downloaded are put on the "download manually" list
(manual_downloads table), which forgets a paper as soon as it is in the knowledge base.
"""
import json
import math
import os
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pymupdf
import numpy as np
import requests

import embed
import kb
from extractor import last_model
import metadata

TIMEOUT = 20
RECENT_DAYS = 120
LIMIT = 40              # results per source
SHOW = 40               # results returned to the UI
RELEVANT = 0.6          # BGE similarity task <-> title + abstract below which a result counts as off-topic
CITES_PER_YEAR = 50
TOP_VENUES = re.compile(r"^(nature|science)\b|journal of the american chemical society|angewandte|^chem$|"
                        r"proceedings of the national academy|^joule$|^matter$", re.I)
HEADERS = {"User-Agent": "PaperKG/1.0 (literature tool; open-access downloads)"}
DOWNLOAD_DIR = "downloaded"


def init_tables():
    with kb._connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS manual_downloads (
            key TEXT PRIMARY KEY, title TEXT, doi TEXT, url TEXT, year TEXT, venue TEXT, reason TEXT, added TEXT)""")


# ---------- Sources ----------

def _arxiv_id_of(doi):
    m = re.match(r"10\.48550/arxiv\.(.+)", doi or "", re.I)
    return m.group(1) if m else ""


def _item(**kw):
    item = {"title": "", "year": "", "date": "", "venue": "", "authors": "", "doi": "", "arxiv_id": "",
            "abstract": "", "citations": None, "percentile": None, "top_1_percent": None, "pdf_urls": [],
            "publisher_pdfs": [],
            "url": "", "sources": []}
    item.update({k: v for k, v in kw.items() if v not in (None, "", [])})
    item["doi"] = (item["doi"] or "").lower().replace("https://doi.org/", "")
    item["arxiv_id"] = item["arxiv_id"] or _arxiv_id_of(item["doi"])
    return item


def _authors(names):
    return (names[0] + (" et al." if len(names) > 1 else "")) if names else ""


S2_PAUSE = 120          # seconds Semantic Scholar is left out after its shared limit refused a request
_s2_blocked = {"until": 0.0}
_pace_lock = threading.Lock()
_last_call = {}


def _pace(name, seconds):
    """Wait so that requests to one service are at least `seconds` apart (across threads)."""
    with _pace_lock:
        wait = _last_call.get(name, 0) + seconds - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_call[name] = time.time()


def search_semantic_scholar(task, year_from=None):
    params = {"query": task, "limit": LIMIT, "fields": "title,year,publicationDate,venue,authors,externalIds,"
                                                       "abstract,citationCount,openAccessPdf,url"}
    if year_from:
        params["year"] = f"{year_from}-"
    headers = dict(HEADERS)
    if os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    # Without a key the limit is shared by everyone and usually answers 429: one request per second from here, one
    # retry (with a random wait, so parallel searches do not retry at the same moment), then leave Semantic Scholar
    # out for S2_PAUSE seconds instead of waiting for it in every search
    if time.time() < _s2_blocked["until"]:
        raise requests.HTTPError("429 Too Many Requests (Semantic Scholar's shared limit; skipped for a while)")
    for wait in (1.5, 0):
        _pace("Semantic Scholar", 1.1)
        r = requests.get(f"{metadata.S2}/search", params=params, headers=headers, timeout=TIMEOUT)
        if r.status_code != 429 or not wait:
            break
        time.sleep(wait + random.random())
    if r.status_code == 429 and "x-api-key" not in headers:
        _s2_blocked["until"] = time.time() + S2_PAUSE
    r.raise_for_status()
    out = []
    for p in r.json().get("data") or []:
        ext = p.get("externalIds") or {}
        pdf = (p.get("openAccessPdf") or {}).get("url")
        out.append(_item(title=p.get("title"), year=str(p.get("year") or ""), date=p.get("publicationDate"),
                         venue=p.get("venue"), authors=_authors([a["name"] for a in p.get("authors") or []]),
                         doi=ext.get("DOI"), arxiv_id=ext.get("ArXiv"), abstract=p.get("abstract"),
                         citations=p.get("citationCount"), pdf_urls=[pdf] if pdf else [], url=p.get("url"),
                         sources=["Semantic Scholar"]))
    return out


OA_FIELDS = ("id,doi,display_name,publication_year,publication_date,primary_location,best_oa_location,locations,"
             "cited_by_count,abstract_inverted_index,authorships,citation_normalized_percentile,fwci")


def _from_openalex(w, source="OpenAlex"):
    pdfs = [loc.get("pdf_url") for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or [])
            if loc.get("is_oa") and loc.get("pdf_url")]
    rank = metadata._percentile(w)
    return _item(title=w.get("display_name"), year=str(w.get("publication_year") or ""),
                 date=w.get("publication_date"),
                 venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                 authors=_authors([a["author"]["display_name"] for a in w.get("authorships") or []]),
                 doi=w.get("doi"), abstract=metadata._abstract(w.get("abstract_inverted_index")),
                 citations=w.get("cited_by_count"), percentile=rank["percentile"],
                 top_1_percent=rank["top_1_percent"], pdf_urls=list(dict.fromkeys(pdfs)), url=w.get("id"),
                 sources=[source])


def search_openalex_semantic(text, year_from=None):
    """Search by meaning (like Elicit): OpenAlex embeds title + abstract + venue of every work with
    Qwen3-Embedding-0.6B and returns the 50 nearest to the text, so a whole question or a paragraph can be the query
    and the words need not match. $0.001 per call (the free API key gives $1 per day); 1 request per second."""
    params = {"search.semantic": text[:2000], "per-page": 50, "select": OA_FIELDS}
    if year_from:
        params["filter"] = f"publication_year:>{int(year_from) - 1}"
    _pace("OpenAlex semantic", 1.05)
    r = metadata._oa("/works", params)
    if r.status_code == 429:  # per-second limit: free to retry
        time.sleep(1.5)
        r = metadata._oa("/works", params)
    r.raise_for_status()
    return [_from_openalex(w, "OpenAlex (by meaning)") for w in r.json().get("results") or []]


def search_openalex(task, year_from=None):
    params = {"search": task, "per-page": LIMIT, "select": OA_FIELDS}
    if year_from:
        params["filter"] = f"publication_year:>{int(year_from) - 1}"
    r = metadata._oa("/works", params)
    r.raise_for_status()
    return [_from_openalex(w) for w in r.json().get("results") or []]


STOP = {"a", "an", "the", "of", "for", "and", "or", "in", "on", "with", "to", "by", "using", "via", "from", "how"}


def search_arxiv(task, year_from=None):
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", task) if w.lower() not in STOP][:8]
    if not words:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    entries = []
    # all words first; if that finds (almost) nothing, any of the words (ranked by arXiv, then by meaning here)
    for joiner in (" AND ", " "):
        if joiner == " " and len(entries) >= 5:
            break
        if joiner == " ":
            time.sleep(1)  # arXiv asks for a pause between requests
        r = requests.get("https://export.arxiv.org/api/query", headers=HEADERS, timeout=TIMEOUT, params={
            "search_query": joiner.join(f"all:{w}" for w in words), "sortBy": "relevance", "max_results": LIMIT})
        r.raise_for_status()
        entries = ET.fromstring(r.content).findall("a:entry", ns)
    out = []
    for e in entries:
        aid = re.sub(r"v\d+$", "", e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1])
        published = e.findtext("a:published", "", ns)[:10]
        if year_from and published[:4] < str(year_from):
            continue
        out.append(_item(title=" ".join(e.findtext("a:title", "", ns).split()), year=published[:4],
                         date=published, venue="arXiv",
                         authors=_authors([a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)]),
                         doi=e.findtext("x:doi", "", ns), arxiv_id=aid,
                         abstract=" ".join(e.findtext("a:summary", "", ns).split()),
                         pdf_urls=[f"https://arxiv.org/pdf/{aid}"], url=f"https://arxiv.org/abs/{aid}",
                         sources=["arXiv"]))
    return out


def search_crossref_recent(task, year_from=None, recent=True):
    since = date.today() - timedelta(days=RECENT_DAYS) if recent else         date(int(year_from), 1, 1) if year_from else date(1900, 1, 1)
    r = requests.get("https://api.crossref.org/works", headers=HEADERS, timeout=TIMEOUT, params={
        "query.bibliographic": task, "rows": 20 if recent else LIMIT, "sort": "relevance",
        "filter": f"from-pub-date:{since.isoformat()},type:journal-article",
        "select": "DOI,title,container-title,published,is-referenced-by-count,abstract,author,URL,link"})
    r.raise_for_status()
    out = []
    for w in r.json()["message"]["items"]:
        parts = (w.get("published") or {}).get("date-parts", [[None]])[0]
        names = [" ".join(filter(None, [a.get("given"), a.get("family")])) for a in w.get("author") or []]
        pdfs = [x["URL"] for x in w.get("link") or [] if x.get("content-type") == "application/pdf"]
        out.append(_item(title=" ".join((w.get("title") or [""])[0].split()),
                         year=str(parts[0] or ""), date="-".join(f"{p:02d}" for p in parts if p),
                         venue=(w.get("container-title") or [""])[0], authors=_authors(names), doi=w.get("DOI"),
                         abstract=re.sub(r"<[^>]+>", " ", w.get("abstract") or "").strip(),
                         citations=w.get("is-referenced-by-count"), publisher_pdfs=pdfs, url=w.get("URL"),
                         sources=["Crossref (recent)" if recent else "Crossref"]))
    return out


def search_crossref_all(task, year_from=None):
    """All years; used only when OpenAlex cannot be asked (no titles from the main database otherwise)."""
    return search_crossref_recent(task, year_from, recent=False)


SOURCES = {"Semantic Scholar": search_semantic_scholar, "OpenAlex": search_openalex,
           "OpenAlex (by meaning)": search_openalex_semantic, "arXiv": search_arxiv,
           "Crossref (recent)": search_crossref_recent}
FALLBACK = {"Crossref": search_crossref_all}  # asked when OpenAlex fails


# ---------- Merging, ranking, flags ----------

def _keys(item):
    keys = [("title", metadata.norm_title(item["title"]))]
    if item["doi"] and not item["arxiv_id"]:
        keys.append(("doi", item["doi"]))
    if item["arxiv_id"]:
        keys.append(("arxiv", item["arxiv_id"]))
    return keys


def _merge(results):
    merged, index = [], {}
    for item in results:
        if len(metadata.norm_title(item["title"])) < 10:
            continue
        target = next((index[k] for k in _keys(item) if k in index), None)
        if target is None:
            merged.append(item)
            target = item
        else:
            for k, v in item.items():
                if k in ("pdf_urls", "publisher_pdfs"):
                    target[k] = list(dict.fromkeys(target[k] + v))
                elif k == "sources":
                    target[k] = list(dict.fromkeys(target[k] + v))
                elif k == "citations":
                    target[k] = max(filter(lambda x: x is not None, (target[k], v)), default=None)
                elif k == "venue" and target[k] == "arXiv" and v:
                    target[k] = v  # the journal version is known
                elif not target.get(k) and v:
                    target[k] = v
        for k in _keys(target):
            index[k] = target
    for item in merged:  # an arXiv id always gives a free PDF
        if item["arxiv_id"] and not any("arxiv.org" in u for u in item["pdf_urls"]):
            item["pdf_urls"].append(f"https://arxiv.org/pdf/{item['arxiv_id']}")
    return merged


def _complete_from_openalex(items):
    """Results from Crossref / Semantic Scholar / arXiv with a DOI: ask OpenAlex (50 DOIs per request) for
    open-access PDF locations and the field/year citation percentile they lack."""
    todo = {i["doi"]: i for i in items if i["doi"] and not i["arxiv_id"] and
            (not i["pdf_urls"] or i["percentile"] is None)}
    dois = list(todo)
    for k in range(0, len(dois), 50):
        r = metadata._oa("/works", {"filter": "doi:" + "|".join(dois[k:k + 50]), "per-page": 50,
                                    "select": "doi,best_oa_location,locations,citation_normalized_percentile,"
                                              "cited_by_count"})
        if r.status_code != 200:
            return
        for w in r.json().get("results") or []:
            item = todo.get((w.get("doi") or "").replace("https://doi.org/", "").lower())
            if not item:
                continue
            pdfs = [loc.get("pdf_url") for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or [])
                    if loc.get("is_oa") and loc.get("pdf_url")]
            item["pdf_urls"] = list(dict.fromkeys(pdfs + item["pdf_urls"]))
            rank = metadata._percentile(w)
            item["percentile"], item["top_1_percent"] = rank["percentile"], rank["top_1_percent"]
            item["citations"] = max(filter(lambda x: x is not None, (item["citations"], w.get("cited_by_count"))),
                                    default=None)


def _importance(item) -> str:
    """Why a paper looks important ("" if it does not)."""
    year = int(item["year"]) if str(item["year"]).isdigit() else None
    age = max(1, date.today().year - year + 1) if year else None
    if item["top_1_percent"]:
        return "top 1% by citations in its field and year"
    if age and item["citations"] and item["citations"] / age >= CITES_PER_YEAR:
        return f"about {round(item['citations'] / age)} citations per year"
    if year and date.today().year - year <= 1 and TOP_VENUES.search(item["venue"] or ""):
        return f"recent paper in {item['venue']}"
    return ""


def _in_project():
    with kb._connect() as conn:
        rows = conn.execute("SELECT title, doi FROM papers").fetchall()
    return {metadata.norm_title(r["title"]) for r in rows}, {(r["doi"] or "").lower() for r in rows if r["doi"]}


def _search_sources(task, year_from, sources=SOURCES):
    """All sources at the same time: (results, {source: error}). If OpenAlex fails, Crossref is searched over
    all years instead (otherwise only arXiv and the last months of journals would be left)."""
    results, errors = [], {}
    with ThreadPoolExecutor(len(sources)) as pool:
        futures = {name: pool.submit(SOURCES[name], task, year_from) for name in sources}
        for name, f in futures.items():
            try:
                results += f.result()
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {str(e)[:120]}"
    if "OpenAlex" in errors:
        try:
            results += FALLBACK["Crossref"](task, year_from)
        except Exception as e:
            errors["Crossref"] = f"{type(e).__name__}: {str(e)[:120]}"
    return results, errors


def _text(i):
    return f"{i['title']}. {i['abstract'][:400]}"  # title + start of the abstract (short: fast on the CPU)


def _rank(items, question, prefilter=0, also=()):
    """Similarity of every item to the question (BGE). With prefilter, titles alone are compared first and only
    the best `prefilter` items are compared with title + abstract (embedding hundreds of abstracts is slow).
    also: more specific readings of the question; an item counts as relevant if it matches any of them."""
    if not items:
        return items
    qv = embed.encode_query(question)
    readings = [qv] + [embed.encode_query(a) for a in also]
    best = lambda vecs: np.max(np.stack([vecs @ v for v in readings]), axis=0)
    if prefilter and len(items) > prefilter:
        sims = best(embed.encode([i["title"] for i in items]))
        items = [i for _, i in sorted(zip(sims.tolist(), items), key=lambda x: -x[0])[:prefilter]]
    vecs = embed.encode([_text(i) for i in items])
    for i, v, s in zip(items, vecs, best(vecs).tolist()):
        i["relevance"], i["_vec"] = round(float(s), 3), v
    return items


def _template_search(plan, year_from, results, errors, on_status=lambda text: None):
    """The boolean queries of a question template (question.py) on OpenAlex: (names of A) AND (names of B), where
    the names come from the ontology terms the concepts are linked to plus the LLM's synonyms."""
    for k, q in enumerate(plan.get("boolean") or []):
        on_status(f"Searching with the template ({k + 1}/{len(plan['boolean'])}): {q[:90]}")
        try:
            results.extend(search_openalex(q, year_from))
        except Exception as e:
            errors.setdefault("OpenAlex (template)", f"{type(e).__name__}: {str(e)[:120]}")


def search(task: str, year_from=None, plan=None) -> dict:
    """Search all sources at the same time; returns {results, errors}. plan: the compiled question template
    (question.compile_queries), whose boolean queries are searched too and whose sentence also ranks."""
    task = task.strip()
    results, errors = _search_sources(task, year_from)
    if plan:
        _template_search(plan, year_from, results, errors)
    items = _merge(results)
    try:
        _complete_from_openalex(items)
    except requests.RequestException:
        pass
    # many results (template queries): titles first, abstracts only for the best POOL (embedding is slow on a CPU)
    items = _rank(items, task, prefilter=80 if len(items) > 1.5 * POOL else 0, also=[plan["sentence"]] if plan else ())
    _flag(items)
    items = [i for i in items if i["relevance"] >= RELEVANT] or items  # off-topic hits only if nothing better
    items.sort(key=lambda i: -i["relevance"])
    return {"results": [_public(i) for i in items[:SHOW]], "errors": errors}


def _public(item):
    return {k: v for k, v in item.items() if not k.startswith("_")}


def _flag(items):
    """Badges shown in the UI: importance, free PDF, already in the project, on the manual list."""
    titles, dois = _in_project()
    manual = {r["key"] for r in list_manual()}
    for i in items:
        i["key"] = i["doi"] or (f"arxiv:{i['arxiv_id']}" if i["arxiv_id"] else metadata.norm_title(i["title"]))
        i["important"] = _importance(i)
        # yes: an open-access PDF is known; maybe: only a publisher PDF link (often needs a subscription)
        i["downloadable"] = "yes" if i["pdf_urls"] else "maybe" if i["publisher_pdfs"] else "no"
        i["preprint_only"] = bool(i["pdf_urls"]) and all("arxiv.org" in u or "chemrxiv" in u.lower()
                                                         for u in i["pdf_urls"]) and not re.match(r"(arxiv|chemrxiv)|$", i["venue"], re.I)
        i["in_project"] = metadata.norm_title(i["title"]) in titles or (i["doi"] and i["doi"] in dois)
        i["on_manual_list"] = i["key"] in manual
        i["link"] = f"https://doi.org/{i['doi']}" if i["doi"] and not i["arxiv_id"] else i["url"]
        i["abstract"] = i["abstract"][:600]


# ---------- Key papers: the few most important papers for a question ----------
#  1. the LLM rewrites the question into a few search queries (synonyms, technical terms)
#  2. every query is searched in all sources; results are merged
#  3. ranked by meaning (BGE) against the original question
#  4. citation snowball (OpenAlex) from the most relevant papers: works they cite together (foundations) and new
#     works that cite several of them (recent advances)
#  5. one score from relevance, field-normalized impact, co-citation and recency; near-duplicates removed (MMR)
#  6. the LLM picks the key papers from the best candidates and says what role each plays
# Between 3 and 4, a second round: from the best papers found so far, the LLM states what a vague question
# concretely refers to in the field's terms and searches more specific queries; ranking then also uses that reading.
# About 3 LLM requests (ANSWER_MODEL) and 1-2 minutes.

SEEDS = 10          # most relevant papers the citation snowball starts from
POOL = 120          # candidates compared with title + abstract
SHORTLIST = 25      # candidates the LLM chooses from
ROLES = ["foundational", "state of the art", "benchmark or dataset", "survey", "recent advance", "closely related"]

QUERY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["queries"], "properties": {
    "queries": {"type": "array", "items": {"type": "string"}}}}
PICK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["picks"], "properties": {"picks": {
    "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "role", "why"],
                               "properties": {"n": {"type": "integer"}, "role": {"type": "string", "enum": ROLES},
                                              "why": {"type": "string"}}}}}}


def _queries(question):
    from extractor import generate_text
    prompt = ("Split this research question into its aspects (e.g. the method or tool, the system studied, the task) "
              "and write 4-6 short literature-search queries of 2-5 words, one or two per aspect, as a researcher "
              "would type them into Google Scholar. Databases only return papers that contain ALL words of a query, "
              "so never combine several aspects in one query. If the question names a specific tool, software, "
              "method or dataset, one query must be just that name. Use the field's technical terms, synonyms and "
              "common abbreviations. English only.\n\nQuestion: " + question)
    queries = json.loads(generate_text(prompt, json_schema=QUERY_SCHEMA, timeout_ms=60_000, task="answer"))["queries"]
    return [q.strip() for q in queries if q.strip()][:6]


def _named(question):
    """Names the question mentions explicitly: text in parentheses and CamelCase / mixed-case tool names
    (ChemTraYzer, ReaxFF, AutoMeKin). Searched on their own, because a database query must match all its words."""
    names = [m.strip() for m in re.findall(r"\(([^()]{2,40})\)", question)]
    names += re.findall(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z0-9-]*\b", question)
    return [n for n in dict.fromkeys(names) if len(n) >= 3]


def _openalex_ids(items):
    """OpenAlex work ids of items (from the result itself, else by DOI)."""
    ids = {}
    todo = {}
    for i in items:
        if (i["url"] or "").startswith("https://openalex.org/"):
            ids[id(i)] = i["url"].rsplit("/", 1)[-1]
        elif i["doi"]:
            todo[i["doi"]] = i
    dois = list(todo)
    for k in range(0, len(dois), 50):
        r = metadata._oa("/works", {"filter": "doi:" + "|".join(dois[k:k + 50]), "per-page": 50, "select": "id,doi"})
        if r.status_code == 200:
            for w in r.json().get("results") or []:
                item = todo.get((w.get("doi") or "").replace("https://doi.org/", "").lower())
                if item:
                    ids[id(item)] = w["id"].rsplit("/", 1)[-1]
    return ids


def _works(ids, fields=OA_FIELDS):
    out = []
    ids = list(ids)
    for k in range(0, len(ids), 50):
        r = metadata._oa("/works", {"filter": "openalex:" + "|".join(ids[k:k + 50]), "per-page": 50, "select": fields})
        if r.status_code == 200:
            out += r.json().get("results") or []
    return out


def _snowball(seeds, year_from=None):
    """Works cited by 2+ seeds (foundations) and works citing 2+ seeds (recent advances), as items with
    co_cited / cites_seeds counts."""
    ids = _openalex_ids(seeds)
    seed_ids = [ids[id(s)] for s in seeds if id(s) in ids]
    if len(seed_ids) < 2:
        return []
    backward = {}
    for w in _works(seed_ids, "id,referenced_works"):
        for ref in w.get("referenced_works") or []:
            backward[ref.rsplit("/", 1)[-1]] = backward.get(ref.rsplit("/", 1)[-1], 0) + 1
    forward = {}
    r = metadata._oa("/works", {"filter": "cites:" + "|".join(seed_ids), "per-page": 100,
                                "sort": "publication_date:desc", "select": "id,referenced_works"})
    if r.status_code == 200:
        wanted = {f"https://openalex.org/{s}" for s in seed_ids}
        for w in r.json().get("results") or []:
            n = len(wanted & set(w.get("referenced_works") or []))
            if n >= 2:
                forward[w["id"].rsplit("/", 1)[-1]] = n
    co = {k: n for k, n in backward.items() if n >= 2 and k not in seed_ids}
    found = sorted(co, key=lambda k: -co[k])[:40] + sorted(forward, key=lambda k: -forward[k])[:30]
    out = []
    for w in _works(found):
        wid = w["id"].rsplit("/", 1)[-1]
        item = _from_openalex(w, "citation snowball")
        if year_from and item["year"] and int(item["year"]) < int(year_from) and wid not in co:
            continue
        item["co_cited"], item["cites_seeds"] = co.get(wid, 0), forward.get(wid, 0)
        out.append(item)
    return out


def _score(i):
    """Relevance first, then field-normalized impact, co-citation by the seeds and recency."""
    year = int(i["year"]) if str(i["year"]).isdigit() else None
    age = max(1, date.today().year - year + 1) if year else 10
    if i["percentile"] is not None:
        impact = i["percentile"]
    else:
        impact = min(1.0, math.log1p((i["citations"] or 0) / age) / math.log1p(100))
    relevance = max(0.0, (i["relevance"] - 0.55) / 0.3)
    links = min(1.0, (i.get("co_cited", 0) + i.get("cites_seeds", 0)) / 4)
    recent = 1.0 if age <= 2 else 0.0
    return 3 * relevance + impact + links + 0.5 * recent


def _diverse(items, k, same=0.93):
    """Best-scored items, skipping near-duplicates (e.g. conference and journal version) - a simple MMR."""
    chosen = []
    for i in sorted(items, key=lambda x: -x["_score"]):
        if all(float(i["_vec"] @ c["_vec"]) < same for c in chosen):
            chosen.append(i)
        if len(chosen) == k:
            break
    return chosen


REFINE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["readings", "queries"],
                 "properties": {"readings": {"type": "array", "items": {"type": "string"}},
                                "queries": {"type": "array", "items": {"type": "string"}}}}


def _refine(question, top, done):
    """Round 2: from the best papers of the first search, the LLM states what the question concretely refers to in
    the field's own terms (a vague 'CO2-adsorption polymer' -> amine-functionalized sorbents such as PEI) and writes
    more specific queries for what the first search missed. A vague question gets 2-3 readings, all searched, so
    the result does not depend on one guess. Returns (readings, new queries)."""
    from extractor import generate_text
    found = "\n".join(f"- {i['title']} ({i['year']})" for i in top)
    prompt = ("A researcher asked the question below; a first literature search found the papers listed. The question "
              "may use vague or informal wording. Give the 1-3 most likely concrete readings of the question, one "
              "sentence each, in the terms the field uses. Use your knowledge of the field, not only the papers "
              "found: when a term is vague (e.g. 'CO2-adsorption polymer'), name the specific materials or systems it "
              "usually means (e.g. amine-functionalized sorbents such as polyethyleneimine), one reading per "
              "concrete system; give more than one reading only if the wording is really ambiguous. Then write 4-6 "
              "short, more "
              "specific literature-search queries (2-5 words, one aspect each; databases need ALL words of a query) "
              "for important work the first search probably missed, covering every reading. Do not repeat these "
              "queries: " + "; ".join(done) + f"\n\nQuestion: {question}\n\nFound so far:\n{found}")
    out = json.loads(generate_text(prompt, json_schema=REFINE_SCHEMA, timeout_ms=60_000, task="answer"))
    queries = [q.strip() for q in out["queries"] if q.strip() and q.strip().lower() not in {d.lower() for d in done}]
    return [r.strip() for r in out["readings"] if r.strip()][:3], queries[:6]


def _pick(question, shortlist, readings=()):
    from extractor import generate_text
    lines = []
    for n, i in enumerate(shortlist):
        signals = [f"cited {i['citations']}" if i["citations"] is not None else "",
                   f"top {max(0.1, 100 - 100 * i['percentile']):.1f}% in field/year" if i["percentile"] is not None else "",
                   f"cited together by {i['co_cited']} of the most relevant papers" if i.get("co_cited") else "",
                   f"cites {i['cites_seeds']} of the most relevant papers" if i.get("cites_seeds") else "",
                   f"about {i['_names']}, named in the question" if i.get("_names") else ""]
        lines.append(f"[{n}] {i['title']} ({i['year']}, {i['venue'] or 'n/a'}; {'; '.join(filter(None, signals))})\n"
                     f"    {i['abstract'][:350]}")
    prompt = ("A researcher asks the question below. From the candidate papers, pick the 6-10 papers they should "
              "read first: the works that define or answer the question - foundational methods, the current best "
              "approaches, the benchmarks or datasets used, a good survey, and the most important recent advances. "
              "Prefer papers that are directly about the question; skip papers that only share words with it. "
              "Cover every aspect of the question: if it names a tool or method, include its main papers; include the "
              "work on the system studied; do not pick generally famous papers that are only loosely related. "
              "For each pick give its number, its role, and why it matters for this question (max 25 words).\n\n"
              f"Question: {question}\n"
              + "".join(f"Possible concrete reading: {r}\n" for r in readings)
              + "\nCandidates:\n" + "\n".join(lines))
    from extractor import last_model
    picks = json.loads(generate_text(prompt, json_schema=PICK_SCHEMA, timeout_ms=120_000, task="answer"))["picks"]
    used = last_model()
    return [{**p, "model": used} for p in picks if 0 <= p["n"] < len(shortlist)]


def key_papers(question: str, year_from=None, on_status=lambda text: None, trace=None, plan=None) -> dict:
    """The few most important papers for a question; returns {results, queries, errors, notes, stats}.
    trace: a dict that receives the titles of all papers found and of the shortlist (for benchmarks).
    plan: the compiled question template (question.compile_queries): its short queries replace the LLM's, and its
    boolean queries are searched as well."""
    question = question.strip()
    notes = []
    models = {}   # provenance: the model of each LLM step (queries, refine, pick)
    if plan:
        queries = plan["short"]
        notes.append("Searched with the question template (its concepts, ontology names and synonyms)")
    else:
        on_status("Writing search queries (1 LLM request)...")
        try:
            queries = _queries(question)
            models["queries"] = last_model()
        except Exception as e:
            queries, notes = [], [f"Search queries not expanded ({type(e).__name__}); searched the question only"]
    queries = list(dict.fromkeys([question] + _named(question) + queries))[:8]
    results, errors = [], {}

    def run(batch, first):
        for n, q in enumerate(batch):
            on_status(f"Searching ({n + 1}/{len(batch)}{'' if first else ', more specific'}): {q}")
            # Semantic Scholar only for the very first query (its shared limit); arXiv needs a pause between requests
            found, errs = _search_sources(q, year_from, list(SOURCES) if first and n == 0 else
                                          ["OpenAlex", "arXiv", "Crossref (recent)"])
            results.extend(found)
            for k, v in errs.items():
                errors.setdefault(k, v)
            time.sleep(1)

    run(queries, True)
    if plan:
        _template_search(plan, year_from, results, errors, on_status)
        queries += plan["boolean"]
    on_status("Ranking by meaning...")
    items = _rank(_merge(results), question, prefilter=POOL, also=[plan["sentence"]] if plan else ())
    # Round 2: make a vague question specific with the field's own terms, then search what round 1 missed
    readings = []
    on_status("Making the question more specific (1 LLM request)...")
    try:
        top = sorted(items, key=lambda i: -i["relevance"])[:15]
        readings, more = _refine(question, top, queries)
        models["refine"] = last_model()
        for k, reading in enumerate(readings):  # each concrete reading is a whole sentence: search it by meaning
            on_status(f"Searching by meaning ({k + 1}/{len(readings)}): {reading[:80]}")
            try:
                results.extend(search_openalex_semantic(reading, year_from))
            except Exception as e:
                errors.setdefault("OpenAlex (by meaning)", f"{type(e).__name__}: {str(e)[:120]}")
        if more:
            run(more, False)
            queries += more
        if more or readings:
            on_status("Ranking by meaning...")
            items = _rank(_merge(results), question, prefilter=POOL,
                          also=list(readings) + ([plan["sentence"]] if plan else []))
    except Exception as e:
        notes.append(f"No second, more specific search ({type(e).__name__})")
    seeds = sorted(items, key=lambda i: -i["relevance"])[:SEEDS]
    on_status("Following citations of the most relevant papers...")
    try:
        extra = _snowball(seeds, year_from)
        known = {k for i in items for k in _keys(i)}
        extra = [e for e in extra if not any(k in known for k in _keys(e))]
        items += _rank(extra, question, also=readings)
        _complete_from_openalex(items)
    except requests.RequestException as e:
        notes.append(f"Citation snowball skipped ({type(e).__name__})")
    if "OpenAlex" in errors:
        notes.append("OpenAlex was not reachable (its shared daily budget is often used up; set OPENALEX_API_KEY in "
                     ".env): no citation snowball and no field/year ranks, so the choice is less reliable")
    for i in items:
        i["_score"] = _score(i)
    candidates = [i for i in items if i["relevance"] >= RELEVANT or
                  (i.get("co_cited", 0) >= 3 and i["relevance"] >= RELEVANT - 0.05)]  # foundations may be phrased differently
    shortlist = _diverse(candidates, SHORTLIST)
    # The main papers of a tool / method named in the question always reach the LLM (they may score lower against
    # the whole question than papers on the other aspects)
    for name in _named(question):
        own = sorted([i for i in items if name.lower() in f"{i['title']} {i['abstract']}".lower()],
                     key=lambda i: -i["_score"])[:3]
        for i in own:
            i["_names"] = name
            if i not in shortlist:
                shortlist.insert(0, i)
    shortlist = shortlist[:SHORTLIST + 3]
    on_status(f"Choosing the key papers among {len(shortlist)} candidates (1 LLM request)...")
    try:
        picks = _pick(question, shortlist, readings)
        chosen = []
        for p in picks:
            item = shortlist[p["n"]]
            if item not in chosen:
                item["role"], item["why"], item["model"] = p["role"], p["why"], p["model"]
                chosen.append(item)
            models["pick"] = p["model"]
    except Exception as e:
        notes.append(f"LLM choice not available ({type(e).__name__}); showing the best-scored papers")
        chosen = shortlist[:8]
    _flag(chosen)
    for i in chosen:
        i["score"] = round(i["_score"], 2)
    if trace is not None:
        trace["found"] = [i["title"] for i in sorted(items, key=lambda i: -i["relevance"])]
        trace["shortlist"] = [i["title"] for i in shortlist]
    stats = {"found": len(items), "candidates": len(candidates), "shortlist": len(shortlist),
             "snowball": sum(1 for i in items if "citation snowball" in i["sources"])}
    return {"results": [_public(i) for i in chosen], "queries": queries, "readings": readings,
            "errors": errors, "notes": notes, "models": models,
            "stats": stats}


# ---------- Download ----------

def _safe_name(title):
    name = re.sub(r"[^\w\- ]+", "", title).strip()[:120] or "paper"
    return re.sub(r"\s+", " ", name) + ".pdf"


def _unpaywall(doi):
    email = os.environ.get("UNPAYWALL_EMAIL", "").strip()
    if not (email and doi):
        return []
    r = None
    for _ in range(2):   # Unpaywall can be slow: a longer wait and one more try
        try:
            r = requests.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, timeout=60)
            break
        except requests.RequestException:
            time.sleep(2)
    if r is None or r.status_code != 200:
        return []
    return [loc["url_for_pdf"] for loc in r.json().get("oa_locations") or [] if loc.get("url_for_pdf")]


def _acl_pdf(acl_id):
    return f"https://aclanthology.org/{acl_id}.pdf"


def _from_page(url) -> list:
    """The PDF behind a landing page whose address shows it: ACL Anthology and arXiv pages."""
    m = re.search(r"aclanthology\.org/([\w.\-]+?)/?$", url or "") or re.search(r"aclweb\.org/anthology/([\w.\-]+?)/?$", url or "")
    if m:
        return [_acl_pdf(m.group(1).removesuffix(".pdf"))]
    m = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(v\d+)?/?$", url or "")
    return [f"https://arxiv.org/pdf/{m.group(1)}"] if m else []


def _more_locations(item) -> list:
    """Free copies the item's own links and Unpaywall miss, by DOI or else by title: Semantic Scholar's open-access
    PDF and its ACL Anthology / arXiv ids (computational linguistics papers are free in the ACL Anthology, often
    without a DOI), every open-access location OpenAlex knows (repositories, author copies), and CORE (aggregator
    of institutional repositories; only with CORE_API_KEY in .env). Every PDF is still checked against the title."""
    title, doi = item.get("title") or "", (item.get("doi") or "").lower()
    urls = []
    if doi.startswith("10.18653/v1/"):   # ACL Anthology DOI
        urls.append(_acl_pdf(doi.split("/v1/", 1)[1]))
    want = metadata.norm_title(title)
    same = lambda t: bool(t) and metadata.norm_title(t) == want
    # Semantic Scholar
    headers = dict(HEADERS)
    if os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    fields = "title,externalIds,openAccessPdf"
    try:
        _pace("Semantic Scholar", 1.1)
        if doi:
            r = requests.get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}", params={"fields": fields},
                             headers=headers, timeout=TIMEOUT)
            papers = [r.json()] if r.status_code == 200 else []
        else:
            r = requests.get("https://api.semanticscholar.org/graph/v1/paper/search",
                             params={"query": title, "limit": 3, "fields": fields}, headers=headers, timeout=TIMEOUT)
            papers = [p for p in (r.json().get("data") or []) if same(p.get("title"))] if r.status_code == 200 else []
        for p in papers:
            ids = p.get("externalIds") or {}
            if ids.get("ACL"):
                urls.append(_acl_pdf(ids["ACL"]))
            if ids.get("ArXiv"):
                urls.append(f"https://arxiv.org/pdf/{ids['ArXiv']}")
            if (p.get("openAccessPdf") or {}).get("url"):
                urls.append(p["openAccessPdf"]["url"])
    except (requests.RequestException, ValueError):
        pass
    # OpenAlex: all open-access locations, not only the best one
    params = {"api_key": os.environ["OPENALEX_API_KEY"]} if os.environ.get("OPENALEX_API_KEY") else {}
    try:
        if doi:
            r = requests.get(f"https://api.openalex.org/works/doi:{doi}", params=params, timeout=TIMEOUT)
            works = [r.json()] if r.status_code == 200 else []
        else:
            r = requests.get("https://api.openalex.org/works", params={**params, "search": title, "per-page": 3},
                             timeout=TIMEOUT)
            works = [w for w in (r.json().get("results") or []) if same(w.get("title"))] if r.status_code == 200 else []
        for w in works:
            for loc in w.get("locations") or []:
                if loc.get("pdf_url"):
                    urls.append(loc["pdf_url"])
                urls += _from_page(loc.get("landing_page_url"))
    except (requests.RequestException, ValueError):
        pass
    # DBLP (computer science, no key): its electronic-edition links point to the ACL Anthology, arXiv ...
    try:
        _pace("DBLP", 1.0)
        r = requests.get("https://dblp.org/search/publ/api", params={"q": title, "format": "json", "h": 5},
                         headers=HEADERS, timeout=TIMEOUT)
        hits = ((r.json().get("result") or {}).get("hits") or {}).get("hit") or [] if r.status_code == 200 else []
        for h in hits:
            info = h.get("info") or {}
            if same(info.get("title")):
                ee = info.get("ee") or []
                for link in ([ee] if isinstance(ee, str) else ee):
                    urls += _from_page(link)
    except (requests.RequestException, ValueError):
        pass
    # CORE
    if os.environ.get("CORE_API_KEY"):
        try:
            q = f'doi:"{doi}"' if doi else f'title:"{title}"'
            r = requests.get("https://api.core.ac.uk/v3/search/works", params={"q": q, "limit": 3},
                             headers={"Authorization": "Bearer " + os.environ["CORE_API_KEY"]}, timeout=TIMEOUT)
            if r.status_code == 200:
                urls += [w["downloadUrl"] for w in r.json().get("results") or [] if w.get("downloadUrl")
                         and (doi or same(w.get("title")))]
        except (requests.RequestException, ValueError):
            pass
    return list(dict.fromkeys(urls))


def _fetch_pdf(url, title):
    """The PDF at url if it really is this paper (its title is on the first pages), else None (e.g. a publisher
    login page or a supplementary file)."""
    r = requests.get(url, headers={**HEADERS, "Accept": "application/pdf"}, timeout=60, allow_redirects=True)
    if r.status_code != 200 or r.content[:5] != b"%PDF-" or len(r.content) < 20_000:
        return None
    try:
        with pymupdf.open(stream=r.content, filetype="pdf") as doc:
            front = "\n".join(doc[i].get_text() for i in range(min(2, len(doc))))
    except Exception:
        return None
    return r.content if metadata.verified(title, {"front": front, "title_guess": ""}) else None


# Publisher text-and-data-mining APIs (keys in .env, several spellings accepted). DOI prefixes of each publisher.
# Elsevier and Wiley give the full text of subscribed papers when the request comes from the university network
# (campus or VPN; Elsevier also with an institution token); Springer Nature's Meta API gives the PDF link, whose PDF
# is free for open-access papers and needs the university network for subscribed ones.
TDM = {
    "elsevier": {"prefixes": ("10.1016/",), "pace": 0.2, "keys": ("ELSEVIER_API_KEY",),
                 "url": "https://api.elsevier.com/content/article/doi/{doi}"},
    "wiley": {"prefixes": ("10.1002/", "10.1111/", "10.1046/"), "pace": 10.0,   # Wiley: at most 60 per 10 min
              "keys": ("WILEY_TDM_TOKEN", "WILEY_API_KEY"),
              "url": "https://api.wiley.com/onlinelibrary/tdm/v1/articles/{doi_q}"},
    "springer": {"prefixes": ("10.1007/", "10.1038/", "10.1186/", "10.1140/", "10.1617/"), "pace": 1.0,
                 "keys": ("SPRINGER_API_KEY", "Springer_Meta_API_KEY", "Springer_Open_Access_API_KEY"),
                 "url": "https://api.springernature.com/meta/v2/json"},
}
TDM_MIN_PAGES = 3      # Elsevier returns only the first page when the university does not license the article
OFF_CAMPUS = " (not licensed, or not on the university network: connect the RWTH VPN)"


def _env(*names) -> str:
    for n in names:
        v = os.environ.get(n, "").strip().strip('"')
        if v:
            return v
    return ""


def _tdm_request(name, t, doi, key):
    """The publisher's response for this DOI (a PDF, or an error page)."""
    import urllib.parse
    if name == "elsevier":
        headers = {"X-ELS-APIKey": key, "Accept": "application/pdf"}
        token = _env("ELSEVIER_INSTTOKEN")
        if token:
            headers["X-ELS-Insttoken"] = token
        return requests.get(t["url"].format(doi=doi), headers={**HEADERS, **headers}, timeout=90)
    if name == "wiley":
        return requests.get(t["url"].format(doi_q=urllib.parse.quote(doi, safe="")),
                            headers={**HEADERS, "Wiley-TDM-Client-Token": key}, timeout=90, allow_redirects=True)
    # Springer Nature: the Meta API names the PDF link (link.springer.com or nature.com)
    meta = requests.get(t["url"], params={"q": f"doi:{doi}", "api_key": key}, headers=HEADERS, timeout=60)
    meta.raise_for_status()
    recs = meta.json().get("records") or []
    links = [u.get("value") for r in recs for u in r.get("url", []) if u.get("format") == "pdf"]
    url = (links[0] if links else f"https://link.springer.com/content/pdf/{doi}.pdf").replace("http://", "https://")
    return requests.get(url, headers={**HEADERS, "Accept": "application/pdf"}, timeout=90, allow_redirects=True)


def _tdm_pdf(item) -> tuple:
    """(PDF bytes, source) from a publisher's API, or (None, why not / ""). Never used without its key."""
    doi = (item.get("doi") or "").strip().lower()
    for name, t in TDM.items():
        key = _env(*t["keys"])
        if not doi.startswith(t["prefixes"]) or not key:
            continue
        _pace("tdm-" + name, t["pace"])
        try:
            r = _tdm_request(name, t, doi, key)
        except requests.RequestException as e:
            return None, f"{name} API: {type(e).__name__}"
        if r.status_code != 200 or r.content[:5] != b"%PDF-":
            return None, f"{name} API: " + (f"HTTP {r.status_code}" if r.status_code != 200 else "no PDF") + (
                OFF_CAMPUS if r.status_code in (401, 403) or r.content[:5] != b"%PDF-" else "")
        try:
            with pymupdf.open(stream=r.content, filetype="pdf") as d:
                pages = len(d)
                front = "\n".join(d[i].get_text() for i in range(min(2, pages)))
        except Exception:
            return None, f"{name} API: unreadable PDF"
        if pages < TDM_MIN_PAGES:
            return None, f"{name} API: only {pages} page(s)" + OFF_CAMPUS
        if not metadata.verified(item["title"], {"front": front, "title_guess": ""}):
            return None, f"{name} API: PDF of another paper"
        return r.content, f"{name} API"
    return None, ""


def download_one(item) -> dict:
    """{"ok": True, "path": ...} or {"ok": False, "reason": ...} (then the paper goes on the manual list)."""
    data, tdm = _tdm_pdf(item)          # subscribed full text through the publisher's TDM API first
    if data:
        folder = kb.PAPERS_DIR / DOWNLOAD_DIR
        folder.mkdir(exist_ok=True)
        path = kb.unique_path(folder / _safe_name(item["title"]))
        path.write_bytes(data)
        return {"ok": True, "path": str(path), "url": tdm}
    urls = list(dict.fromkeys((item.get("pdf_urls") or []) + (item.get("publisher_pdfs") or [])))
    tried, seen = 0, set(urls)
    for step in ("links", "unpaywall", "more"):
        if step == "links":
            source = urls
        elif step == "unpaywall":  # nothing worked: ask Unpaywall for more locations (only with UNPAYWALL_EMAIL)
            try:
                source = [u for u in _unpaywall(item.get("doi")) if u not in seen]
            except requests.RequestException:
                source = []
        else:   # still nothing: Semantic Scholar, ACL Anthology, arXiv, all OpenAlex locations, CORE
            source = [u for u in _more_locations(item) if u not in seen]
        seen.update(source)
        for url in source:
            tried += 1
            try:
                data = _fetch_pdf(url, item["title"])
            except requests.RequestException:
                continue
            if data:
                folder = kb.PAPERS_DIR / DOWNLOAD_DIR
                folder.mkdir(exist_ok=True)
                path = kb.unique_path(folder / _safe_name(item["title"]))
                path.write_bytes(data)
                return {"ok": True, "path": str(path), "url": url}
    reason = "no open-access PDF known" if not tried else \
        f"none of the {tried} PDF link(s) gave this paper's PDF (subscription, publisher page or blocked)"
    if tdm:
        reason += "; " + tdm
    add_manual(item, reason)
    return {"ok": False, "reason": reason}


def download(items: list) -> list:
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(download_one, items))


# ---------- "Download manually" list ----------

def add_manual(item, reason=""):
    init_tables()
    reason = "; ".join(filter(None, [item.get("important"), reason])) or "marked by hand"
    with kb._lock, kb._connect() as conn:
        conn.execute("INSERT OR REPLACE INTO manual_downloads VALUES (?,?,?,?,?,?,?,?)",
                     (item["key"], item["title"], item.get("doi", ""), item.get("link") or item.get("url", ""),
                      str(item.get("year", "")), item.get("venue", ""), reason, kb.now()))


def remove_manual(key):
    init_tables()
    with kb._lock, kb._connect() as conn:
        conn.execute("DELETE FROM manual_downloads WHERE key=?", (key,))


def list_manual() -> list:
    """Papers to download by hand; those that are in the knowledge base by now are dropped."""
    init_tables()
    titles, dois = _in_project()
    with kb._connect() as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM manual_downloads ORDER BY added DESC")]
    done = [r["key"] for r in rows if metadata.norm_title(r["title"]) in titles or (r["doi"] and r["doi"] in dois)]
    for key in done:
        remove_manual(key)
    return [r for r in rows if r["key"] not in done]


RECOMMEND = 30   # papers recommended besides the manual list
NEW_APPROACH = 2000     # score of a work cited where an approach without a method paper is defined: ranked first
NEW_PER_APPROACH = 3    # such works per approach
MIN_METHOD_SCORE = 12   # a work the step cites with a method / data citation, or whose title the gap talks about
METHOD_CITO = ("usesMethodIn", "usesDataFrom", "extends", "usesConclusionsFrom")


def recommended(graph=None, limit=RECOMMEND) -> list:
    """Papers to download next, best first: [{"key", "node", "title", "doi", "year", "url", "score", "reasons",
    "manual", "group", "approaches"}]. Sources: works cited where an approach without a method paper is defined
    (group "new", first), the manual-download list (group "manual", always), and works a key method's step cites
    while that step has an inferred atom (atoms.py: the detail is missing from the library), ranked by how closely
    they concern the missing detail. approaches: the approaches a paper would serve, with their pipeline stage
    ({"name", "stage", "position", "new"}, in pipeline order). Papers in the project are left out."""
    import json as _json
    import segments
    graph = graph or kb.get_graph()
    nodes = {n["id"]: n for n in graph["nodes"]}
    recs = {}

    def rec(title, reason, score, doi="", year="", url="", approaches=(), new=False):
        node = kb.node_id("paper", title)
        n = nodes.get(node)
        if n and n.get("in_kb"):
            return
        r = recs.setdefault(node, {"key": (doi or title).lower(), "node": node, "title": title, "doi": doi,
                                   "year": str(year or ""), "url": url, "score": 0, "reasons": [], "manual": False,
                                   "_apps": {}})
        r["score"] += score
        if reason not in r["reasons"]:
            r["reasons"].append(reason)
        r["doi"] = r["doi"] or doi
        r["year"] = r["year"] or str(year or "")
        for name in approaches:
            r["_apps"][name] = r["_apps"].get(name, False) or new

    for m in list_manual():
        rec(m["title"], f"on the download list: {m['reason']}", 1000, m["doi"], m["year"], m["url"])
        recs[kb.node_id("paper", m["title"])]["manual"] = True
        recs[kb.node_id("paper", m["title"])]["key"] = m["key"]
    # new approaches first: an approach the papers describe or name, but no paper of the project offers a method for
    # (segments.without_method) - the works cited by the sentences that define it (in the sentence itself counts
    # twice, in a neighbouring sentence once), at most NEW_PER_APPROACH per approach
    from collections import Counter
    try:
        missing = set(segments.without_method())
        cited, info = {}, {}
        for e in segments.evidence():
            if e["kind"] != "defines" or e["approach"] not in missing:
                continue
            for c in e["cites"]:
                if c.get("title") and not c["in_kb"]:
                    cited.setdefault(e["approach"], Counter())[c["title"]] += 2 if c["via"] == "sentence" else 1
                    info[c["title"]] = c
        for name, counts in cited.items():
            for title, weight in counts.most_common(NEW_PER_APPROACH):
                rec(title, f"new approach for the algorithm pool: {name} (no paper of the project offers its method "
                           "yet; cited where the papers describe it)",
                    NEW_APPROACH + 10 * weight, info[title].get("doi") or "", info[title].get("year") or "",
                    approaches=[name], new=True)
    except Exception as e:
        print(f"New-approach recommendations skipped ({type(e).__name__}: {str(e)[:120]})")
    with kb._connect() as conn:
        has_atoms = conn.execute("SELECT 1 FROM sqlite_master WHERE name='method_atoms'").fetchone()
        rows = conn.execute("SELECT paper_id, json FROM method_atoms").fetchall() if has_atoms else []
    # methodology only: a work is recommended when a key method's step needs it and that step has an inferred atom
    # (its detail is missing). Score: how much of the work's title the missing details and the step talk about
    # (a master-equation solver for "solve the master equation"), more when the step's sentence uses its method
    # or data (CiTO); a generic reference the step merely cites scores little and is left out
    import steptrace
    labels_of = {}
    for pid, j in rows:
        d = _json.loads(j)
        # the approaches of the method: those of the sections its node is mentioned in, else those its paper offers
        # a method for
        if pid not in labels_of:
            labels_of[pid] = segments.concept_labels(pid)
        own = (labels_of[pid].get(kb.node_id("method", d["method"])) or {}).get("approaches") or []
        served = (segments.get(pid) or {}).get("approaches") or {}
        method_apps = list(own) or [a for a, roles in served.items() if "method" in roles]
        gap_text, gap_need = {}, {}
        for st in d["steps"]:
            inferred = [a for a in st["atoms"] if a["basis"] == "inferred"]
            if inferred:
                gap_need[st["n"]] = next((a["missing"] for a in inferred if a["missing"]), "")
                gap_text[st["n"]] = steptrace._words(" ".join([st["text"]] + [a["action"] + " " + a["missing"]
                                                                          for a in inferred]))
        for w in d.get("missing") or []:
            if w.get("step") not in gap_text or not w.get("title"):
                continue
            title = steptrace._words(w["title"])
            overlap = len(title & gap_text[w["step"]]) / max(1, len(title))
            typed = bool(set(w.get("cito") or []) & set(METHOD_CITO))
            score = 40 * overlap + (10 if typed else 0)
            if score < MIN_METHOD_SCORE:
                continue
            need = gap_need.get(w["step"]) or ""
            rec(w["title"], f"details of step {w['step']} of {d['method']}" + (" (the step uses its method)" if typed else "")
                + (f"; missing: {need[:160]}" if need else ""),
                score, w.get("doi") or "", w.get("year") or "", approaches=method_apps)
    for n in graph["nodes"]:   # tie-break among methodology papers: how many papers here cite it
        r = recs.get(n["id"])
        if r and not r["manual"] and n["type"] == "paper" and (n.get("kb_citers") or 0) >= 2:
            r["score"] += n["kb_citers"]
            r["reasons"].append(f"cited by {n['kb_citers']} papers of this project")
    # the stage of each approach (its place in the project's pipeline)
    stage_of = {a["name"]: a.get("stage") for a in segments.approaches()}
    pos = {s["name"]: s["position"] for s in segments.stages()}
    for r in recs.values():
        apps = r.pop("_apps")
        r["approaches"] = sorted(({"name": a, "stage": stage_of.get(a) or "", "position": pos.get(stage_of.get(a)),
                                   "new": new} for a, new in apps.items()),
                                 key=lambda x: (not x["new"], x["position"] if x["position"] is not None else 999))
        r["group"] = "new" if any(x["new"] for x in r["approaches"]) else "manual" if r["manual"] else "other"
    out = sorted(recs.values(), key=lambda r: -r["score"])
    # always shown: works of new approaches (first) and the manual list; then the best others
    first = [r for r in out if r["group"] != "other"]
    return first + [r for r in out if r["group"] == "other"][:limit]
