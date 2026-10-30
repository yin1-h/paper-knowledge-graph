"""Find papers for a research task and download the open-access ones into the project folder.

Search (no LLM, about 5-15 seconds):
  - Semantic Scholar paper search (relevance ranking; SEMANTIC_SCHOLAR_API_KEY in .env avoids its shared limit)
  - OpenAlex search (broad coverage, field/year citation percentile, open-access locations)
  - arXiv (preprints, usually the newest work)
  - Crossref, journal articles of the last RECENT_DAYS days (DOIs are registered when a paper is published, so
    this finds new journal papers that OpenAlex / Semantic Scholar have not indexed yet)
Results are merged by DOI / arXiv id / title and ranked by meaning: local BGE similarity between the task and
title + abstract. Each result says whether a free PDF is known and whether it looks important:
  - top 1% by citations in its field and year (OpenAlex), or
  - many citations per year, or
  - recent paper in a leading journal (its citations cannot show importance yet)
Important papers without a free PDF are the ones to download by hand (e.g. with the university's access).

Download: tries every known open-access PDF (publisher, repository, arXiv, Semantic Scholar; Unpaywall when
UNPAYWALL_EMAIL is set in .env) and keeps the first response that really is a PDF. Files go to
<project folder>/downloaded/; papers that cannot be downloaded are put on the "download manually" list
(manual_downloads table), which forgets a paper as soon as it is in the knowledge base.
"""
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pymupdf
import requests

import embed
import kb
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


def search_semantic_scholar(task, year_from=None):
    params = {"query": task, "limit": LIMIT, "fields": "title,year,publicationDate,venue,authors,externalIds,"
                                                       "abstract,citationCount,openAccessPdf,url"}
    if year_from:
        params["year"] = f"{year_from}-"
    headers = dict(HEADERS)
    if os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.environ["SEMANTIC_SCHOLAR_API_KEY"]
    for wait in (1.5, 3, 0):  # the shared limit without a key often answers 429: try again shortly
        r = requests.get(f"{metadata.S2}/search", params=params, headers=headers, timeout=TIMEOUT)
        if r.status_code != 429 or not wait:
            break
        time.sleep(wait)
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


def search_openalex(task, year_from=None):
    params = {"search": task, "per-page": LIMIT,
              "select": "id,doi,display_name,publication_year,publication_date,primary_location,best_oa_location,"
                        "locations,cited_by_count,abstract_inverted_index,authorships,"
                        "citation_normalized_percentile,fwci"}
    if year_from:
        params["filter"] = f"publication_year:>{int(year_from) - 1}"
    r = metadata._oa("/works", params)
    r.raise_for_status()
    out = []
    for w in r.json().get("results") or []:
        pdfs = [loc.get("pdf_url") for loc in [w.get("best_oa_location") or {}] + (w.get("locations") or [])
                if loc.get("is_oa") and loc.get("pdf_url")]
        rank = metadata._percentile(w)
        out.append(_item(title=w.get("display_name"), year=str(w.get("publication_year") or ""),
                         date=w.get("publication_date"),
                         venue=((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                         authors=_authors([a["author"]["display_name"] for a in w.get("authorships") or []]),
                         doi=w.get("doi"), abstract=metadata._abstract(w.get("abstract_inverted_index")),
                         citations=w.get("cited_by_count"), percentile=rank["percentile"],
                         top_1_percent=rank["top_1_percent"], pdf_urls=list(dict.fromkeys(pdfs)), url=w.get("id"),
                         sources=["OpenAlex"]))
    return out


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


def search_crossref_recent(task, year_from=None):
    since = date.today() - timedelta(days=RECENT_DAYS)
    r = requests.get("https://api.crossref.org/works", headers=HEADERS, timeout=TIMEOUT, params={
        "query.bibliographic": task, "rows": 20, "sort": "relevance",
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
                         sources=["Crossref (recent)"]))
    return out


SOURCES = {"Semantic Scholar": search_semantic_scholar, "OpenAlex": search_openalex, "arXiv": search_arxiv,
           "Crossref (recent)": search_crossref_recent}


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


def search(task: str, year_from=None) -> dict:
    """Search all sources at the same time; returns {results, errors}."""
    task = task.strip()
    results, errors = [], {}
    with ThreadPoolExecutor(len(SOURCES)) as pool:
        futures = {name: pool.submit(fn, task, year_from) for name, fn in SOURCES.items()}
        for name, f in futures.items():
            try:
                results += f.result()
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {str(e)[:120]}"
    items = _merge(results)
    try:
        _complete_from_openalex(items)
    except requests.RequestException:
        pass
    if items:
        # title + start of the abstract (short texts: fast on the CPU)
        sims = embed.encode([f"{i['title']}. {i['abstract'][:400]}" for i in items]) @ embed.encode_query(task)
        for i, s in zip(items, sims):
            i["relevance"] = round(float(s), 3)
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
    items = [i for i in items if i["relevance"] >= RELEVANT] or items  # off-topic hits only if nothing better
    items.sort(key=lambda i: -i["relevance"])
    return {"results": items[:SHOW], "errors": errors}


# ---------- Download ----------

def _safe_name(title):
    name = re.sub(r"[^\w\- ]+", "", title).strip()[:120] or "paper"
    return re.sub(r"\s+", " ", name) + ".pdf"


def _unpaywall(doi):
    email = os.environ.get("UNPAYWALL_EMAIL", "").strip()
    if not (email and doi):
        return []
    r = requests.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, timeout=TIMEOUT)
    if r.status_code != 200:
        return []
    return [loc["url_for_pdf"] for loc in r.json().get("oa_locations") or [] if loc.get("url_for_pdf")]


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


def download_one(item) -> dict:
    """{"ok": True, "path": ...} or {"ok": False, "reason": ...} (then the paper goes on the manual list)."""
    urls = list(dict.fromkeys((item.get("pdf_urls") or []) + (item.get("publisher_pdfs") or [])))
    tried = 0
    for source in (urls, None):
        if source is None:  # nothing worked: ask Unpaywall for more locations (only with UNPAYWALL_EMAIL)
            try:
                source = [u for u in _unpaywall(item.get("doi")) if u not in urls]
            except requests.RequestException:
                source = []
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
