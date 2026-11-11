"""Paper metadata (title, authors, year, venue, DOI, citation counts, references) without any LLM:
rules + scholarly databases.

Steps:
  1. Read the PDF's own metadata and the text of its first two pages with PyMuPDF; find a DOI / arXiv id
     with regular expressions, and guess the title from the largest font on page 1.
  2. With a DOI or arXiv id: look it up in OpenAlex (free; with OPENALEX_API_KEY in .env you get your own daily
     budget instead of the one shared by your network), then Semantic Scholar.
     Without an id: search by title.
  3. Verify: the title returned by the database must appear in the first two pages of the PDF, otherwise it
     counts as not found (so a paper is never attached to the wrong record).
  4. The reference list and the citation count of every reference also come from the database, plus OpenAlex's
     field- and year-normalized citation percentile (used to mark classic references).
"""
import os
import re
import unicodedata
from difflib import SequenceMatcher

import pymupdf
import requests

TIMEOUT = 15
OPENALEX = "https://api.openalex.org"
S2 = "https://api.semanticscholar.org/graph/v1/paper"
S2_FIELDS = "title,year,venue,authors,externalIds,abstract,citationCount,influentialCitationCount,url"

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>()\[\]{},;]+)", re.I)
ARXIV_RE = re.compile(r"(?:arxiv[:\s/]*(?:abs/)?|arxiv\.org/abs/)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _compact(text: str) -> str:
    """Remove all spaces and punctuation, so "model-\\nling" matches "modelling" (NFKC turns the "ﬂ" ligature
    into "fl"). Markup in database titles ("CO<sub>2</sub>" from Crossref) is dropped first."""
    text = re.sub(r"<[^>]+>", "", text or "")
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


# ---------- 1. Reading the PDF ----------

def read_front(path) -> dict:
    """Text of the first two pages, the DOI / arXiv id found there, and the guessed title."""
    with pymupdf.open(path) as doc:
        info = doc.metadata or {}
        front = "\n".join(doc[i].get_text() for i in range(min(2, len(doc))))
        guess = _title_from_fonts(doc[0]) if len(doc) else ""
    # Prefer ids from the front pages (the reference list also contains many DOIs, so only look there
    # and take the first one)
    header = " ".join([info.get("subject", ""), info.get("keywords", ""), front])
    doi = DOI_RE.search(header)
    arxiv = ARXIV_RE.search(header)
    title = guess or info.get("title", "")
    return {
        "front": front,
        "doi": doi.group(1).rstrip(".").lower() if doi else "",
        "arxiv_id": arxiv.group(1) if arxiv else "",
        "title_guess": title.strip(),
    }


def _title_from_fonts(page) -> str:
    """The lines with the largest font in the upper part of page 1 are usually the title."""
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"].strip()
                if text and span["bbox"][1] < page.rect.height * 0.6:
                    spans.append((round(span["size"], 1), span["bbox"][1], text))
    for size in sorted({s[0] for s in spans}, reverse=True):
        words = [t for sz, _, t in sorted(spans, key=lambda s: s[1]) if abs(sz - size) < 0.6]
        title = " ".join(words)
        if len(title) >= 15:  # very short text is usually a journal logo or page header
            return title
    return ""


def verified(candidate: str, front: dict) -> bool:
    """Whether a title returned by a database really is the title of this PDF."""
    c = _compact(candidate)
    if len(c) < 10:
        return False
    if c in _compact(front["front"]):
        return True
    return SequenceMatcher(None, c, _compact(front["title_guess"])).ratio() > 0.85


# ---------- 2. OpenAlex ----------

def _oa(path, params=None):
    """GET from OpenAlex, with the user's own key when one is set."""
    params = dict(params or {})
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    # No brotli: OpenAlex then answers with br, which urllib3 2.6 cannot decode with brotli 1.2 (every request failed)
    return requests.get(f"{OPENALEX}{path}", params=params, timeout=TIMEOUT,
                        headers={"Accept-Encoding": "gzip, deflate"})


def _percentile(w) -> dict:
    """Citation rank of a work among works of the same field and year (OpenAlex), plus its FWCI."""
    p = w.get("citation_normalized_percentile") or {}
    return {"percentile": p.get("value"), "top_1_percent": p.get("is_in_top_1_percent"), "fwci": w.get("fwci")}


def add_percentiles(refs) -> bool:
    """Fill in the percentile of references that have a DOI but no percentile yet (e.g. from Semantic Scholar or
    stored by an older version). Returns False when OpenAlex could not be asked (try again later)."""
    todo = {r["doi"].lower(): r for r in refs if r.get("doi") and "percentile" not in r}
    dois = list(todo)
    for i in range(0, len(dois), 50):  # at most 50 DOIs per request
        r = _oa("/works", {"filter": "doi:" + "|".join(dois[i:i + 50]), "per-page": 50,
                           "select": "doi,citation_normalized_percentile,fwci"})
        if r.status_code != 200:
            return False
        for w in r.json().get("results") or []:
            ref = todo.get((w.get("doi") or "").replace("https://doi.org/", "").lower())
            if ref:
                ref.update(_percentile(w))
        for d in dois[i:i + 50]:  # not in OpenAlex: do not ask again
            todo[d].setdefault("percentile", None)
            todo[d].setdefault("top_1_percent", None)
    return True


def _openalex_work(doi="", title=""):
    if doi:
        r = _oa(f"/works/doi:{doi}")
        return [r.json()] if r.status_code == 200 else []
    r = _oa("/works", {"search": title, "per-page": 5})
    return r.json().get("results", []) if r.status_code == 200 else []


def _abstract(inverted):
    """OpenAlex stores abstracts as an inverted index; turn it back into text."""
    if not inverted:
        return ""
    words = sorted((pos, w) for w, positions in inverted.items() for pos in positions)
    return " ".join(w for _, w in words)


def _from_openalex(work, how) -> dict:
    authors = []
    for a in work.get("authorships") or []:
        inst = (a.get("institutions") or [{}])[0].get("display_name") or \
               (a.get("raw_affiliation_strings") or [""])[0]
        authors.append({"name": a["author"]["display_name"], "affiliation": inst or ""})
    loc = work.get("primary_location") or {}
    doi = (work.get("doi") or "").replace("https://doi.org/", "")
    arxiv = doi.split("arxiv.")[-1] if "10.48550/arxiv." in doi.lower() else ""
    return {
        "title": work.get("display_name") or "",
        "authors": authors,
        "year": str(work.get("publication_year") or ""),
        "venue": (loc.get("source") or {}).get("display_name") or "",
        "doi": doi, "arxiv_id": arxiv,
        "abstract": _abstract(work.get("abstract_inverted_index")),
        "citations": {"citation_count": work.get("cited_by_count"), "influential_citation_count": None,
                      "source": "OpenAlex", "url": work.get("id")},
        "references": _openalex_references(work.get("referenced_works") or []),
        "work_type": work.get("type") or "", "source_type": (loc.get("source") or {}).get("type") or "",
        "meta_source": f"OpenAlex ({how})",
    }


def _openalex_references(ids):
    refs = []
    ids = [w.rsplit("/", 1)[-1] for w in ids]
    for i in range(0, len(ids), 50):  # at most 50 ids per request
        r = _oa("/works", {
            "filter": "openalex:" + "|".join(ids[i:i + 50]), "per-page": 50,
            "select": "display_name,publication_year,cited_by_count,authorships,doi,citation_normalized_percentile,fwci"})
        if r.status_code != 200:
            continue
        for w in r.json().get("results") or []:
            names = [a["author"]["display_name"] for a in (w.get("authorships") or [])]
            refs.append({
                "title": w.get("display_name") or "",
                "authors": (names[0] + (" et al." if len(names) > 1 else "")) if names else "",
                "year": str(w.get("publication_year") or ""),
                "citation_count": w.get("cited_by_count"),
                "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                **_percentile(w),
            })
    return refs


# ---------- 3. Semantic Scholar (when OpenAlex has nothing) ----------

def _s2_paper(key="", title=""):
    if key:
        r = requests.get(f"{S2}/{key}", params={"fields": S2_FIELDS}, timeout=TIMEOUT)
        return [r.json()] if r.status_code == 200 else []
    r = requests.get(f"{S2}/search/match", params={"query": title, "fields": S2_FIELDS + ",paperId"},
                     timeout=TIMEOUT)
    return r.json().get("data", []) if r.status_code == 200 else []


def _from_s2(p, how) -> dict:
    ext = p.get("externalIds") or {}
    refs = []
    r = requests.get(f"{S2}/{p.get('paperId')}/references", timeout=TIMEOUT,
                     params={"fields": "title,year,authors,citationCount,externalIds", "limit": 1000})
    if r.status_code == 200:
        for item in r.json().get("data") or []:
            c = item.get("citedPaper") or {}
            if c.get("title"):
                names = [a["name"] for a in c.get("authors") or []]
                refs.append({"title": c["title"], "year": str(c.get("year") or ""),
                             "authors": (names[0] + (" et al." if len(names) > 1 else "")) if names else "",
                             "citation_count": c.get("citationCount"),
                             "doi": (c.get("externalIds") or {}).get("DOI", "")})
    add_percentiles(refs)  # Semantic Scholar has no field-normalized rank; ask OpenAlex by DOI
    return {
        "title": p.get("title") or "",
        "authors": [{"name": a["name"], "affiliation": ""} for a in p.get("authors") or []],
        "year": str(p.get("year") or ""), "venue": p.get("venue") or "",
        "doi": ext.get("DOI", ""), "arxiv_id": ext.get("ArXiv", ""),
        "abstract": p.get("abstract") or "",
        "citations": {"citation_count": p.get("citationCount"),
                      "influential_citation_count": p.get("influentialCitationCount"),
                      "source": "Semantic Scholar", "url": p.get("url")},
        "references": refs,
        "meta_source": f"Semantic Scholar ({how})",
    }


# ---------- 4. FaBiO type and version of the PDF ----------

PREPRINT_VENUES = re.compile(r"arxiv|chemrxiv|biorxiv|medrxiv|ssrn|research square|preprints\.org|techrxiv|osf", re.I)
CONFERENCE_VENUES = re.compile(r"conference|proceedings|symposium|workshop|neurips|neural information processing|"
                               r"icml|iclr|acl|emnlp|naacl|aaai|ijcai|cvpr|"
                               r"iccv|eccv|kdd|aistats|uai", re.I)
FABIO = {"preprint": "Preprint", "review": "ReviewArticle", "conference-paper": "ConferencePaper", "book-chapter": "BookChapter", "book": "Book",
         "dissertation": "Thesis", "dataset": "Dataset", "report": "TechnicalReport", "standard": "Specification",
         "editorial": "Editorial", "letter": "Letter", "erratum": "Erratum"}


def work_type(doi: str):
    """(OpenAlex work type, source type) of a DOI, for papers stored before these were kept; ("", "") if unknown."""
    try:
        r = _oa(f"/works/doi:{doi}", {"select": "type,primary_location"})
    except requests.RequestException:
        return None
    if r.status_code != 200:
        return ("", "") if r.status_code == 404 else None
    w = r.json()
    return w.get("type") or "", ((w.get("primary_location") or {}).get("source") or {}).get("type") or ""


def fabio_type(meta: dict) -> str:
    """FaBiO class of the paper (local name in http://purl.org/spar/fabio/)."""
    venue, doi = meta.get("venue") or "", (meta.get("doi") or "").lower()
    if meta.get("work_type") == "preprint" or "10.48550/arxiv" in doi or PREPRINT_VENUES.search(venue) or             (meta.get("arxiv_id") and not venue):
        return "Preprint"
    if meta.get("work_type") in FABIO:
        return FABIO[meta["work_type"]]
    if "review" in [r.get("role") for r in (meta.get("roles") or [])[:1]]:
        return "ReviewArticle"
    if meta.get("source_type") == "conference" or CONFERENCE_VENUES.search(venue):
        return "ConferencePaper"
    if meta.get("source_type") == "journal" or venue:
        return "JournalArticle"
    return "Article"


def version_of(front: str, meta: dict) -> dict:
    """Which version of the paper this PDF is (FRBR expression), from its first pages: an arXiv version, a
    preprint, an accepted manuscript, or the journal version. {label, identifier}."""
    m = re.search(r"arXiv:\s?(\d{4}\.\d{4,5})(v\d+)", front)
    if m:
        return {"label": f"arXiv preprint {m.group(2)}", "identifier": f"arXiv:{m.group(1)}{m.group(2)}"}
    if re.search(r"accepted manuscript|author accepted|this article is protected by copyright", front, re.I):
        return {"label": "Accepted manuscript", "identifier": meta.get("doi") or ""}
    for name in ("ChemRxiv", "bioRxiv", "medRxiv", "Research Square", "SSRN"):
        if name.lower() in front.lower()[:3000]:
            return {"label": f"{name} preprint", "identifier": meta.get("doi") or ""}
    if fabio_type(meta) == "Preprint":
        return {"label": "Preprint", "identifier": meta.get("arxiv_id") or meta.get("doi") or ""}
    return {"label": "Journal version" if meta.get("venue") or meta.get("doi") else "PDF",
            "identifier": meta.get("doi") or ""}


# ---------- 5. Entry point ----------

def lookup(path) -> dict:
    """Paper metadata. found=False means no database had it (only the title guessed from the PDF)."""
    front = read_front(path)
    attempts = []
    if front["doi"]:
        attempts += [(lambda: _openalex_work(doi=front["doi"]), _from_openalex, "DOI"),
                     (lambda: _s2_paper(key=f"DOI:{front['doi']}"), _from_s2, "DOI")]
    if front["arxiv_id"]:
        attempts += [(lambda: _openalex_work(doi=f"10.48550/arxiv.{front['arxiv_id']}"), _from_openalex, "arXiv id"),
                     (lambda: _s2_paper(key=f"ARXIV:{front['arxiv_id']}"), _from_s2, "arXiv id")]
    if front["title_guess"]:
        attempts += [(lambda: _openalex_work(title=front["title_guess"]), _from_openalex, "title search"),
                     (lambda: _s2_paper(title=front["title_guess"]), _from_s2, "title search")]

    for search, convert, how in attempts:
        try:
            for candidate in search():
                title = candidate.get("display_name") or candidate.get("title") or ""
                if verified(title, front):  # titles that do not match are rejected (never attach the wrong record)
                    meta = convert(candidate, how)
                    meta["found"] = True
                    return meta
        except requests.RequestException:
            continue

    return {"found": False, "title": front["title_guess"], "authors": [], "year": "", "venue": "",
            "doi": front["doi"], "arxiv_id": front["arxiv_id"], "abstract": "",
            "citations": {"citation_count": None, "influential_citation_count": None,
                          "source": "not found", "url": None},
            "references": [], "meta_source": "not found in scholarly databases (title taken from page 1 of the PDF)"}
