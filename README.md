# Paper Knowledge Graph

Make any folder of paper PDFs a **project** (sub-folders are fine) → click **Update** → metadata comes from scholarly
databases, content is extracted by an LLM → everything goes into a knowledge base (paragraphs + vectors) and a
knowledge graph on top of it. Ask a question in English and the program finds the paragraphs that answer it, with
the PDF open and the paragraph highlighted.

## How to use

1. Copy `.env.example` to `.env`, open it in Notepad, choose the LLM for each task and put in the API key of
   that provider (see "Choosing the LLM for each task" below). At least `KG_MODEL` must be set
2. **Double-click `PaperKG.bat`** (or run `python app.py` in this folder). The browser opens and shows the last project (the first time: "Create your
   first project")
3. **Projects** (top of the left panel): every project is one folder of PDFs, and projects exist only when you
   create them (there is no default project). "+ New" → give it a name and choose the folder ("Browse..." opens
   the Windows folder dialog). Switch projects with the drop-down; "✎" renames a project (its folder keeps its
   name); "✕" removes a project from the list (its folder
   and data stay on disk). Projects are completely independent: each keeps its own knowledge base (paragraphs, vectors, graph,
   synonyms, topics) in a hidden `.paperkg` folder inside the project folder, so a project folder can be moved or
   copied as a whole (then add it again with "+ New"). Two projects cannot share a folder or sub-folder.
   Switching is not possible while papers are being processed.
   A PDF that was already processed in another project (the same file, even a removed project) is copied over
   without the LLM; only paragraphs, vectors and pointers are rebuilt locally.
   **New project from selection**: tick files and / or folders in the tree → "➜ New project from selection" →
   name it. The ticked items are moved (on disk) into a new folder (default: `projects\<name>` in the program folder),
   which becomes the new project; processed papers keep their results and leave the old project.
4. Only PDFs inside the current project's folder and its sub-folders are processed. The left panel shows the same
   folders and sub-folders, in the same order as Windows Explorer, with the stages every PDF has completed:
   | Mark | Meaning |
   |---|---|
   | **Meta** | metadata looked up (✓ found in OpenAlex / Semantic Scholar, ✗ not found) |
   | **KG** | number of knowledge-graph facts extracted by the LLM |
   | **KB** | number of paragraphs parsed into the knowledge base (PyMuPDF) |
   | **Vec** | number of paragraph vectors (local embedding model) |
   | **Links** | number of graph ↔ paragraph pointers |
5. Click **Update now** (processes right away) or **Update with Batch** (half price, results within 24 h;
   available when `KG_MODEL` is a Gemini model on a key with billing, otherwise it falls back to "now").
   To process only some PDFs, tick them (or their folders) in the folder tree; the buttons then read
   "Process selected (n)" / "Batch selected (n)", where n counts the ticked PDFs not processed yet.
   The bar between the buttons and the folder tree can be dragged up and down (double-click resets it); "?" explains
   the stage marks. Very large documents (books, theses,
   100+ pages) are better kept out of the project folder: one LLM call may not finish them
6. Right panel → **🔎 Find passages**: type a question in English, e.g. *What is PINN used for?*
   - The answer is a ranked list of paragraphs of the current project; the sentence that best matches the
     question is marked
   - Only passages that match the question well are shown (BGE similarity ≥ 0.62; measured: passages that answer
     a question score about 0.69–0.82, off-topic questions 0.39–0.58). If nothing matches, the panel says so
     instead of showing unrelated paragraphs
   - A processed PDF that is removed from the folder is marked "missing" and no longer searched; its data is kept,
     so putting it back (anywhere in the project folder) costs nothing
   - Click a result: the PDF opens on the right, the paragraph is highlighted and the sentence marked darker
   - Optional: **✍ Summarize these passages** writes a short answer from the same passages; every sentence
     cites [n] = passage n in the list. Three engines:
     | Engine | What it does | Cost |
     |---|---|---|
     | Local model | one pass of a small model on your CPU | free, offline, about 1 minute |
     | Cloud LLM | one LLM request | 1 request of your API quota, a few seconds |
     | Deep answer (PaperQA2) | [PaperQA2](https://github.com/Future-House/paper-qa) first asks the LLM to summarize and score the evidence in each passage, then answers from the best evidence only | about 8–11 requests, 1–2 minutes |
     The deep answer uses PaperQA2's answer procedure on the passages found here (it does not parse the PDFs
     again) and the local embedding model, so citations point to the same clickable passages
7. **Graph view** (bottom of the left panel):
   - **Papers shown**: by default the graph shows the 5 most important papers of the project (ranked by how many
     papers of the project cite them, then by citation count) and what they say. Tick papers to choose your own
     set; "top 5" / "all" / "none" switch quickly
   - **Freeze layout** (top-right of the graph, on by default): the layout is computed once and then stays still,
     instead of the nodes moving all the time. Untick it to let the graph keep arranging itself
   - Node types, references (hide / important only / all) and a text filter
8. Right panel → **📚 Find papers**: describe a research task in English (optionally "from year") → Search.
   - Sources, searched at the same time: Semantic Scholar, OpenAlex, arXiv, and Crossref for journal articles of
     the last 120 days (DOIs are registered when a paper is published, so new journal papers show up before
     OpenAlex / Semantic Scholar index them). Results are merged and ranked by meaning (local BGE similarity
     between the task and title + abstract); off-topic results are dropped. About 15–25 seconds, no LLM
   - Every result shows authors, year, venue, citations, field/year rank and badges:
     | Badge | Meaning |
     |---|---|
     | ★ important | top 1% by citations in its field and year (OpenAlex), or ≥ 50 citations per year, or a recent paper (this or last year) in a leading journal (Nature / Science family, JACS, Angewandte, Chem, PNAS, Joule, Matter) |
     | free PDF | an open-access PDF is known (publisher, repository, arXiv, ChemRxiv); "(preprint version)" when only the preprint is free |
     | publisher PDF (may need access) | only a publisher link is known; Download tries it |
     | ★ download manually | important, but no free PDF is known: get it with your university access |
     | already in this project | the paper is in the knowledge base |
   - **★ Key papers** (instead of Search) picks the 5–10 papers to read first, each with its role (foundational,
     state of the art, benchmark or dataset, survey, recent advance, closely related) and why it matters:
     1. the LLM rewrites the question into 4 search queries (synonyms, technical terms)
     2. every query is searched in all sources (names in parentheses and tool names such as ChemTraYzer also on
        their own); results are merged
     3. ranked by meaning (BGE) against the original question; then a **second, more specific round**: from the
        best papers so far the LLM says what a vague question concretely means in the field's terms ("Read as:"
        in the UI) and searches 3-4 more specific queries; ranking then uses both readings
     4. citation snowball (OpenAlex) from the 10 most relevant papers: works they cite together (foundations) and
        newer works citing several of them (recent advances)
     5. one score from relevance, field-normalized impact, co-citation and recency; near-duplicates removed
     6. the LLM chooses the key papers from the 25 best candidates
     About 3 LLM requests (`ANSWER_MODEL`) and 1–2 minutes (longer when the LLM quota forces fallbacks). Steps 4
     and the field ranks need OpenAlex: set `OPENALEX_API_KEY`, its shared budget is often used up
   - Tick papers → **⬇ Download selected**: the PDFs are saved to `downloaded\` in the project folder and
     processed right away (1 LLM request each). A download only counts if the file is a PDF whose first pages
     contain the paper's title (not a login page or a supplementary file)
   - Papers that cannot be downloaded, and papers you mark with **📌 Mark for manual download**, go on the
     **To download manually** list (with DOI links and why). Put the PDF into the project folder and click
     Update; the paper leaves the list once it is in the knowledge base
   - Optional in `.env`: `SEMANTIC_SCHOLAR_API_KEY` (the shared Semantic Scholar limit often answers "too many
     requests"; the other sources still work), `UNPAYWALL_EMAIL` (lets Unpaywall find more legal open-access
     copies)
9. Close the black console window to quit

## Connect an AI assistant (MCP)

`mcp_server.py` makes your knowledge bases available as tools to Claude (Claude Code or Claude Desktop) or any
other [MCP](https://modelcontextprotocol.io) client. The assistant can then search and analyse your own papers,
e.g. *"Based on my Masterthesis papers, suggest 5 new research tasks"*, and cite papers and pages. It uses the
assistant's own model, so no API key or quota of this program is used.

| Tool | What the assistant gets |
|---|---|
| `list_projects` | your projects and how many papers each has |
| `list_papers` | title, year, venue, citations, research problem and summary of every paper |
| `get_paper` | everything stored about one paper: methods (key idea, steps), contributions, findings, limitations, key references |
| `find_passages` | the paragraphs that answer a question (same search as "Find passages"), with paper and page |
| `explore_entity` | a method / task / dataset / concept and all its relations, with the papers that state them |
| `list_topics` | the topic communities of the graph with summaries |
| `research_gaps` | the limitations stated by every paper (open problems) |
| `method_coverage` | which methods were applied to / evaluated on which tasks and datasets (untried combinations) |

There is also a prompt `suggest_research_tasks` that walks the assistant through these tools.
The tools only read; they work whether or not the program is running and never change its current project.

**Claude Code**: open a Claude Code session in this folder; `.mcp.json` registers the server and Claude Code asks
once whether to use it. To use it from any folder instead:
`claude mcp add --scope user paper-kg -- python "D:\RFC project\KG generator\mcp_server.py"`

**Claude Desktop** (chat): Settings → Developer → Edit Config, and add inside `"mcpServers"`:
`"paper-kg": {"command": "python", "args": ["D:\\RFC project\\KG generator\\mcp_server.py"]}`, then restart Claude.

## Processing pipeline

| Step | How | Why |
|---|---|---|
| 1. Find ids | PyMuPDF reads the PDF's metadata and first two pages; regular expressions find a DOI / arXiv id; the title is guessed from the largest font on page 1 | no LLM needed, exact |
| 2. Metadata | OpenAlex by id (then Semantic Scholar); without an id, search by title | title, authors, year, venue, citation counts and reference list come from the databases |
| 3. Verify | the title returned by the database must appear in the first two pages of the PDF | never attach a paper to the wrong record |
| 4. LLM extraction | only *content*: methodology (emphasis, key idea, steps), entities, relations, important references, verbatim sentences | the LLM fills in title / references only if the databases have nothing |
| 5. Locate sentences | every sentence the LLM quoted is located in the PDF | quotes that cannot be found are flagged (catches invented quotes) |
| 6. Knowledge base | paragraphs + full-text index (SQLite FTS5) + local vectors + graph ↔ paragraph pointers | fast, local retrieval; each paper is searchable as soon as it is done |
| 7. Canonicalization | once all papers of the run are done: merge synonyms across the whole project (see below) | one connected global graph, only 1–2 LLM requests per run |
| 8. Ontology alignment | link entities to standard chemistry ontology terms (see below) | shared ids, is_a classes connect papers, RDF export |
| 9. Topic communities | regroup the graph and summarise changed communities | overview for broad questions |

## Knowledge-base architecture: graph + vector (GraphRAG)

The knowledge graph does not replace the knowledge base; it is a semantic index / structural skeleton on top of it:

```
   knowledge graph (KG): entities, relations, methodologies, topic-community summaries
        nodes / edges  ⇅  links table (two-way pointers)  ⇅  paragraph chunk ids
   knowledge base (KB): every paragraph of every paper + full-text index + vector index
```

- **Fixed entity types**: method/model, task, dataset, metric, result, material/system, condition, concept,
  keyword, plus paper, author, institution, venue, field
- **Fixed relation types**: based on, improves on, outperforms, compared with, applied to, evaluated on,
  measured by, part of, uses, achieves, under condition
- **Marks in the graph** (symbols only; node size and border never change; legend in the top-left corner):
  ★ classic reference, ★★ must-read reference (the paper builds on it, or several papers here cite it),
  ◆ core methodology, ◆◆ method proposed by a paper
- **Classic reference (★)**: a reference is classic when
  1. the LLM judges it a seminal work of its field (it opened a direction, even with few citations), or
  2. it is among the **top 1% most cited works of the same field and publication year** (OpenAlex
     `citation_normalized_percentile`, which compares a work only with works of its own field and year, so a
     classic in mathematics and one in AI are found the same way; the details also show the FWCI, the
     field-weighted citation impact);
  3. only when OpenAlex has no rank for it (no DOI, not in OpenAlex): ≥ 3000 citations.
  Ranks are looked up by DOI without any LLM; papers processed before this rule get them on the next start
- **Topic communities**: Louvain clustering of the graph; each community gets an LLM-written summary (like
  Microsoft GraphRAG); unchanged communities are not rewritten
- **Embeddings run locally**: BAAI/bge-base-en-v1.5 via fastembed (ONNX, CPU only, ~0.2 GB, downloaded once into
  `models`). When the embedding model changes, all vectors are rebuilt automatically on start

### Retrieval (all local, about 1–2 seconds)

1. **Entity anchoring**: entity names in the question + entities closest in meaning
2. **Subgraph expansion**: 2 hops along semantic relations
3. **Topic summaries** related to the question
4. **Back to the source**: follow the pointers of the subgraph to its paragraphs; fuse with vector search and
   keyword search (Reciprocal Rank Fusion). The graph decides the scope; inside it, paragraphs are ranked by the
   rest of the question with the entity names removed (e.g. "limitations of ARplorer" → "limitations of")
5. **Focus sentence**: the sentence of each paragraph that best matches the question, located in the PDF

### Synonym merging (canonicalization)

Once per update run (in "now" mode after the last paper of the run; in Batch mode before the batch is written),
different spellings of the same entity are merged; NetworkX joins synonym pairs and every connected component
becomes one node:

1. Acronym rule (local): initials of the full name = abbreviation (LSTM, PINN, RMSE, SOH, ...)
2. Local vectors propose candidates (same type, similarity ≥ 0.75)
3. One LLM request makes the global canonical-name mapping (with each entity's description from its paper);
   uncertain groups are checked once more ("exactly the same, not a subtype / part / related concept?")
4. Guard: names with different numbers (NMC811 / NMC622, GPT-3.5 / GPT-4) are never merged

Why not just a similarity threshold such as 0.88: measured with BGE, abbreviation ↔ full name can be low
(PINN ↔ Physics-informed neural network 0.68) while different things can be high (GPT-4 ↔ GPT-3.5 0.88).
"🔗 Merge synonyms" in the graph tools re-runs this for everything already in the knowledge base; a node's
details show "Also written as: ...".

## Choosing the LLM for each task

There is no built-in provider: each task uses the model you write in `.env` (in the program folder; restart the
program after changing it). All requests go through [LiteLLM](https://docs.litellm.ai/docs/providers), so a
model is written as `provider/model`, e.g. `gemini/gemini-3.6-flash`, `anthropic/claude-sonnet-5-5`,
`openai/<model>` or `ollama/qwen2.5:7b`, and any provider LiteLLM supports works. Each provider needs its key
in `.env` (`GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...; Ollama runs locally without a key).
The UI never shows model names; it only says "local model" or "cloud LLM". `.env.example` describes every
setting with recommended models.

| Task | Setting | What it does | Requests | Recommended |
|---|---|---|---|---|
| Reading papers → knowledge graph | `KG_MODEL` (required) | reads the whole PDF, extracts methods, entities, relations, key references, source sentences; decides the quality of the graph | 1 per paper (the main cost) | free: `gemini/gemini-3.6-flash`; better: `anthropic/claude-sonnet-5-5`; must accept PDF input |
| Merging synonyms | `CANON_MODEL` | decides which names mean the same thing | 1–2 per update run | small fast model, e.g. `gemini/gemini-3.5-flash-lite`, `anthropic/claude-haiku-5-5`; or `CANON_MODE=rules` (no LLM) |
| Topic communities | `TOPIC_MODEL` | names and summarizes each topic cluster of the graph | 1 per changed community | small fast model, also `ollama/...` |
| Cloud LLM summary | `ANSWER_MODEL` | short answer from the found passages, with [n] citations | 1 per summary | `gemini/gemini-3.6-flash`, `anthropic/claude-haiku-5-5` |
| Deep answer (PaperQA2) | `DEEP_MODEL` | scores and summarizes the evidence in each passage, then answers | about 10 per question | `gemini/gemini-3.5-flash-lite`, `anthropic/claude-haiku-5-5` |
| Fallbacks | `FALLBACK_MODELS` | tried in order when a model is overloaded, times out or is out of quota | – | e.g. other models with their own free quota |
| Local summary | `LOCAL_MODEL` | "Local model" summary on your CPU, no API | 0 | `3b` (~2 GB) or `7b` (~4.7 GB, more accurate, 2–3× slower) |

- An empty task setting uses `KG_MODEL`.
- **Batch vs. now** does not depend on the model name: the same model is used, only the way of sending differs
  ("Update with Batch" sends all papers as one job at half price). Batch is implemented for Gemini models.
- **Saving quota on free tiers**: give the question tasks (`ANSWER_MODEL`, `DEEP_MODEL`) a different model than
  `KG_MODEL` when each model has its own daily quota, so questions do not use up what reading papers needs.
- **Metadata** (OpenAlex): free. Without a key, all users of your network share one daily budget; with a free
  personal key (https://help.openalex.org/api/authentication/) set `OPENALEX_API_KEY=...`.

## Quota and timing

- Requests: 1 per paper for extraction, plus 1–2 per update run for synonym merging, plus 1 per changed topic
  community. Finding passages uses no LLM; a cloud summary uses 1 request, a deep answer about 10, the local
  summary none
- Rough timing on a laptop: 1–2.5 minutes per paper of about 25 pages (2 papers in parallel), plus about 0.2 s
  per paragraph for the local vectors
- When a quota is used up, the program says so and tries `FALLBACK_MODELS`; models that just failed are skipped
  for a while

### Ontology alignment

After synonym merging, entities are linked to terms of standard chemistry ontologies from the Ontologies4Chem /
NFDI4Chem landscape. Terms are looked up in the [TIB Terminology Service](https://terminology.tib.eu/ts/) (OLS
API, free, no key); results are cached in the knowledge base, so each entity is looked up once.

| Entity type | Ontologies searched (highest priority first) |
|---|---|
| material | ChEBI (substances) |
| method | EMMO Atomistic > Gainesville Core > VOC4CAT (computational chemistry) |
| task | RXNO > MOP (reactions) > Atomistic > Gainesville Core > VOC4CAT |
| concept | ChEBI > RXNO > MOP > UO (units) > Atomistic > Gainesville Core > VOC4CAT |
| metric | UO > Atomistic > Gainesville Core > VOC4CAT |
| condition | UO |

These ontologies are built on different upper-level frameworks (BFO/OBO, EMMO, Gainesville Core, SKOS
vocabularies), so they are **aligned, not merged**:

- Each entity gets at most one **primary term**, by the priority above. Exact matches in other ontologies are kept
  as cross-references ("Same term in").
- A term links automatically only if its label or a synonym equals one of the entity's names (canonical name,
  merged spellings, both parts of "Full Name (ACR)"). Very short synonyms (≤ 5 characters, often ambiguous
  abbreviations) and close candidates (string similarity ≥ 0.8, same numbers) are checked in **one LLM request
  per run** (CANON_MODEL): exact, close (stored as a close term only, e.g. "alpha-pinene ozonolysis" ~
  MOP "alkene ozonolysis") or none. Decisions are cached.
- **is_a classes** come only from the ontology of the primary term, up to 3 levels. Top classes (no parents in
  their ontology) are too generic and left out; deeper ancestors are kept only when two or more entities share
  them. They appear as "Ontology class" nodes with `is_a` edges and are rebuilt after every run.
- "⬇ Export RDF" (graph tools) downloads the graph as Turtle: entities, relations, and the alignment as
  `skos:exactMatch` / `skos:closeMatch` (never `owl:sameAs`, which would assert logical identity across
  incompatible ontologies).

Coverage depends on the field: substances, named reactions and units are well covered; core concepts of
computational chemistry (transition state search, NEB, IRC, potential energy surface) are not in any of these
ontologies yet. `ONTOLOGY_LINKING=off` in `.env` switches the lookups off.

## Code structure

```
 browser (static/index.html)                                    app.py (started by PaperKG.bat) + everything below
   │ folder tree · graph view · PDF viewer · Find passages
   ▼  HTTP / JSON
 app.py ──────────── web server (FastAPI + Uvicorn), launcher, API endpoints
   │
   ├── projects.py   which folder is the current project; points kb.py at <folder>/.paperkg/knowledge_base.db
   │
   ├── pipeline.py   "Update": scan the folder → for each PDF:
   │     ├── metadata.py    DOI / arXiv id by rules → OpenAlex / Semantic Scholar (HTTP, no LLM)
   │     ├── extractor.py   PDF → LLM (via LiteLLM) → JSON (fixed schema)          [cloud LLM]
   │     ├── locate.py      find every quoted sentence in the PDF (PyMuPDF)
   │     ├── kb.py          write papers, nodes, edges, sentences into SQLite
   │     ├── search.py      split the PDF into paragraphs + full-text index (SQLite FTS5)
   │     ├── graphrag.py    paragraph vectors, graph ↔ paragraph pointers          [local embeddings]
   │     └── at the end of the run: canon.py (merge synonyms, NetworkX), ontology.py (link entities to
   │         ChEBI / RXNO / MOP / UO / ... via the TIB Terminology Service) + topic communities (Louvain)
   │
   └── agent.py      "Find passages": graphrag.retrieve() (graph + vector + keyword, all local)
         └── optional summary: llm_local.py (local model on the CPU), extractor.generate_text (cloud LLM)
               or deep.py (PaperQA2: evidence summaries per passage, then the answer)
```

**Where data lives**

| Data | Location |
|---|---|
| list of projects, current project | `projects.json` in the program folder |
| one project's knowledge base (papers, graph, paragraphs, vectors, pointers, synonyms, topics) | `<project folder>/.paperkg/knowledge_base.db` (one SQLite file) |
| API keys and settings | `.env` in the program folder |
| local models (shared by all projects) | `models/` in the program folder |

**Tables inside `knowledge_base.db`** (see the top of `kb.py`): `files` (state of every PDF), `papers`, `nodes`,
`edges`, `mentions` (verbatim sentences + position in the PDF), `passages` (paragraphs, FTS5 full-text index),
## Benchmarks

`benchmarks/litsearch_eval.py` measures paper finding on [LitSearch](https://huggingface.co/datasets/princeton-nlp/LitSearch)
(597 literature-search questions on ACL / ICLR papers, each with the paper(s) that answer it). The program searches
the open web as it does for you; a gold paper counts as found when a result has the same title, and only recall is
measured (LitSearch does not list the other relevant papers). For Key papers it also reports where a gold paper was
lost: never found (search), found but not shortlisted (ranking), or shortlisted but not chosen (LLM).

```
python benchmarks/litsearch_eval.py prepare                  # questions + gold titles, once (~2 min)
python benchmarks/litsearch_eval.py run --mode search --n 30  # Search button, no LLM
python benchmarks/litsearch_eval.py run --mode key --n 10     # Key papers, about 3 LLM requests per question
```

Answers are stored in `benchmarks/runs/`, so an interrupted run continues where it stopped; data and runs are
not committed.

`vectors`, `links` (graph ↔ paragraph pointers), `aliases` (merged synonyms), `communities`, `batches`,
`ontology_lookup` / `ontology_terms` (cached ontology matches and terms), `manual_downloads` (papers to
download by hand).

## Tools and libraries

| Purpose | Tool | Runs where | Notes |
|---|---|---|---|
| Web server / API | FastAPI, Uvicorn, Pydantic | local | one process; the browser talks to `127.0.0.1:8765` |
| Web UI | plain HTML + JavaScript, vis-network 9.1.9 | browser | vis-network is bundled in `static/vendor/` (works offline) |
| PDF reading, rendering, sentence positions | PyMuPDF (`pymupdf` 1.x) | local | text blocks = paragraphs; pages rendered as PNG for the viewer |
| Paper metadata | OpenAlex API, Semantic Scholar API (`requests`) | internet, free, no key | DOI / arXiv / title lookup, citation counts, reference lists |
| All LLM requests | LiteLLM (`litellm`): one interface to Gemini, Claude, OpenAI, Ollama and other providers | cloud or local | model per task in `.env`; structured JSON output |
| Batch API | Google Gen AI SDK (`google-genai`) | cloud, needs billing | only for Gemini models (half price) |
| Knowledge base | SQLite (Python built-in) with FTS5 full-text search (BM25) | local | one file per project |
| Embeddings | fastembed (ONNX Runtime) with BAAI/bge-base-en-v1.5 | local CPU | ~0.2 GB model; ~0.2 s per paragraph |
| Graph algorithms | NetworkX | local | synonym groups (connected components), topic communities (Louvain) |
| Retrieval fusion | own code (Reciprocal Rank Fusion) | local | graph pointers + vector search + keyword search |
| Optional summary | llama.cpp (`llama-cpp-python`) with Qwen2.5-3B-Instruct (GGUF, 4-bit) | local CPU | ~2 GB model, ~1 minute per answer |
| Deep answer | PaperQA2 (`paper-qa`, Future-House) with LiteLLM | cloud LLM | evidence summaries per passage, then a cited answer |
| Citation rank of references | OpenAlex `citation_normalized_percentile`, `fwci` | internet, free | classic references (★) |
| Model downloads | Hugging Face Hub (`huggingface_hub`) | internet, once | embedding and Qwen models into `models/` |
| Folder dialog | tkinter | local | "Browse..." when creating a project |
| Packaging (optional) | PyInstaller (built in a clean virtual environment `build/venv`) | build time | `build_exe.bat` → `PaperKG.exe`, only if you want a single file for another computer |

## Files

| File | Purpose |
|---|---|
| `app.py` | web server (FastAPI) and launcher |
| `projects.py` | project list (`projects.json` in the program folder); each project's data in `<folder>/.paperkg/` |
| `pipeline.py` | folder scan and tree, Update now / Batch, combining metadata and LLM output |
| `metadata.py` | DOI / arXiv ids by rules, OpenAlex / Semantic Scholar lookup with title verification |
| `extractor.py` | fixed entity / relation types, JSON schema, all LLM calls via LiteLLM (model per task), Gemini Batch |
| `canon.py` | synonym merging: acronym rule + vector candidates + LLM mapping + check, NetworkX merge |
| `discover.py` | Find papers: search Semantic Scholar / OpenAlex / arXiv / Crossref, rank by meaning, flag important papers, download open-access PDFs, "download manually" list |
| `ontology.py` | ontology alignment (TIB Terminology Service): primary term, cross-references, is_a classes, RDF export |
| `locate.py` | finds quoted sentences in the PDF (paragraph and line positions for highlighting) |
| `kb.py` | knowledge base (SQLite file `knowledge_base.db`) |
| `search.py` | bottom layer: paragraph chunks + full-text index (BM25) |
| `embed.py` | local embedding model and vector storage |
| `graphrag.py` | graph ↔ paragraph pointers, topic communities, graph + vector hybrid retrieval |
| `agent.py` | Find passages; optional summary with [n] citations (streamed) |
| `llm_local.py` | local summary model Qwen2.5-3B-Instruct (llama.cpp, CPU) |
| `deep.py` | optional deep answer with PaperQA2 on the found passages (LLM via LiteLLM) |
| `mcp_server.py` | MCP server: the knowledge bases as read-only tools for Claude and other AI assistants |
| `.mcp.json` | registers `mcp_server.py` for Claude Code sessions opened in this folder |
| `static/index.html` | web UI (graph drawing with vis-network, bundled in `static/vendor/`, works offline) |
| `PaperKG.bat` | double-click to start the program (`python app.py`) |
| `build_exe.bat` | optional: packs everything into one `PaperKG.exe` with PyInstaller |

The `models` folder (embedding model ~0.2 GB + local summary model ~2 GB) stays in the program folder and is
downloaded automatically when missing.

### After changing the code

Nothing to rebuild: close the black window and double-click `PaperKG.bat` again; changes take effect at once.

### Installing on a new computer

1. Install Python 3.11 (python.org, tick "Add python.exe to PATH")
2. In this folder run:
   `python -m pip install -r requirements.txt --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`
   (the extra index provides a prebuilt llama.cpp, so no compiler is needed)
3. Copy `.env.example` to `.env` and put in your key, then double-click `PaperKG.bat`
