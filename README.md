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
   - Free copies are looked for in this order: the links of the search results, Unpaywall, then Semantic
     Scholar (open-access PDF, ACL Anthology and arXiv ids), every open-access location OpenAlex knows, DBLP
     and CORE (with `CORE_API_KEY`). Sites that answer with a bot check instead of the PDF are left alone
   - Papers that cannot be downloaded, and papers you mark with **📌 Mark for manual download**, go on the
     **To download manually** list (with DOI links and why). Put the PDF into the project folder and click
     Update; the paper leaves the list once it is in the knowledge base
   - **From Zotero**: create a Zotero collection with the same name as the project and save papers into it with
     the Zotero Connector (one click on the publisher page, with your university access). While the program
     runs, it copies new PDFs of that collection into `zotero\` in the project folder every 10 minutes and
     processes them (`ZOTERO_IMPORT=on`, Zotero's data folder `ZOTERO_DIR`, default `~/Zotero`; Zotero itself is
     only read)
   - **Zotero as the library** (`ZOTERO_API_KEY`, `ZOTERO_USER_ID`, Zotero Web API): the project's collection is
     created automatically; every paper of the project becomes an item there (metadata, plus a link to the PDF
     in the project folder, so no Zotero storage is used); papers from Find papers without a free PDF are added
     as items without a file, to be completed in Zotero. The local Zotero database is never written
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
| `list_papers` | title, year, venue, citations, roles, research problem and summary of every paper, and the model that extracted them |
| `get_paper` | everything stored about one paper: methods (key idea, steps), contributions, findings, limitations, key references |
| `find_passages` | the paragraphs that answer a question (same search as "Find passages"), with paper and page |
| `explore_entity` | a method / task / dataset / concept and all its relations, with the papers that state them |
| `list_approaches` | the research approaches of the project (literature layer) with their papers per role and their methods |
| `trace_method_steps` | where the details of each step of a paper's method are: the paper's sentences, the works they cite, and those works' sentences on the step (up to two citation hops); missing cited works can go on the download list |
| `research_gaps` | the limitations stated by every paper (open problems) |
| `method_coverage` | which methods were applied to / evaluated on which tasks and datasets (untried combinations) |
| `problem_method_map` | which method addresses which problem, which theory it is grounded in, which theory explains which problem: stating papers, evidence sentences, cited works; papers by role |

Generated content in the results carries the exact model that made it (`model`, `llm_model`, `cito_model`,
`extracted_by`; see "Model provenance").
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
| 8. Structure and citations | read the paper's sections, paragraphs, sentences and figures (DoCO / DEO), its type and version (FaBiO); count how often it cites each reference and type each citation with CiTO (see below) | every quoted sentence gets a position that does not depend on the PDF layout; how strongly and why a paper uses each work it cites |

## Knowledge-base architecture: graph + vector (GraphRAG)

The knowledge graph does not replace the knowledge base; it is a semantic index / structural skeleton on top of it:

```
   knowledge graph (KG): entities, relations, methodologies, topic-community summaries
        nodes / edges  ⇅  links table (two-way pointers)  ⇅  paragraph chunk ids
   knowledge base (KB): every paragraph of every paper + full-text index + vector index
```

- **Fixed entity types**: method/model, task/problem, theory/mechanism, dataset, metric, result, material/system,
  condition, concept, keyword, plus paper, author, institution, venue, field
- **Fixed relation types**: based on, improves on, outperforms, compared with, applied to, evaluated on,
  measured by, part of, uses, achieves, under condition, and for linking problems, methods and theories:
  addresses problem (method → problem), grounded in (method → theory), explains (theory → problem)
- **Cited work behind a relation**: when the sentence that supports a relation cites another work ("as shown by
  [12]"), the relation also points to that reference; click a relation in the graph to see the papers that state it,
  the cited work it rests on and the evidence sentences
- **Paper roles**: every paper gets one or more roles (problem, theory, method, benchmark, review), each with a
  reason and a verbatim sentence; shown in the paper details, under the paper's name in the graph and in the
  paper list, and "Papers by role" shows only the papers of one role. Papers processed before this feature get
  roles after Reprocess
- **Sorting by role**: put new PDFs into the project folder itself; once a PDF is read it is moved into the
  folder of its main role (`Problem`, `Theory`, `Method`, `Benchmark`, `Review`). PDFs in `downloaded/` (from
  Find papers) are sorted too; PDFs in your own sub-folders stay where they are. `SORT_BY_ROLE=off` in `.env` turns
  it off
- **Supernode view** ("Graph level: papers"): each paper of the project is one box that holds its concepts
  (methods, problems, theories, datasets, ...); double-click a box to open or close it. "Links" chooses what
  connects the boxes:
  - `cites` (dashed arrow; its width is how often the citing paper cites the work in its text, see
    "Citations" below; the number is how many of the citing paper's relations rest on the cited work)
  - `shared references` (teal, on by default): bibliographic coupling, both papers cite the same works; weight =
    sum of log(N papers / papers here that cite the work), so works few papers cite count more
  - `topic similarity` (orange dotted, off by default): the concepts both papers have, weighted the same way.
    Only topical: two papers can share a concept without being related, and it depends on how well concepts were
    extracted and merged
- **Claims view** ("Graph level: claims"): the argument layer. A yellow box is a finding of a paper of this
  project (a key finding or contribution); an arrow from a paper to it groups that paper's citing sentences about
  the finding (citation statements, see "Citations" below), coloured by stance: green `supports` (confirms,
  citesAsEvidence), red `disputes` (disagreesWith, critiques), blue `uses` (usesConclusionsFrom, usesMethodIn,
  usesDataFrom, extends), grey `discusses`; a dotted line joins a finding to its paper. Click a finding to see
  every sentence about it by stance, or an arrow to see its sentences with their positions. Only findings of
  papers in the project can be matched, so the view grows with the library.
- **3D layers** (button "🧊 3D layers" above the graph): the three levels stacked in 3D - findings on top, papers
  in the middle, concepts at the bottom (coloured by type). Drag to turn, scroll to zoom, right-drag to move;
  click a node or a statement arrow for its details. "Links between layers" joins each paper to its concepts and
  findings. The paper, role and search filters apply. Uses [3d-force-graph](https://github.com/vasturiano/3d-force-graph)
  1.80.0 (MIT, `static/vendor/3d-force-graph.min.js`, 1.3 MB, loaded only when the view is opened); it needs WebGL.

  Each paper keeps its 3 strongest coupling / similarity links. Cited works outside the project are grey dashed
  boxes; they appear only here (the "References" filter), not in the concepts view, where they have no concepts.
  Built in the browser from the existing graph, no LLM request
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
- **Approaches instead of topic communities**: the answer search adds the project's approaches closest to the
  question (literature layer) as an overview. Louvain topic communities with LLM summaries (as in Microsoft
  GraphRAG) were removed: on a project of a dozen papers each community was one paper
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
Every piece of generated content is stored with the exact model that produced it and shows that model in the UI
and the MCP tools (see "Model provenance" below). `.env.example` describes every setting with recommended models.

| Task | Setting | What it does | Requests | Recommended |
|---|---|---|---|---|
| Reading papers → knowledge graph | `KG_MODEL` (required) | reads the paper (the PDF for Gemini, its text for Claude / OpenAI, see below), extracts methods, entities, relations, key references, source sentences; decides the quality of the graph | 1 per paper (the main cost) | free: `gemini/gemini-3.6-flash`; better: `anthropic/claude-sonnet-5-5`; must accept PDF input |
| Merging synonyms | `CANON_MODEL` | decides which names mean the same thing | 1–2 per update run | small fast model, e.g. `gemini/gemini-3.5-flash-lite`, `anthropic/claude-haiku-5-5`; or `CANON_MODE=rules` (no LLM) |
| Literature layer | `LAYER_MODEL` | roles, research approaches and sections of each group of related papers | about 1 per 15 papers | needs judgement (small models label almost every section as method); empty: `KG_MODEL` |
| Citation statements | `CITO_MODEL` | CiTO type of every citing sentence and the cited finding it is about (claims view) | 1 per paper | small models type the sentences but link no findings (gpt-oss-120b: 0 of 13); GPT-6 Luna / Sol: 13 of 13; empty: `KG_MODEL` |
| Cloud LLM summary | `ANSWER_MODEL` | short answer from the found passages, with [n] citations | 1 per summary | `gemini/gemini-3.6-flash`, `anthropic/claude-haiku-5-5` |
| Deep answer (PaperQA2) | `DEEP_MODEL` | scores and summarizes the evidence in each passage, then answers | about 10 per question | `gemini/gemini-3.5-flash-lite`, `anthropic/claude-haiku-5-5` |
| Fallbacks | `FALLBACK_MODELS` | tried in order when a model is overloaded, times out or is out of quota | – | e.g. other models with their own free quota |
| Local summary | `LOCAL_MODEL` | "Local model" summary on your CPU, no API | 0 | `3b` (~2 GB) or `7b` (~4.7 GB, more accurate, 2–3× slower) |

- An empty task setting uses `KG_MODEL`.
- **Batch vs. now** does not depend on the model name: the same model is used, only the way of sending differs
  ("Update with Batch" sends all papers as one job at half price). Batch is implemented for Gemini models.
- **PDF or text** (`EXTRACT_INPUT`, default `auto`): what `KG_MODEL` reads. Gemini bills a PDF page as one image
  (about 520 tokens, less than the page's text), so Gemini gets the PDF. Claude and OpenAI bill every page as its
  text plus an image, so they get the paper's text instead: paragraphs and figure / table captions from
  `structure.py`, with page markers and section headings, without references, acknowledgements, author information
  and similar parts, and without the sections the literature layer judged not needed (about 80 % of the characters; the references stay when the databases have no reference list).
  A paper with too little text (a scanned PDF, a poster) is always sent as PDF. Measured on 12 CO2-capture papers
  with Gemini: the PDF took 77,852 input tokens, the text would take about 98,000; with the text, every quote of a
  test extraction was still found in the PDF. `pdf` or `text` forces one way.
- **Saving quota on free tiers**: give the question tasks (`ANSWER_MODEL`, `DEEP_MODEL`) a different model than
  `KG_MODEL` when each model has its own daily quota, so questions do not use up what reading papers needs.
- **Metadata** (OpenAlex): free. Without a key, all users of your network share one daily budget; with a free
  personal key (https://help.openalex.org/api/authentication/) set `OPENALEX_API_KEY=...`.

### Model provenance: which model generated what

Every LLM request goes through `extractor.complete()` (PaperQA2 deep answers through `deep.answer()`, the local
model through `llm_local.chat()`). After a successful request, `extractor.last_model()` gives the exact LiteLLM id
of the model that **answered** (per thread): with `FALLBACK_MODELS`, that is the fallback model, not the configured
one. Each module stores that id with what it generated:

| Content | Setting | Where the model id is stored |
|---|---|---|
| Paper content: summary, problem, methods, entities, relations, roles, key references | `KG_MODEL` | `llm_model` in the paper's `metadata_json` and on its paper node; nodes and edges come from papers, so `kb.get_graph()["models"]` maps every paper id to its model (Batch results: the model the batch was sent to) |
| Paragraph labels (approach and role of each paragraph) | `KG_MODEL` / `LAYER_MODEL` | `model` in `paragraph_labels.json` |
| Merged synonyms | `CANON_MODEL` | `aliases.model` (`acronym rule (no LLM)` when only the rule merged them) |
| Background classes of entities | `CANON_MODEL` | `model` in the node's `background` (only when the LLM placed it) |
| Approaches, pipeline stages, evidence sentences | `LAYER_MODEL` | `segment_approaches.model`, `segment_stages.model`, `approach_evidence.model` |
| A paper's section labels and what it offers each approach | `LAYER_MODEL` | `model` in `segments.json` (`rules (no LLM)` when only the rule labels exist) |
| Citation types (CiTO) and claim links | `CITO_MODEL` | `cito_model` on every typed citing sentence and on the paper's metadata |
| Atomic steps of a method | `LAYER_MODEL` | `model` in `method_atoms.json` |
| Transcribed scanned pages | `LAYER_MODEL` | `page_text.model` |
| Question template and its clarified concepts | `ANSWER_MODEL` | `model` in the template, `clarified_by` per concept slot |
| Key papers (queries, readings, choice) | `ANSWER_MODEL` | `models` in the result, `model` on every chosen paper (not stored) |
| Answers (cloud, deep, local) | `ANSWER_MODEL`, `DEEP_MODEL`, `LOCAL_MODEL` | `model` in the `done` event of `/api/summarize` (not stored); local: `local/<GGUF file>` |

**Older knowledge bases keep working**: the new columns are added on the first start (`ALTER TABLE ... ADD COLUMN
model`, in `segments.init_table`, `canon.init_table`, `transcribe.init_table`), the JSON fields are optional, and
content made before this change shows **unknown**. Reprocessing a paper (or relabelling the literature layer)
records the model for it.

**In the UI** a small 🤖 label with the model id sits next to the generated content: the paper details (extraction,
CiTO and literature-layer models), an entity's details (the models of the papers it comes from, and the model of
each merged name), the methodology of each paper, the citing sentences, the background class, the approach table
and pipeline stages, the atomic-steps view, the PDF approach overlay (labels and evidence sentences), the merged
synonyms, and every answer. Hover over a label for what it refers to.

**In the MCP tools**: `list_papers`, `research_gaps` (`llm_model`), `get_paper` (`llm_model`, `cito_model`,
`layer_model`), `explore_entity`, `method_coverage`, `problem_method_map` (`extracted_by`: the models of the papers
that state it; merged names with their `model`), `list_approaches` (`model` per approach, stage and evidence
sentence) and `method_atoms` (`model`).

**After updating the code, restart the program before the MCP client.** The new code adds columns on first use,
and a program still running the old code would then fail to write into those tables.

## Quota and timing

- Requests: 1 per paper for extraction, 1 per paper for citation statements, about 1 per 15 papers for the
  literature layer, plus 1–2 per update run for synonym merging. Finding passages uses no LLM; a cloud summary uses 1 request, a deep answer about 10, the local
  summary none
- Rough timing on a laptop: 1–2.5 minutes per paper of about 25 pages (2 papers in parallel), plus about 0.2 s
  per paragraph for the local vectors
- When a quota is used up, the program says so and tries `FALLBACK_MODELS`; models that just failed are skipped
  for a while
- Daily quotas (e.g. RWTHgpt: GPT-6 Sol 60, Luna 250 requests a day): when the last model's quota runs out in the
  middle of a run, the paper and the papers still queued go back to waiting instead of failing. With
  `AUTO_PROCESS=on` (default) the running program checks every 30 minutes and processes waiting papers - also
  new PDFs put into the project folder - an hour after the last quota error at the earliest. Leave
  `FALLBACK_MODELS` empty to use only the best model and let the rest wait for the next day

### Token and cost monitoring (Langfuse, optional)

To see where tokens and money go, set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (free account
and project at https://cloud.langfuse.com, EU region by default; `LANGFUSE_HOST` for the US region or your own
server) and restart the program. Every LLM request that goes through LiteLLM (reading papers, synonyms, topics,
citation types, summaries, PaperQA2) then appears in Langfuse with its model, input / output tokens, cost and
duration:

- **Filter by task**: each request carries the tag and name of its task (`extract`, `canon`, `topics`,
  `answer`, `deep`)
- **Find a paper**: extraction requests are named `paper-kg extract: <file name>`
- **No paper text by default**: prompts and answers are replaced by `redacted-by-litellm`; set
  `LANGFUSE_LOG_CONTENT=1` only when you want to inspect prompts
- Batch requests ("Update with Batch") use the Gemini SDK directly and are not reported
- Needs `opentelemetry-exporter-otlp-proto-http` (in `requirements.txt`); LiteLLM sends the data through its
  `langfuse_otel` integration, no Langfuse SDK is installed

### Citations (C4O and CiTO)

Every paper's references are described with two ontologies of the [SPAR family](http://www.sparontologies.net/ontologies)
(`citations.py`, right after the quoted sentences are located; papers added by older versions are done in the
background on the next start):

- **C4O** (Citation Counting and Context Characterisation Ontology): how often the paper cites each reference in its
  text (`c4o:hasInTextCitationFrequency`) and the first three sentences that cite it (in-text reference pointers and
  their context). Read from the PDF with PyMuPDF, no new tools:
  - the reference list is found at its heading ("References", "■ REFERENCES", "Literature Cited", ...) or, without
    one, as the longest list numbered 1, 2, 3, ...; each numbered entry is matched to a stored reference by DOI,
    title, or first author + year
  - numbered citations: `[3,4]`, `[12-15]`, `[7c, 7d]`, superscripts (ACS, Nature, RSC; read from the font, and
    exponents, isotopes and units such as 10³, ¹³C, cm³ are skipped) and, for Science-style papers, `(12, 13)`
  - author-year citations: "Smith et al., 2020", "Smith and Jones (2019)", by each reference's first author and year
  - a reference that cannot be matched to the PDF has no count (shown as unknown, not as 0)
- **CiTO** (Citation Typing Ontology): what each citing sentence does with the cited work (a **citation
  statement**). One LLM request per paper (CITO_MODEL) gives every citing sentence 1-2 of: usesMethodIn,
  usesDataFrom, usesConclusionsFrom, extends, citesAsEvidence, confirms, disagreesWith, critiques, discusses,
  obtainsBackgroundFrom, citesAsRelated, citesAsRecommendedReading - per sentence, because one paper may use the
  method of another and dispute its result. When the cited paper is in the knowledge base too, the LLM also picks the
  **finding** of that paper the sentence supports, disputes or uses (its key findings and contributions). The types
  of a reference, and so the paper-to-paper view (`cites` lines, `cito:supports` between papers), are the union of
  its sentences' types: only the statements are stored. Without an LLM (or with the quota used up) the counts are
  kept and the types are added on a later start.

In the papers view, the width of a `cites` line is the in-text citation count; clicking it shows the count, the
citation types and the citing sentences. "⬇ Export RDF" writes `cito:cites` plus the CiTO types between papers, and
for every citation a `biro:BibliographicReference` with its C4O count and pointers whose context is the citing
`doco:Sentence`; a paper's citation count from OpenAlex / Semantic Scholar is a `c4o:GlobalCitationCount` with its
date and source.

### Paper structure, types and mentions (DoCO, DEO, FaBiO, MiTO)

`structure.py` reads every PDF into its parts (no LLM, 1-5 s per paper; papers added by older versions are read
again in the background on the next start). Two parsers give the same result format:

- **GROBID** (default when it runs): a parser made for scholarly PDFs (Apache 2.0), running as a local server in
  Docker (see "Installing on a new computer"). It finds sections and subsections more reliably than the rules,
  including unnumbered subheadings and 2.1.1-style numbering, and is not misled by preprint title pages.
  Its result is checked against the rules and completed by them: headings it missed (ACS "■ RESULTS AND
  DISCUSSION", bold run-in subheadings) are taken from the rules, and so are text it left out (title, keywords, a
  missed abstract, body text it put into a figure) and the caption boxes. When it keeps less than half of the text
  (posters, slides), the rules' result is used instead. Running headers it took for headings and sentences it took
  for headings are dropped. On 12 CO2-capture papers: 11 read by GROBID, 1 poster by the rules; mentions placed in a
  paragraph 128 / 132 (rules alone 127 / 132).
- **Rules** (PyMuPDF, the fallback when GROBID is not running or `GROBID_URL=off`): described below. A paper read
  by the rules only because GROBID was not running is read again once GROBID runs.

Default way for a paper: **GROBID splits, `layoutsplit.py` repairs, Claude labels, then the atoms are made.**

1. **Repair** (`layoutsplit.py`, no LLM, `INDENT_SPLIT`): GROBID sometimes joins two paragraphs. Where the page shows a
   new one (indented first line, or extra space above) and a sentence ends before it, the paragraph is split. Correct
   body paragraphs found (>= 90 % same text), GROBID -> repaired: 67 -> 82 of 104 on the 20 pages the rule was made
   with, 29 -> 38 of 57 on 10 other pages of the same 10 papers; joined paragraphs 11 -> 1 and 10 -> 2. RED: the
   limits (5-25 points, 1.35 x line distance) are our own.
2. **Content labels** (`content_labels.py`, `CONTENT_LABELS`): what each paragraph is about (12 classes, e.g. steps,
   param, result), judged from its text only. By default Claude does it in a Claude Code session, no API key:
   `python content_labels.py list`, `show <paper>`, `save <paper> <file>`. With `LABEL_MODEL` the program asks that
   model itself. New GROBID papers wait for the labels before their atomic steps are made.
3. **Evidence search** (`steptrace.py`): sentences of "steps" and "param" paragraphs come earlier (rank fusion,
   k = 60, Cormack et al. 2009); nothing is excluded, papers without labels are searched as before.

When a paper is split again, the evidence of its atoms and its approach labels are moved to the new paragraph numbers
(found by their text); content labels of the old split are not used any more.

- **DoCO** (Document Components Ontology): front matter, abstract, sections and subsections with their titles,
  paragraphs, sentences, figure and table boxes with their captions, bibliography, appendix. Headings are found by
  font (bold / larger), numbering (`2.3`, `IV.`, `A.1`, also a number set on its own line), known names
  (Introduction, Methods, ...), ACS "■ INTRODUCTION" and run-in headings ("Data preparation. We ..."); an abstract or
  introduction without a heading (ACS, Nature) is recognised as such. Running headers, footers and page numbers are
  skipped; a paragraph that continues in the next column or on the next page stays one paragraph. Figures are the
  areas where images and vector drawings are, matched to their captions ("Figure 3", "Fig. 2b", "Table S1", "Scheme 1").
- **DEO** (Discourse Elements Ontology): the rhetorical role of each section from its title (Introduction, Related
  work, Background, Methods, Materials, Model, Evaluation, Results, Discussion, Conclusion, Future work, Data / code
  availability, Acknowledgements, ...). A subsection without a recognisable title takes its parent's role
  ("2.1 Synthesis" under "2 Experimental" -> Methods).
- **Positions**: every sentence the program located in the PDF (where a concept is mentioned, the evidence of a
  relation, a sentence citing a reference) and every paragraph found by search gets a position such as
  `3.2 Oxidative stability (Results, Discussion) > paragraph 4 > sentence 2`, `Figure 3 > caption > sentence 1` or
  `inside Figure 3` (text in a figure: axis labels, legends), shown under the sentence with the page. Section,
  paragraph and sentence numbers do not depend on the page layout, so they are the same in another PDF of the same
  version; the paper details show the outline with the roles ("Structure").
- **FaBiO** (FRBR-aligned Bibliographic Ontology): the paper's type (journal article, conference paper, preprint,
  review article, book chapter, thesis, ...) from OpenAlex and the venue, and which version the PDF is (arXiv `v3`,
  ChemRxiv preprint, accepted manuscript, journal version), read from its first pages.
- **MiTO** (Mention Typing Ontology): whether a sentence that mentions a concept names it (`explicit`: the name or
  its abbreviation is in the sentence) or only refers to it (`implicit`, e.g. "this method").

In the RDF export, each paper has its FaBiO class and `frbr:embodiment` its PDF (`fabio:DigitalManifestation` with
`prism:versionIdentifier`); the PDF `po:contains` its sections (DoCO class + DEO role, with `doco:SectionTitle`),
and every located sentence sits in its paragraph or caption (`doco:Paragraph`, `deo:Caption` in a
`doco:FigureBox` / `doco:TableBox`). Each mention is a `mito:Mention` linking that sentence to the entity, and the
citing sentences of C4O are the same sentence nodes. Old Electrochemical Society PDFs with a broken text layer
may get no sections; their sentences then keep only the page.

### Literature layer: approaches, what each paper offers them, and which sections are needed

`segments.py` reads only titles, abstracts, introductions and section names (about 1.5 pages per paper, one LLM
request per group of up to 15 related papers) and finds:

- **Approaches**: the different ways of solving the research problem the project's papers share, as their
  introductions review them (e.g. for the oxidative degradation of amine sorbents: modifying the amine structure,
  adding additives, changing the support, adapting the operating conditions). The goal is an algorithm pool that
  covers every approach, so none is left out. A later group reuses the approaches and adds one only when none fits
  (no limit on their number; approaches the papers only mention as alternatives count too, and variants of one
  procedure stay one approach). `segments.relabel_all()` has every paper read again with the current approaches as
  the vocabulary (done once when the earlier limit of 25 was dropped); a paper keeps its labels until its new
  request succeeds.
- **New approaches first in the download recommendations**: an approach no paper of the project offers a method
  for (`segments.without_method()`) is known only from sentences that describe or name it. The works those
  sentences cite (up to 3 per approach) head the "download next" list (`discover.recommended`), above the manual
  download list, because each of them can add a new approach to the algorithm pool. The 📥 To download tab shows
  three groups (🧭 new approaches, 📌 download list, recommended); every paper shows the pipeline stage and
  approach it would serve ("new approach" when the pool has no method for it yet) and why it is recommended.
- **What each paper offers each approach**: a paper can serve several approaches, and for each one it plays one or
  more roles: method (a usable method or algorithm), benchmark (a usable dataset, benchmark or test protocol),
  theory (the mechanism or model behind it), problem (observations and measurements), review.
- **Per section**: its approaches and roles, and whether it is needed at all:
  1. *skipped by rule (no LLM)*: references, acknowledgements, author information, funding, declarations, front
     matter: about a fifth of the text;
  2. *roles by rule*: Methods / Materials -> method, Introduction / Background -> problem (and theory),
     Evaluation / data -> benchmark, Abstract / Conclusion -> every role;
  3. *roles by the LLM*: Results, Discussion, Appendix and sections without a known role, judged by their title;
  4. *not needed*: sections whose title clearly shows content no approach needs (proofs, derivations of known
     results, instrument lists, raw data tables, notation, long surveys of other work). When unsure, the LLM keeps
     the section; the abstract, introduction and conclusion are always kept, and so is a long section under a
     label-like title such as "Keywords" (a mis-detected heading over body text). Chemistry papers have hardly any
     such sections (none in the 12 CO2-capture test papers); theory and machine-learning papers with proofs in
     their appendices have many.

When the extraction model gets text (Claude, OpenAI, see `EXTRACT_INPUT`), new papers are labelled BEFORE their
extraction, and the extraction reads only the needed sections. With PDF input (Gemini) they are labelled after.
Afterwards `segments.concept_labels(paper)` puts every entity into the approaches of the sections it is mentioned
in, so the methods, datasets and metrics of each approach form its part of the algorithm pool.

The **🧭 Approaches** tab shows the approach x role table: per approach its description, which papers offer usable
methods, datasets, theory, problem evidence and reviews (click one to open it), and the algorithm pool (methods,
datasets, metrics found in the sections about it). The paper details show each section's labels (Structure: green
= role from the rhetorical role, yellow = role from the LLM, blue = approach, grey = skipped or not needed).

Known limits: the names and the number of approaches vary between runs (4 in two runs on the test papers, with
different wording); a general "Results and Discussion" gets the paper's own approaches and roles; an earlier version
that split sections into parts by content and extracted each role separately saved nothing (pilot below).

### Question template (any field of science)

"🧩 Structure" in Find papers turns a question into a template and a small knowledge graph of the project
(`question.py`); Search and ★ Key papers can then use it ("use for Search / Key papers").

| Slot | Meaning | Vocabulary |
|---|---|---|
| question type | effect, mechanism, comparison, method, prediction, dataset, overview | fixed list |
| object of interest, property, matrix | the dependent variable: what is measured, of what, in what | I-ADOPT `iop:Variable` |
| factor | the independent variable / intervention | I-ADOPT `iop:Variable` |
| relation + polarity | factor -> property: affects, correlates, ...; positive, negative, non-linear, no effect, unknown | Relation Ontology (e.g. RO_0002304 "causally upstream of, positive effect") |
| method | a method or tool the question is about | |
| conditions | quantity, comparator, value, unit; normalised to SI (70 °C = 343.15 K) | QUDT units |

1. One LLM request fills the slots (JSON Schema, so the output is always valid; the LLM never writes RDF). The
   polarity stays "unknown" when the question asks for it. Every slot can be corrected in the UI ("Update links").
2. Every concept is linked to an ontology term by asking online lookup services, never by downloading an
   ontology: the TIB Terminology Service (about 200 ontologies: ChEBI, GO, ENVO, PhySH, CSO, EMMO, BattInfo, OEO,
   ...) and Wikidata, in the order the domain suggests (chemistry: ChEBI first; computer science: Wikidata, CSO).
   Only exact matches of the name or a synonym count; ion / radical spellings and meanings that do not fit the
   domain are skipped ("transformer" in AI is not the electrical device). A compound term without its own entry is
   linked through its parts ("CO2 adsorption capacity" -> ChEBI carbon dioxide + adsorption). A concept no ontology
   has (a new method) stays text only with the LLM's synonyms. Lookups are cached in `grounding_cache.json`
   (program folder, shared by all projects).
3. Kept per concept (lexical grounding): IRI, label, the synonyms researchers write in English papers
   (abbreviations, formulae; other languages, E-numbers, CamelCase class names and narrower terms are left out)
   and the broader terms.
4. The template is checked with SHACL (pySHACL): question type and domain required, a variable needs a property
   or object; a concept without any ontology link is only an info, a unit without a QUDT unit a warning.
5. It becomes queries: OpenAlex boolean queries `(names of A) AND (names of B)` (most specific first, then pairs,
   then one step broader), short queries for the sources without boolean search, and a sentence for search by
   meaning and ranking. The concepts of your own knowledge graph that match a slot are shown ("in your library").

The question graph (Turtle, "⬇ RDF") and all questions in "⬇ Export RDF": a `kg:ResearchQuestion` with I-ADOPT
variables, the RO relation and polarity, concepts as `skos:Concept` (the ontology IRI itself when linked, with
`skos:altLabel` / `skos:broader`, parts as `kg:hasComponent`), conditions as `iop:Constraint` with a QUDT unit and
the SI value.

### Clarifying the question's concepts, and the project's background classes

After the template is filled and linked (see above), `question.py` clarifies what is still unclear, and
`background.py` turns the result into the schema for the project's background knowledge.

- **Clarification (1 LLM request per question)**: for every concept the LLM checks whether the linked ontology term
  has the meaning of the question (it sees the term's definition; e.g. a biomedical "aging rate" for the ageing of
  a sorbent is dropped), defines it as "X is a <broader term> that ..." and lists its broader terms. For a concept no
  ontology has, the broader terms are looked up from the closest one up, in the domain's own ontologies; the first
  found **anchors** it ("amine sorbent" -> a kind of Wikidata "sorbent"), but never a class too general to say
  anything (entity, process, chemical substance, product, ...). The user is **asked** only when a term is vague
  (several meanings that would find different papers, e.g. "DAC materials" -> amine-based solid sorbents or MOFs;
  click one) or when nothing anchors it.
- **Background classes**: the knowledge graph keeps fixed, predefined types for methods, tasks, datasets, metrics,
  results and theories. Only the background knowledge (materials / systems, concepts, conditions) gets types from
  ontologies: the union of the classes all questions of the project are linked or anchored to, each under a core
  type, with a version that changes when a question adds a class (shown in the question panel with the number of
  entities in each).
- **Classifying entities**: every material / concept / condition entity is put into one of these classes, as
  "is" (the same thing: PEI = polyethylenimine) or "a kind of" (TEPA/SiO2 is a kind of sorbent, SBA-15 a kind of
  silicon dioxide): by name or synonym first (no LLM), else one LLM request per 120 entities. Old papers are not
  read again (their entities are classified from names and descriptions); new papers' entities are classified at
  the end of the run that adds them, after synonym merging, and all entities again only for classes a new question
  adds. The class is shown in the entity's details and exported as `skos:exactMatch` / `skos:broadMatch`.

Known limits: the parts of a compound term are not checked for their meaning (e.g. "degradation" can be linked to
a biological "catabolic process"); the LLM's judgement of vague terms varies between runs.

## Daily automatic download

The box at the top of the **📥 To download** tab switches it on or off (`autodownload.py`, settings in
`autodownload.json`). Once a day (from the set hour, while the program runs) it downloads up to *n* papers of that
list for the current project, best first (before them the best new papers of a web search for the project's
research question, last years only, no LLM), but only while at most *m* papers wait for processing and the LLM quota is
not used up, and queues them for processing. Open-access PDFs only (the paper's links, Unpaywall, Semantic Scholar,
arXiv, ACL Anthology, OpenAlex, CORE; with ELSEVIER_API_KEY / WILEY_TDM_TOKEN / SPRINGER_API_KEY in `.env` first the publisher's API for
papers the university licenses), kept only when the title is on its first pages; a paper without a free PDF
goes on the download list and into the project's Zotero collection. A paper is tried once. No site's login or robot
protection is bypassed. History per project in `<project>/.paperkg/autodownload.json` (shown in the box).

## Checks (verification without an LLM)

The **✔ Checks** tab shows deterministic checks of the current project. They run after every processing run
(`pipeline.finish_when_idle`) and with the **Run checks** button; only **Remove fabricated, mark weak** changes the
knowledge base (after a confirmation). Results are kept in `<project>/.paperkg/checks/`.

- **Evidence sentences** (`evidence_check.py`): every sentence the LLM quoted must be in the PDF. The match is the
  share of the quote's content words found in order around its best place in the paper (a page joined with the
  next; letters instead of words when the PDF glues words together): ≥ 0.7 grounded, 0.5–0.7 weak (kept, shown),
  < 0.5 fabricated. For new papers, relations and mentions with a fabricated quote are dropped before they reach the
  graph (`pipeline.ingest`) and listed in the paper's metadata (`dropped_unsupported`). Test on 2,556 quotes: none
  of the paper's own quotes fabricated; 298 of 300 quotes checked against another paper below 0.5.
- **Relation rules** (`kg_rules.py`, SHACL shapes in `shapes/kg_claims.ttl`): every relation with its quotes as an
  RDF claim. K1 the numbers of a result / condition / metric and K2 the chemical formulas of its ends must be written
  in its quotes (K2 also names look-alike mix-ups such as HO2 for OH); K3 weak quote; K4 the quote names neither end
  (info); K5 no quote; K6 the entity types at both ends must be allowed for the relation (domain / range of the 14
  relation types in `shapes/kg_relations.ttl`); K7 one name must not be used for two disjoint entity types; K8 the
  quote names both ends but no word on the spaCy dependency path between them states the relation, and an NLI model
  (`cross-encoder/nli-deberta-v3-xsmall`, CPU) does not find it entailed either; K9 the NLI model reads the quote as
  contradicting the relation (info only: on scientific sentences it often misreads abbreviations); K10 two names merged
  as one material are different molecules (OPSIN name → structure, RDKit InChIKey, or the atoms of a formula; e.g.
  "NO" merged into "n-Octane"). Names include the abbreviations each paper defines ("monoethanolamine (MEA)",
  Schwartz–Hearst) and chemical names of the same molecule (`textcheck.py`). Needs `spacy` + `en_core_web_sm`,
  `py2opsin` + a Java runtime, `rdkit`, `sentence-transformers`; a missing tool skips its rule.
- **Rate data** (`rates.py`, no LLM): every rate constant, Arrhenius parameter, barrier, reaction enthalpy and bond
  energy written in the papers' text, with temperature, pressure, species, method (experiment / theory / SAR /
  review) and the sentence; k in cm³ molecule⁻¹ s⁻¹, energies in kJ/mol. Unreadable PDF text (lost exponents or
  minus signs) is flagged, not guessed. The k values of one species + OH near 298 K are compared across papers
  (spread above ×2 marked). Values in tables are not read (their columns are lost in the text layer).
- **🕸 Approach graph** (Approaches or Checks tab): all approaches as a directed graph over the main graph, columns =
  pipeline stages, colour = reproduction status; A → B when B's papers cite A's or B's methods use / are based on /
  are grounded in A's. Click an approach for the graph of its checks: reproduction (each paper result and each check
  ✓ / ≈ / ✗ / –), evidence sentences, relation rules and rate data; click a check to open the PDF at its sentence.
- **Method atoms** (`atomcheck.py`, Checks tab, MCP tool `atom_review_list`): every atom of the methodology layer
  (the one-line Python operations generated code is built from) against the sentences it cites. A1 every number of
  its code or action must be written there (also as a percentage, a power of ten such as 10⁻¹³ or 10^{-13}, or with a
  reference number glued to it); A2 the same for names (levels of theory, formulas, with a few gas synonyms such as
  N2 = nitrogen); in the method's other sentences = Warning (wrong sentence cited), in none = Violation (the model
  brought it in); A3 only cited-work or scanned sentences (info); A4 the NLI model finds no cited sentence that
  entails the action; A5 (button, paid) the LLM judges the 40 highest-ranked atoms, 20 per request, cached.
  **Review order** = risk × impact × weight: risk from inferred / described and A1–A5; impact = share of the
  method's atoms that are the atom itself or read its outputs later (a wrong early atom spoils the rest); weight
  = 1 + ln(1 + relations that use or build on the method), at most 2. The expert's verdicts (correct / wrong /
  unclear, `checks/atom_reviews.json`) set the risk to 0 or 1 while the atom is unchanged; verdicts on a fixed
  random audit sample of the other atoms give the error rate of the part nobody reads (95 % Wilson interval).
  Command line: `python atomcheck.py "<project>" [--llm 40]`. First run, project "Amine OH reactions"
  (2026-12-09): 1619 atoms, 11 with a violation, 285 with a warning (264 of them A4).
- **Reproduced results** (`examples/verify_reactions.py`, `examples/reproduce*.py`, specs in
  `examples/verify_specs/`): results of papers recomputed by code from the data the paper prints, one entry per
  approach of the literature layer, also shown as badges in the 🧭 Approaches tab (✓ reproduced, ⚠ reproduced and
  the paper contradicts itself, ◐ partly, ƒ formula only, – not reproducible here, with the reason). Every table is
  parsed from the knowledge-base text; values read from a page image are marked as such.
- **Generated reactions**: atom, charge and spin balance of the amine + OH reactions of `examples/amine_oh_graph.py`,
  rules R1–R7 on their literature evidence, formulas of papers against `examples/kinetics.py` (SymPy, pint) and
  controlled-language facts (`examples/cnl_check.py`: the LLM restates a cited sentence in Attempto Controlled
  English templates, the APE parser (github.com/Attempto/APE, run locally with SWI-Prolog; domain words in
  `examples/verify_specs/ace_lexicon.pl`) turns it into a DRS or rejects it, the fact is read from the DRS, and every
  name and number must be in the original sentence). Install: SWI-Prolog (`winget install SWI-Prolog.SWI-Prolog`),
  clone APE and run its `make_exe.bat`; set `APE_EXE` if `ape.exe` is not in `D:\RFC project	ools\APE`.

The Turtle export also types species nodes as OntoSpecies:Species and level-of-theory method nodes as
OntoCompChem:LevelOfTheory (`ontology_map.py`); generated reactions and printed Arrhenius expressions are written
with OntoKin terms to `checks/reactions_ontokin.ttl`.

## Benchmarks

`benchmarks/retrieval_eval.py` measures the passage retrieval (BGE vectors, BM25, fusion, relevance threshold) on
QASPER and SciFact without an LLM; results of 2026-11-22 in `benchmarks/RESULTS_2026-11-22.md`.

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

`benchmarks/role_extraction_pilot.py` (an experiment record, not part of the pipeline) compares role-based concept
extraction (each role of a paper reads only its parts of the segment layer, with the entity types of that role,
and gives each entity its paragraph and a verbatim quote) with the current whole-paper extraction: entities found
by both or only one, how many have an exact position, requests, characters sent and time. It writes
`role_pilot.md`, a checklist of the entities only one side found. On 6 CO2-capture papers it found 129 entities
against 61 (92 % with an exact paragraph) but needed 3.5 requests per paper and sent 89 % of the text, so the
segment layer was reduced to section labels. Run it on a copy of a knowledge base:

```
python benchmarks/role_extraction_pilot.py <copy of knowledge_base.db> --papers 6 --out <folder>
```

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
   │     ├── structure.py   sections, paragraphs, sentences, figures (DoCO / DEO) and positions
   │     ├── grobid.py      GROBID client (local server): TEI XML -> structure format
   │     ├── citations.py   in-text citation counts and sentences (C4O) + citation types (CiTO)   [1 LLM request]
   │     ├── kb.py          write papers, nodes, edges, sentences into SQLite
   │     ├── search.py      split the PDF into paragraphs + full-text index (SQLite FTS5)
   │     ├── graphrag.py    paragraph vectors, graph ↔ paragraph pointers          [local embeddings]
   │     └── at the end of the run: canon.py (merge synonyms, NetworkX)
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
`vectors`, `links` (graph ↔ paragraph pointers), `aliases` (merged synonyms), `batches`,
`manual_downloads` (papers to download by hand), `structure` (sections, paragraphs, sentences, figures of every paper).

## Tools and libraries

| Purpose | Tool | Runs where | Notes |
|---|---|---|---|
| Web server / API | FastAPI, Uvicorn, Pydantic | local | one process; the browser talks to `127.0.0.1:8765` |
| Web UI | plain HTML + JavaScript, vis-network 9.1.9 | browser | vis-network is bundled in `static/vendor/` (works offline) |
| PDF reading, rendering, sentence positions | PyMuPDF (`pymupdf` 1.x) | local | text blocks = paragraphs; pages rendered as PNG for the viewer |
| Paper structure (optional, default when running) | GROBID 0.8.2 (`lfoppiano/grobid` Docker image, CRF models) | local server, port 8070 | sections, paragraphs, sentences with positions; fallback: PyMuPDF rules |
| Paper metadata | OpenAlex API, Semantic Scholar API (`requests`) | internet, free, no key | DOI / arXiv / title lookup, citation counts, reference lists |
| All LLM requests | LiteLLM (`litellm`): one interface to Gemini, Claude, OpenAI, Ollama and other providers | cloud or local | model per task in `.env`; structured JSON output |
| Batch API | Google Gen AI SDK (`google-genai`) | cloud, needs billing | only for Gemini models (half price) |
| Token and cost monitoring (optional) | Langfuse via LiteLLM `langfuse_otel` (`opentelemetry-exporter-otlp-proto-http`) | cloud.langfuse.com or self-hosted | on when `LANGFUSE_*` keys are set; prompts and answers redacted by default |
| Knowledge base | SQLite (Python built-in) with FTS5 full-text search (BM25) | local | one file per project |
| Embeddings | fastembed (ONNX Runtime) with BAAI/bge-base-en-v1.5 | local CPU | ~0.2 GB model; ~0.2 s per paragraph |
| Graph algorithms | NetworkX | local | synonym groups (connected components), groups of related papers (Louvain) |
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
| `structure.py` | paper structure (DoCO), rhetorical roles of sections (DEO), positions of located sentences; GROBID or PyMuPDF rules |
| `grobid.py` | GROBID client: TEI XML -> the structure format of `structure.py` |
| `layoutsplit.py` | splits paragraphs GROBID joined, by indent and spacing on the page |
| `content_labels.py` | what each paragraph is about, labelled by Claude Code (command line) or by `LABEL_MODEL` |
| `steptrace.py` | traces a method step through the sentence-level citation graph to the cited works that describe it |
| `zotero_import.py` | copies PDFs from Zotero (the project's collection, or papers on its download list) into the project |
| `zotero_sync.py` | optional: Zotero Web API - the project's collection and its papers as items (with ZOTERO_API_KEY) |
| `citations.py` | in-text citation counts and citing sentences (C4O), citation types (CiTO) |
| `rdf.py` | RDF (Turtle) export with FaBiO, DoCO / DEO, MiTO, CiTO, C4O |
| `question.py` | question template (I-ADOPT, RO, QUDT), online ontology linking (TIB, Wikidata), clarification, SHACL check, queries |
| `background.py` | the project's background classes (from its questions) and the classification of entities into them |
| `segments.py` | literature layer: approaches, what each paper offers them, roles and approaches of each section, sections no approach needs; approach x role table and algorithm pool (rules + one LLM request per group of papers, titles / abstracts / introductions / section names only) |
| `locate.py` | finds quoted sentences in the PDF (paragraph and line positions for highlighting) |
| `kb.py` | knowledge base (SQLite file `knowledge_base.db`) |
| `search.py` | bottom layer: paragraph chunks + full-text index (BM25) |
| `embed.py` | local embedding model and vector storage |
| `graphrag.py` | graph ↔ paragraph pointers, graph + vector hybrid retrieval |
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
4. Optional but recommended, for better paper structure: install Docker Desktop (docker.com), start it, and run
   once `docker run -d --restart unless-stopped --name grobid -p 8070:8070 lfoppiano/grobid:0.8.2`
   (about 0.5 GB; the GROBID server then starts with Docker). The program uses it at `http://localhost:8070`
   (`GROBID_URL` in `.env`) and falls back to its own rules when it is not running.
