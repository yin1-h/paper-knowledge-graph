"""Question answering, passage-first: the main job is to FIND the passages that answer a question, so the
reader can check them in the PDF. A written summary of those passages is optional.

  find(question)       graph + vector hybrid retrieval (graphrag.py), local, about 1-2 seconds, no LLM:
                       ranked passages, each with the sentence that best matches the question
  summarize_stream()   optional: the local model (or a cloud LLM) reads the same passages and the
                       knowledge-graph triples and writes a short answer; every sentence ends with [n], where n
                       is the passage's number in the result list. Citations to passages that were not given
                       are removed; uncited sentences get the closest passage marked [~n].
                       engine "deep": PaperQA2 answers from the same passages instead (deep.py).
Questions are in English (the papers are in English).
"""
import queue
import re
import threading

import embed
import graphrag
import llm_local
from extractor import RELATION_TYPES, generate_text, last_model

LIMITS = {  # the local model reads slowly on the CPU, so it gets less material
    "local": {"chunks": 6, "chars": 900, "paths": 15},
    "gemini": {"chunks": 10, "chars": 1500, "paths": 40},
}
AUTO_CITE_MIN = 0.65  # minimum BGE similarity between a sentence and a passage for an automatic citation

SYSTEM = """You summarize passages from a private library of research papers, using ONLY the material in the user message.

Material:
- Knowledge-graph triples: relations extracted from the papers. Use them to see how things connect; they are not evidence.
- Passages [n]: original paragraphs from the PDFs. These are the evidence.

Rules:
1. Every sentence MUST end with the numbers of the passages that support it, e.g. "... embeds physical laws in the loss [1][4]."
2. Only cite numbers that appear in the material. Never use your own background knowledge.
3. If the passages do not answer the question, say so in one sentence.
4. Combine what different papers say. For "What is X?" questions: a one-sentence definition first, then how it works, then how the papers use it.
5. At most 6 sentences or bullet points."""
REMINDER = "Remember: end EVERY sentence with its passage numbers like [1]."


def find(question: str) -> dict:
    """The passages for a question, ranked, with focus sentences and the retrieval trace."""
    r = graphrag.retrieve(question.strip(), k_chunks=10)
    return {"passages": [_passage(c, i + 1) for i, c in enumerate(r["chunks"])], "trace": _trace(r),
            "best_similarity": r["best_similarity"], "min_similarity": graphrag.RELEVANCE_MIN}


def _passage(c, n):
    return {"n": n, "id": c["id"], "title": c["title"], "paper_id": c["paper_id"], "file_hash": c["file_hash"],
            "page": c["page"], "text": c["text"], "focus": c.get("focus", ""), "via": c.get("via", []),
            "score": c.get("score", 0), "similarity": c.get("similarity", 0),
            "loc": {"page": c["page"], "paragraph": [c["bbox"]], "sentence": c.get("focus_rects", [])}}


def _trace(r: dict) -> dict:
    """How the passages were found; shown in the UI and used to highlight the subgraph."""
    return {
        "anchors": r["anchors"],
        "paths": [{**p, "relation_text": RELATION_TYPES.get(p["relation"], p["relation"])} for p in r["paths"]],
        "communities": [{"title": c["title"], "summary": c["summary"]} for c in r["communities"]],
        "subgraph": r["subgraph"],
    }


def build_context(question, engine):
    r = graphrag.retrieve(question.strip(), k_chunks=10)
    limits = LIMITS[engine]
    chunks = r["chunks"][:limits["chunks"]]
    parts = []
    if r["paths"]:
        parts.append("## Knowledge-graph triples\n" + "\n".join(
            f"- {p['source']} --{p['relation']}--> {p['target']}" for p in r["paths"][:limits["paths"]]))
    parts.append("## Passages\n" + "\n\n".join(
        f"[{i + 1}] ({c['title']}, page {c['page'] + 1})\n{c['text'][:limits['chars']]}" for i, c in enumerate(chunks)))
    return "\n\n".join(parts), chunks


def _generate(engine, messages, on_token=None, max_tokens=600):
    """Returns (answer text, the exact model that wrote it)."""
    if engine == "local":
        return llm_local.chat(messages, max_tokens=max_tokens, on_token=on_token), llm_local.model_id()
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    text = generate_text(messages[-1]["content"], system=system)
    if on_token:
        on_token(text)
    return text, last_model()


def summarize_stream(question: str, engine: str = "local"):
    """Events for the UI: {"type": "status" | "token" | "done", ...}."""
    if engine == "deep":
        yield {"type": "status", "text": "PaperQA2 is checking every passage with the LLM, then answering (1-2 minutes)..."}
        import deep
        text = _clean_citations(deep.answer(question), 10)
        yield {"type": "done", "answer": text, "uncited": _uncited(text), "model": last_model()}
        return
    if engine == "local" and not llm_local.available():
        yield {"type": "status", "text": "First use: downloading the local model (about 2 GB, only once)..."}
    context, chunks = build_context(question, engine)
    yield {"type": "status", "text": "Reading the passages..." +
           (" (local model on the CPU, about 1 minute)" if engine == "local" else "")}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Material:\n\n{context}\n\nQuestion: {question}\n\n{REMINDER}"}]
    q = queue.Queue()

    def run():
        try:
            q.put(("ok", _generate(engine, messages, on_token=lambda t: q.put(("tok", t)))))
        except Exception as e:
            q.put(("err", e))

    threading.Thread(target=run, daemon=True).start()
    while True:
        kind, value = q.get()
        if kind == "tok":
            yield {"type": "token", "text": value}
        elif kind == "err":
            raise value
        else:
            text, model = value
            break
    text = _clean_citations(_auto_cite(text, chunks), len(chunks))
    yield {"type": "done", "answer": text, "uncited": _uncited(text), "model": model}


def _sentences(text: str) -> list:
    """Split into sentences; [n] right after the full stop belongs to that sentence
    (small models often write "... batteries. [1]")."""
    return re.findall(r"[^.!?\n]+(?:[.!?]+|$)(?:\s*\[[^\]]*\])*\s*|\n+", text)


def _auto_cite(text: str, chunks: list) -> str:
    """Sentences without a citation get the closest passage, marked [~n] (please check)."""
    parts = _sentences(text)
    todo = [i for i, s in enumerate(parts) if len(s.strip()) > 15 and "[" not in s and not s.strip().startswith("#")]
    if not todo or not chunks:
        return text
    sims = embed.encode([parts[i].strip() for i in todo]) @ embed.encode([c["text"] for c in chunks]).T
    for row, i in enumerate(todo):
        best = int(sims[row].argmax())
        if sims[row, best] >= AUTO_CITE_MIN:
            sent = parts[i].rstrip()
            end = re.search(r"[.!?]+$", sent)
            cut = end.start() if end else len(sent)
            parts[i] = sent[:cut] + f" [~{best + 1}]" + sent[cut:] + parts[i][len(sent):]
    return "".join(parts)


def _clean_citations(text: str, n_passages: int) -> str:
    """Remove citation numbers that do not exist in the passage list; also accept [1, 3] and [C1]."""
    def replace(match):
        auto = "~" if "~" in match.group(0) else ""
        nums = [int(x) for x in re.findall(r"\d+", match.group(1)) if 1 <= int(x) <= n_passages]
        return "".join(f"[{auto}{x}]" for x in dict.fromkeys(nums))
    return re.sub(r"\[~?((?:C?\d+[,;\s]*)+)\]", replace, text)


def _uncited(answer: str) -> int:
    """Sentences that still have no citation (headings and very short sentences do not count)."""
    return sum(1 for s in _sentences(answer) if len(s.strip()) > 15 and not s.strip().startswith("#") and "[" not in s)
