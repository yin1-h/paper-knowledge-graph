"""Optional deep answer with PaperQA2 (Future-House/paper-qa).

PaperQA2 does not parse the PDFs again here. It gets the same ranked passages that "Find passages" shows
(graph + vector retrieval, graphrag.py) and the local BGE vectors, then runs its own answer procedure:
  1. for every passage, an LLM call writes a short summary of the evidence it holds and scores its relevance
     ("ranking and contextual summarization");
  2. the best evidence goes into one more call that writes the answer with citations.
That is about 8-11 LLM calls per question (the cloud summary uses one), so it is slower and uses more quota,
but the answer is checked passage by passage. PaperQA2 cites the passages by name (P1, P2, ...); these become
[1], [2], ... in the UI, the numbers of the passage list.

The LLM is called through LiteLLM: DEEP_MODEL in .env (a LiteLLM name "provider/model"; empty = KG_MODEL).
"""
import asyncio
import re
from typing import Literal

import embed
import extractor
import graphrag

EVIDENCE_K = 8          # passages PaperQA2 summarizes (one LLM call each)
MAX_SOURCES = 5         # passages the answer may cite


def available() -> bool:
    try:
        import paperqa  # noqa: F401
        return True
    except ImportError:
        return False


def _bge_model():
    from lmi import EmbeddingModel

    class LocalBGE(EmbeddingModel):
        """The same local embedding model as the rest of the program (no API calls for vectors)."""
        name: str = "local-bge"
        mode: Literal["document", "query"] = "document"

        def set_mode(self, mode) -> None:
            self.mode = "query" if "query" in str(mode).lower() else "document"

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.mode == "query" and len(texts) == 1:
                return [embed.encode_query(texts[0]).tolist()]
            return embed.encode(texts).tolist()

    return LocalBGE()


def _settings(name):
    from paperqa import Settings
    s = Settings(llm=name, summary_llm=name, embedding="local-bge", temperature=0.0)
    s.answer.evidence_k = EVIDENCE_K
    s.answer.answer_max_sources = MAX_SOURCES
    s.answer.max_concurrent_requests = 2  # free tiers allow only a few requests per minute
    return s


async def _answer(question: str, chunks: list, name: str) -> str:
    from paperqa import Doc, Docs, Text

    model = _bge_model()
    docs = Docs()
    settings = _settings(name)
    papers = {}
    for c in chunks:
        papers.setdefault(c["paper_id"], []).append(c)
    n_of = {c["id"]: i + 1 for i, c in enumerate(chunks)}
    for k, (pid, group) in enumerate(papers.items(), 1):
        doc = Doc(docname=f"Paper{k}", dockey=pid, citation=group[0]["title"])
        texts = [Text(text=c["text"], name=f"P{n_of[c['id']]}", doc=doc) for c in group]
        vectors = embed.encode([t.text for t in texts])
        for t, v in zip(texts, vectors):
            t.embedding = v.tolist()
        await docs.aadd_texts(texts, doc, settings=settings, embedding_model=model)
    session = await docs.aquery(question, settings=settings, embedding_model=model)
    return session.answer or ""


def _to_numbers(answer: str) -> str:
    """PaperQA2 cites like (P3) or (P3, P5); the UI uses [3][5]."""
    def replace(match):
        return "".join(f"[{n}]" for n in re.findall(r"P(\d+)", match.group(0)))
    answer = re.sub(r"\(\s*P\d+(?:\s*[,;]\s*P\d+)*\s*\)", replace, answer)
    return re.sub(r"\bP(\d+)\b", r"[\1]", answer)


def answer(question: str) -> str:
    if not available():
        raise RuntimeError("PaperQA2 is not installed (pip install paper-qa)")
    chunks = graphrag.retrieve(question.strip(), k_chunks=10)["chunks"]
    if not chunks:
        return "No passages in this project match the question."
    candidates = extractor.candidate_models("deep")  # DEEP_MODEL, then FALLBACK_MODELS
    for i, name in enumerate(candidates):
        try:
            text = _to_numbers(asyncio.run(_answer(question, chunks, name)))
            extractor.record_model(name)   # provenance: the candidate that answered (agent.py reads it)
            return text
        except Exception as e:
            if not ("RateLimit" in type(e).__name__ or "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)):
                raise
            extractor.mark_quota_used(name)
            if i == len(candidates) - 1:
                raise RuntimeError("The LLM quota is used up for now (a deep answer needs about 10 calls). Try "
                                   "again later, use the cloud summary, or set another DEEP_MODEL in .env") from e
