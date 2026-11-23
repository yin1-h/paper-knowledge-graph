"""Passage retrieval without an LLM, on two public benchmarks, with the program's own retrieval parts:
BGE vectors (embed.py), BM25 keyword search (SQLite FTS5 with search._fts_query), Reciprocal Rank Fusion
(k = 60, top 20 of each list, as graphrag.retrieve) and the relevance threshold graphrag.RELEVANCE_MIN.
The graph list of graphrag.retrieve needs a knowledge graph extracted by the LLM, so it is left out: the numbers
are those of the program's retrieval for a paper whose graph adds nothing.

  QASPER (Dasigi et al., 2021; allenai/qasper, test split): questions about one NLP paper, annotated with the
          paragraphs that answer them. Retrieval inside the question's paper (the program searches all papers of
          a project; a project of one paper is the easy case). Gold = evidence paragraphs of any annotator.
  SciFact (Wadden et al., 2020; dev claims): a claim and a corpus of 5,183 abstracts; gold = the abstracts
          annotated with evidence. Retrieval over the whole corpus, like a project with 5,183 papers.

Usage (from the program folder; data in benchmarks/data, see README there):
  python benchmarks/retrieval_eval.py qasper [n]   # n: only the first n papers of the test split
  python benchmarks/retrieval_eval.py scifact
Vectors are cached in benchmarks/runs/retrieval/, so a rerun only scores.
"""
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks" / "data"
RUNS = ROOT / "benchmarks" / "runs" / "retrieval"
os.chdir(ROOT)                      # embed.py finds its model in ./models
sys.path.insert(0, str(ROOT))

import embed                        # noqa: E402
from search import _fts_query       # noqa: E402

RELEVANCE_MIN = 0.62                # graphrag.RELEVANCE_MIN (copied: importing graphrag opens the knowledge base)
K_LIST = 20                         # each list contributes its top 20 to the fusion, as in graphrag.retrieve
KS = (1, 3, 5, 10)


# ---------------------------------------------------------------- retrieval (the program's parts)

class Index:
    def __init__(self, texts: list, cache: Path):
        self.texts = texts
        if cache.exists():
            self.vecs = np.load(cache)
        else:
            t = time.time()
            self.vecs = embed.encode(texts)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, self.vecs)
            print(f"  embedded {len(texts)} passages in {time.time() - t:.0f} s")
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE p USING fts5(text)")
        self.db.executemany("INSERT INTO p (rowid, text) VALUES (?, ?)", [(i, x) for i, x in enumerate(texts)])

    def rank(self, query: str, ids=None):
        """Lists for one question; `ids` restricts the search to some passages (one paper)."""
        qv = embed.encode_query(query)
        cand = np.arange(len(self.texts)) if ids is None else np.asarray(ids)
        sims = self.vecs[cand] @ qv
        order = cand[np.argsort(-sims)]
        sim = dict(zip(cand.tolist(), sims.tolist()))
        match = _fts_query(query)
        kw = []
        if match:
            sql = "SELECT rowid FROM p WHERE p MATCH ?" + \
                  (f" AND rowid IN ({','.join(map(str, cand.tolist()))})" if ids is not None else "") + \
                  " ORDER BY bm25(p) LIMIT 50"
            kw = [r[0] for r in self.db.execute(sql, (match,))]
        vec = order[:50].tolist()
        fused = {}
        for lst in (vec[:K_LIST], kw[:K_LIST]):
            for r, c in enumerate(lst):
                fused[c] = fused.get(c, 0) + 1 / (60 + r)
        fusion = sorted(fused, key=fused.get, reverse=True)
        program = [c for c in fusion if sim[c] >= RELEVANCE_MIN]
        return {"vector": vec, "bm25": kw, "fusion": fusion, "program": program}, sim


def score(rows, systems=("bm25", "vector", "fusion", "program")):
    """rows: [(lists, gold set)] -> recall@k and hit@k (at least one gold passage in the top k)."""
    out = {}
    for s in systems:
        rec = {k: [] for k in KS}
        hit = {k: [] for k in KS}
        for lists, gold in rows:
            for k in KS:
                top = set(lists[s][:k])
                rec[k].append(len(top & gold) / len(gold))
                hit[k].append(float(bool(top & gold)))
        out[s] = {"recall": {k: float(np.mean(v)) for k, v in rec.items()},
                  "hit": {k: float(np.mean(v)) for k, v in hit.items()}}
    return out


def table(title, res, n, extra=""):
    lines = [f"{title}: {n} questions{extra}", f"{'':10}" + "".join(f"{'R@' + str(k):>8}" for k in KS) +
             "".join(f"{'Hit@' + str(k):>8}" for k in KS)]
    for s, m in res.items():
        lines.append(f"{s:10}" + "".join(f"{m['recall'][k]:8.1%}" for k in KS) +
                     "".join(f"{m['hit'][k]:8.1%}" for k in KS))
    return "\n".join(lines)


# ---------------------------------------------------------------- QASPER

def qasper(n_papers=0):
    import pyarrow.parquet as pq
    papers = pq.read_table(DATA / "qasper" / "test.parquet").to_pylist()
    if n_papers:                    # the first n papers of the test split (embedding all takes hours on a CPU)
        papers = papers[:n_papers]
    texts, owner, rows_q = [], [], []
    for pi, p in enumerate(papers):
        start = len(texts)
        index = {}
        for paras in p["full_text"]["paragraphs"]:
            for para in paras:
                para = re.sub(r"\s+", " ", para or "").strip()
                if len(para) >= 20 and para not in index:
                    index[para] = len(texts)
                    texts.append(para)
                    owner.append(pi)
        ids = list(range(start, len(texts)))
        qas = p["qas"]
        for q, answers in zip(qas["question"], qas["answers"]):
            gold = set()
            for a in answers["answer"]:
                if a.get("unanswerable"):
                    continue
                for ev in a.get("evidence") or []:
                    ev = re.sub(r"\s+", " ", ev).strip()
                    if not ev.startswith("FLOAT SELECTED") and ev in index:
                        gold.add(index[ev])
            if gold and ids:
                rows_q.append((q, ids, gold))
    print(f"QASPER test: {len(papers)} papers, {len(texts)} paragraphs, {len(rows_q)} questions with text evidence")
    idx = Index(texts, RUNS / f"qasper{n_papers or ''}_vecs.npy")
    rows, emptied, gold_cut, sizes = [], 0, 0, []
    for q, ids, gold in rows_q:
        lists, sim = idx.rank(q, ids)
        rows.append((lists, gold))
        sizes.append(len(ids))
        emptied += not lists["program"]
        gold_cut += all(sim[g] < RELEVANCE_MIN for g in gold)
    res = score(rows)
    extra = (f", {np.mean(sizes):.0f} paragraphs per paper on average\n"
             f"threshold {RELEVANCE_MIN}: no passage left for {emptied / len(rows):.1%} of questions; "
             f"every gold paragraph below it for {gold_cut / len(rows):.1%}")
    return res, len(rows), extra


# ---------------------------------------------------------------- SciFact

def scifact():
    corpus = [json.loads(l) for l in open(DATA / "scifact" / "data" / "corpus.jsonl", encoding="utf-8")]
    texts = [d["title"] + ". " + " ".join(d["abstract"]) for d in corpus]
    pos = {d["doc_id"]: i for i, d in enumerate(corpus)}
    claims = [json.loads(l) for l in open(DATA / "scifact" / "data" / "claims_dev.jsonl", encoding="utf-8")]
    print(f"SciFact dev: {len(claims)} claims, corpus {len(texts)} abstracts")
    idx = Index(texts, RUNS / "scifact_vecs.npy")
    rows, nei_best, ev_best, emptied = [], [], [], 0
    for c in claims:
        lists, sim = idx.rank(c["claim"])
        best = max(sim.values())
        if c["evidence"]:
            gold = {pos[int(d)] for d in c["evidence"]}
            rows.append((lists, gold))
            ev_best.append(best)
            emptied += not lists["program"]
        else:
            nei_best.append(best)
    res = score(rows)
    extra = (f" with evidence ({len(nei_best)} claims without evidence left out)\n"
             f"threshold {RELEVANCE_MIN}: no passage left for {emptied / len(rows):.1%} of claims with evidence; "
             f"best similarity, mean: claims with evidence {np.mean(ev_best):.3f}, without {np.mean(nei_best):.3f}")
    return res, len(rows), extra


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "qasper"
    if name == "qasper":
        n_papers = int(sys.argv[2]) if len(sys.argv) > 2 else 0
        res, n, extra = qasper(n_papers)
        name = f"qasper{n_papers or ''}"
    else:
        res, n, extra = scifact()
    text = table(name, res, n, extra)
    print(text)
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    (RUNS / f"{name}.json").write_text(json.dumps({"n": n, "results": res}, indent=2), encoding="utf-8")
