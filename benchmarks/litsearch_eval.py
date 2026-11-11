"""Benchmark of paper finding (discover.py) on LitSearch (Ajith et al., 2024; princeton-nlp/LitSearch on
Hugging Face): 597 literature-search questions written for ACL / ICLR papers, each with the paper(s) that answer it.

LitSearch was made for retrieval inside its own corpus of ~64k papers; here the program searches the open web
(Semantic Scholar, OpenAlex, arXiv, Crossref) as it does for the user, and a gold paper counts as found when a
result has the same title. Only recall is measured: other relevant papers may be found too, and LitSearch does
not list them, so precision would be meaningless.

Usage (from the program folder):
  python benchmarks/litsearch_eval.py prepare                 # download questions + gold titles (~2 min, once)
  python benchmarks/litsearch_eval.py run --mode search --n 50 # "Search" button: no LLM
  python benchmarks/litsearch_eval.py run --mode key --n 20    # "Key papers": about 3 LLM requests per question
  python benchmarks/litsearch_eval.py report --mode key
  python benchmarks/litsearch_eval.py run --mode search --template   # with the question template (question.py):
                                                                     # 1 more LLM request per question to fill it
  python benchmarks/litsearch_eval.py compare --mode search          # the same questions with and without template

Every answer is stored in benchmarks/runs/<mode>/<question index>.json, so an interrupted run (e.g. a used-up
free LLM quota) continues where it stopped; --redo asks again. The user's knowledge base is not touched.

Metrics (averaged over questions; recall = share of a question's gold papers that were found):
  search: R@5, R@10, R@20 of the ranked list and R@all of the 40 results shown
  key:    recall of the chosen key papers, of the shortlist the LLM chose from, and of everything found
          (where a gold paper is lost: never found -> search; found but not shortlisted -> ranking;
          shortlisted but not chosen -> LLM choice)
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "litsearch.json"
RUNS = HERE / "runs"
HF_ROWS = "https://datasets-server.huggingface.co/rows"
HF_PARQUET = "https://huggingface.co/api/datasets/princeton-nlp/LitSearch/parquet/corpus_clean/full"
SAME_TITLE = 0.9  # SequenceMatcher ratio of normalized titles above which two titles name the same paper


def setup():
    """Import the program's modules with its .env, without touching the user's knowledge base."""
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"'))
    import discover
    discover._in_project = lambda: (set(), set())  # badges only; not needed here
    discover.list_manual = lambda: []
    return discover


# ---------- prepare: questions and gold titles ----------

def prepare():
    queries = []
    while True:  # 100 rows per request
        r = requests.get(HF_ROWS, timeout=60, params={"dataset": "princeton-nlp/LitSearch", "config": "query",
                                                      "split": "full", "offset": len(queries), "length": 100})
        r.raise_for_status()
        rows = r.json()["rows"]
        queries += [row["row"] for row in rows]
        if len(rows) < 100:
            break
    print(f"{len(queries)} questions")

    # Gold titles: read only the corpusid and title columns of the corpus (the full files are ~1.5 GB)
    import fsspec
    import pyarrow.parquet as pq
    gold = {c for q in queries for c in q["corpusids"]}
    titles = {}
    files = requests.get(HF_PARQUET, timeout=60).json()
    for n, url in enumerate(files):
        print(f"corpus part {n + 1}/{len(files)}...")
        with fsspec.open(url, "rb", block_size=2 ** 20) as f:
            table = pq.ParquetFile(f).read(columns=["corpusid", "title"])
        for cid, title in zip(table.column("corpusid").to_pylist(), table.column("title").to_pylist()):
            if cid in gold and title:
                titles[cid] = title
    for i, q in enumerate(queries):
        q["id"] = i
        q["gold"] = [titles[c] for c in q["corpusids"] if c in titles]
    usable = [q for q in queries if q["gold"]]
    print(f"{len(usable)} questions with gold titles ({len(gold) - len(titles)} gold papers without a title)")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(usable, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {DATA}")


# ---------- run ----------

def load_questions(args):
    questions = json.loads(DATA.read_text(encoding="utf-8"))
    if args.set:
        questions = [q for q in questions if q["query_set"] == args.set]
    if args.specificity is not None:
        questions = [q for q in questions if q["specificity"] == args.specificity]
    random.Random(args.seed).shuffle(questions)  # the same seed gives the same sample, so runs can be compared
    return questions[:args.n]


def ask(discover, mode, question, template=False):
    t = time.time()
    plan, filled = None, None
    if template:  # fill the question template, link its concepts to ontologies, compile its queries
        import question as Q
        filled = Q.ground(Q.fill(question))
        plan = Q.compile_queries(filled)
    if mode == "search":
        out = discover.search(question, plan=plan)
        answer = {"ranked": [i["title"] for i in out["results"]]}
    else:
        trace = {}
        out = discover.key_papers(question, trace=trace, plan=plan)
        answer = {"picks": [i["title"] for i in out["results"]], "shortlist": trace.get("shortlist", []),
                  "found": trace.get("found", []), "queries": out["queries"], "readings": out["readings"],
                  "notes": out["notes"]}
    answer.update(errors=out["errors"], seconds=round(time.time() - t))
    if filled:
        answer["template"] = {k: filled[k] for k in ("question_type", "domain", "relation")}
        answer["template"]["slots"] = {k: {"term": filled[k]["term"], "linked": (filled[k].get("ground") or {}).get("id"),
                                           "parts": [p["id"] for p in filled[k].get("parts", [])]}
                                       for k in Q.SLOTS if filled[k]["term"]}
        answer["template"]["boolean"] = plan["boolean"]
    return answer


def run(args):
    discover = setup()
    folder = RUNS / (args.mode + ("-template" if args.template else ""))
    folder.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args)
    for n, q in enumerate(questions):
        path = folder / f"{q['id']}.json"
        if path.exists() and not args.redo:
            continue
        print(f"[{n + 1}/{len(questions)}] {q['query'][:90]}")
        try:
            answer = ask(discover, args.mode, q["query"], args.template)
        except Exception as e:  # e.g. LLM quota used up: stop, the next run continues here
            print(f"  stopped: {type(e).__name__}: {str(e)[:200]}")
            break
        path.write_text(json.dumps({"question": q, **answer}, ensure_ascii=False, indent=1), encoding="utf-8")
        hits = recall(q["gold"], answer.get("ranked") or answer.get("picks"))
        print(f"  {answer['seconds']} s, gold found: {hits:.0%}" + (f", source errors: {list(answer['errors'])}"
                                                                   if answer["errors"] else ""))
        time.sleep(args.pause)
    report(args)


# ---------- report ----------

def same_paper(a, b):
    import metadata
    ca, cb = metadata._compact(a), metadata._compact(b)
    # A few LitSearch titles carry extra text from the PDF ("... under a Creative Commons ... license
    # Computational Linguistics", "The 7th Workshop on ..., pages 163-173, <title>"): a long title at the start or
    # end of the other counts (not anywhere inside: "Batch Reinforcement Learning" is not "Multi-Batch Reinforcement ...")
    short, long_ = sorted((ca, cb), key=len)
    inside = len(short) >= 30 and (long_.startswith(short) or long_.endswith(short))
    return ca == cb or inside or \
        SequenceMatcher(None, metadata.norm_title(a), metadata.norm_title(b)).ratio() >= SAME_TITLE


def recall(gold, titles, k=None):
    titles = titles[:k] if k else titles
    return sum(any(same_paper(g, t) for t in titles) for g in gold) / len(gold)


def report(args):
    sys.path.insert(0, str(ROOT))
    folder = RUNS / (args.mode + ("-template" if getattr(args, "template", False) else ""))
    answers = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    if not answers:
        print(f"no answers in {folder}")
        return
    if args.mode == "search":
        columns = {"R@5": ("ranked", 5), "R@10": ("ranked", 10), "R@20": ("ranked", 20), "R@all": ("ranked", None)}
    else:
        columns = {"picks": ("picks", None), "shortlist": ("shortlist", None), "found": ("found", None),
                   "found R@20": ("found", 20)}
    groups = defaultdict(list)
    for a in answers:
        q = a["question"]
        row = {name: recall(q["gold"], a[field], k) for name, (field, k) in columns.items()}
        for g in ("all", q["query_set"], f"specificity {q['specificity']}"):
            groups[g].append(row)

    print(f"\nLitSearch, mode {folder.name}: {len(answers)} questions "
          f"(mean {sum(a['seconds'] for a in answers) / len(answers):.0f} s per question)")
    print(f"{'':22}{'n':>4}" + "".join(f"{c:>12}" for c in columns))
    for g, rows in sorted(groups.items(), key=lambda x: (x[0] != "all", x[0])):
        print(f"{g:22}{len(rows):>4}" + "".join(f"{sum(r[c] for r in rows) / len(rows):>12.1%}" for c in columns))
    errors = defaultdict(int)
    for a in answers:
        for source in a["errors"]:
            errors[source] += 1
    if errors:
        print("source errors (questions affected): " + ", ".join(f"{s} {n}" for s, n in errors.items()))


def compare(args):
    """The questions answered both with and without the template: recall side by side, and where they differ."""
    sys.path.insert(0, str(ROOT))
    field, k = ("ranked", 20) if args.mode == "search" else ("picks", None)
    plain, tpl = RUNS / args.mode, RUNS / (args.mode + "-template")
    rows = []
    for path in sorted(tpl.glob("*.json")):
        other = plain / path.name
        if not other.exists():
            continue
        a, b = json.loads(other.read_text(encoding="utf-8")), json.loads(path.read_text(encoding="utf-8"))
        gold = a["question"]["gold"]
        rows.append((recall(gold, a[field], k), recall(gold, b[field], k), a["seconds"], b["seconds"], a["question"]["query"]))
    if not rows:
        print("no questions answered both ways")
        return
    n = len(rows)
    label = "R@20" if k else "picks"
    print(f"\n{n} questions, {label}: without template {sum(r[0] for r in rows) / n:.1%}, "
          f"with template {sum(r[1] for r in rows) / n:.1%}; mean time {sum(r[2] for r in rows) / n:.0f} s vs "
          f"{sum(r[3] for r in rows) / n:.0f} s")
    for r in rows:
        if r[0] != r[1]:
            print(f"  {r[0]:.0%} -> {r[1]:.0%}  {r[4][:100]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for name in ("run", "report", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--mode", choices=["search", "key"], default="search")
        s.add_argument("--template", action="store_true", help="use the question template (question.py)")
        if name == "run":
            s.add_argument("--n", type=int, default=20, help="number of questions")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--set", help="only one query set: inline_acl, inline_nonacl, manual_acl, manual_iclr")
            s.add_argument("--specificity", type=int, choices=[0, 1], help="0 = broad, 1 = specific questions")
            s.add_argument("--pause", type=float, default=2, help="seconds between questions")
            s.add_argument("--redo", action="store_true", help="ask again even if an answer is stored")
    args = p.parse_args()
    {"prepare": lambda a: prepare(), "run": run, "report": report, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
