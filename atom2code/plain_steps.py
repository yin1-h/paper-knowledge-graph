"""The generated programs retold in plain language, for the reports. The sentences are in plain/<method>.json (written by Claude); each names the atoms it retells.
steps() connects every sentence with the lines of the generated program and the papers' sentences, and stops when a check fails:
  P1 every atom that the program uses is retold, and no other atom
  P2 every number in a sentence is in one of its atoms
The checks do not prove that a sentence means the same as its atoms; the page shows both, so a reader can compare."""
import json, re, sqlite3
import from_atoms as F

NUM = re.compile(r"\d+(?:\.\d+)?")


def load(name):
    """plan, atoms (those of further papers included), papers and origin record of one method"""
    con = sqlite3.connect(f"file:{F.DB.as_posix()}?mode=ro", uri=True); plan = json.loads((F.HERE / f"plans/{name}.json").read_text(encoding="utf-8"))
    get = lambda m: json.loads(con.execute("SELECT json FROM method_atoms WHERE method=?", (m,)).fetchone()[0]); doi = lambda l: con.execute("SELECT doi FROM papers WHERE id=?", (l["paper_id"],)).fetchone()[0]
    layer = get(plan["method"]); papers = {"": (layer["paper"], doi(layer))}
    for pre, m in plan.get("more", {}).items(): x = get(m); papers[pre] = (x["paper"], doi(x)); F.merge(layer, x, pre)
    ev = {x["id"]: x for x in layer["evidence"]}; atoms = {a["id"]: {**a, "ev": [ev[i] for i in a["evidence"]], "paper": papers[a["id"].split(":")[0] if ":" in a["id"] else ""][0]} for s in layer["steps"] for a in s["atoms"]}
    return plan, atoms, papers, json.loads((F.OUT / f"{plan['name']}.origin.json").read_text(encoding="utf-8"))


def check(plain, atoms, origin):
    used = {i for i, v in origin["atoms"].items() if not v.startswith("not run")}; told = {i for s in plain["steps"] for i in s["atoms"]}; out = []
    if used != told: out.append(f"P1 not retold: {sorted(used - told)}; retold but not in the program: {sorted(told - used)}")
    for s in plain["steps"]:
        have = set(NUM.findall(" ".join(atoms[i]["action"] + " " + atoms[i]["code"] for i in s["atoms"] if i in atoms)))
        out += [f"P2 {n} is in no atom of: {s['text']}" for n in NUM.findall(s["text"]) if n not in have]
    return out


def steps(name):
    plan, atoms, papers, origin = load(name); plain = json.loads((F.HERE / f"plain/{name}.json").read_text(encoding="utf-8")); bad = check(plain, atoms, origin)
    if bad: raise SystemExit(f"{name}: " + "\n".join(bad))
    f = f"from_atoms/{plan['name']}.py"; L = (F.OUT / f"{plan['name']}.py").read_text(encoding="utf-8").splitlines(); at, call = {}, {}   # atom -> its line; atom -> the call that carries it out
    head = {m.group(1): n for n, l in enumerate(L, 1) if (m := re.match(r"\s*# (\S+) \[(?:described|inferred)\]", l))}
    for i, n in head.items():
        k = n
        while L[k - 1].strip().startswith("#"): k += 1
        (at if origin["atoms"][i] == "run as written" else call)[i] = (n, k)
    out = []
    for s in plain["steps"]:
        code = [{"atom": i, "how": "copied" if i in at else "program", "start": (at.get(i) or call[i])[0], "end": (at.get(i) or call[i])[1], "line": L[(at.get(i) or call[i])[1] - 1].strip()} for i in s["atoms"]]
        out.append({"text": s["text"], "code": code, "atoms": [{"id": i, "action": atoms[i]["action"], "basis": atoms[i]["basis"], "missing": atoms[i]["missing"], "paper": atoms[i]["paper"], "ev": [{"s": e["text"], "p": e["page"]} for e in atoms[i]["ev"]]} for i in s["atoms"]]})
    return {"name": name, "file": f, "summary": plain["summary"], "papers": list(papers.values()), "steps": out, "red": origin["red"], "text": "\n".join(L)}


if __name__ == "__main__":
    for n in ("yarp", "mtd", "metamd", "rmg", "chemoton", "afir"):
        d = steps(n); print(n, len(d["steps"]), "sentences,", sum(len(s["atoms"]) for s in d["steps"]), "atom references, checks passed")
