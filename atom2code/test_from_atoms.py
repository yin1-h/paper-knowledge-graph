"""The generator must refuse a plan that hides something. Run: python -m pytest -q test_from_atoms.py"""
import copy, json, sqlite3
import from_atoms as F
con = sqlite3.connect(f"file:{F.DB.as_posix()}?mode=ro", uri=True)
P = json.load(open(F.HERE / "plans/mtd.json")); L = json.loads(con.execute("SELECT json FROM method_atoms WHERE method=?", (P["method"],)).fetchone()[0])
import ast; H = next(ast.literal_eval(n.value) for n in ast.parse((F.OUT / "added_mtd.py").read_text(encoding="utf-8")).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ADDED")
def errs(change):
    p, l, h = copy.deepcopy(P), copy.deepcopy(L), copy.deepcopy(H); change(p, l, h); c, r = F.generate(p, l, h); assert c is None; return " ".join(r["errors"])
def test_ok_and_verbatim():
    c, r = F.generate(P, L, H); body = [x.split("   # ")[0].strip() for x in c.splitlines()]
    code = {a["id"]: a["code"] for s in L["steps"] for a in s["atoms"]}
    assert all(code[i] in body for i, v in r["atoms"].items() if v == "run as written") and F.generate(P, L, H)[0] == c
def test_every_line_has_an_origin():
    c, r = F.generate(P, L, H); code = {a["code"] for s in L["steps"] for a in s["atoms"]}
    for x in c[c.index("def run"):].splitlines()[1:-1]:
        x = x.strip()
        if x and not x.startswith("#"): assert x in code or F.MARK in x, x
def test_silent_omission(): assert "F1" in errs(lambda p, l, h: p["not_run"].pop("s5"))
def test_unknown_atom(): assert "F1" in errs(lambda p, l, h: p["run"].append("s9a9"))
def test_undeclared_function(): assert "F2" in errs(lambda p, l, h: h.pop("xtb_optimize"))
def test_hidden_number(): assert "F3" in errs(lambda p, l, h: p["run"][-1].update(software="product_molecules = crest_products(preoptimized, 5)"))
def test_number_not_in_atom(): assert "F4" in errs(lambda p, l, h: p["run"][4].update(literal=11))
def test_no_reason(): assert "F5" in errs(lambda p, l, h: p["inputs"]["preopt_level"].pop("why"))
def test_every_plan_on_disk():
    """all tested methods, as they are now: generated again they give the file on disk, each line has an origin, and the files of the program are marked"""
    for f in sorted((F.HERE / "plans").glob("*.json")):
        p = json.load(open(f)); get = lambda m: json.loads(con.execute("SELECT json FROM method_atoms WHERE method=?", (m,)).fetchone()[0]); l = get(p["method"])
        if p.get("cannot_run"): continue
        for pre, m in p.get("more", {}).items(): F.merge(l, get(m), pre)
        src = (F.OUT / f"{p['helpers']}.py").read_text(encoding="utf-8"); h = next(ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ADDED")
        c, r = F.generate(p, l, h); assert c == (F.OUT / f"{p['name']}.py").read_text(encoding="utf-8"), f"{f.name}: file on disk is not what the atoms give"
        code = {x for s in l["steps"] for a in s["atoms"] for x in [a["code"]]}
        for x in c[c.index("def run"):].splitlines()[1:]:
            x = x.strip()
            if x and not x.startswith("#") and not x.startswith("return dict("): assert x in code or F.MARK in x, (f.name, x)
        assert set(r["atoms"]) == {a["id"] for s in l["steps"] for a in s["atoms"]}
def test_plain_language():
    """each program retold: all atoms covered, every number from an atom; a made-up number or a forgotten atom is found"""
    import plain_steps as S
    for f in (F.HERE / "plain").glob("*.json"): S.steps(f.stem)
    _, atoms, _, o = S.load("yarp"); p = json.loads((F.HERE / "plain/yarp.json").read_text(encoding="utf-8"))
    p["steps"][0]["text"] += " Use 57 of them."; assert "P2 57" in S.check(p, atoms, o)[0]
    p["steps"].pop(0); assert "P1" in S.check(p, atoms, o)[0]
