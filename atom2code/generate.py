"""generate: canonical AST -> code, deterministically (2026-12-19 pilot on BH9; control nodes 2026-12-21).

    paper sentences --(LLM / expert: atoms.py, atomcheck.py)--> canonical AST (specs/*.json) --(this file)--> code

No model in this step. The spec is the abstract syntax tree of a small language of our own:

  body      a list of nodes; order of the list = order of execution (each node may use what earlier ones made)
  op node   {"id", "op", "args": {param: {"ref": name} | {"value": v, "basis": ..}}, "out": [names],
             "refs": [KG ref keys], "realizes": [{"atom", "via"}]}          one operation of oplib.OPS
  for_each  {"id", "control": "for_each", "over": {"ref"}, "key": k, "item": x, "body": [...],
             "collect": {outer name: inner name}}        run body per (key, item) of a mapping, in sorted key
                                                          order; outer[key] = inner after each pass
  if        {"id", "control": "if", "cond": {"ref"}, "then": [...], "else": [...], "out": [names]}
                                                          both branches must produce every name in out
  repeat_until {"id", "control": "repeat_until", "state": {name: {"init": {"ref"}, "next": inner name}},
             "until": inner boolean, "max_iter": {"value", "basis", ..}, "body": [...], "out": [state names]}
                                                          fail closed: not reaching until is an error

The control structures are the three of the structured program theorem (sequence = the list, selection = if,
iteration = for_each / repeat_until); there is no jump. Every rule that writes code is in templates.py.

Literal bases: kg (checked against the cited KG passages), data, software, pc (personal communication, needs
"source"), own (my choice, marked RED). Checks, all fail closed (one failure: no code is written):
  V1 node       operation in oplib.OPS / known control; exactly the operation's parameters; ids unique
  V2 data flow  a "ref" names a data item visible here (made earlier in this body or an enclosing one, or a loop
                variable); outputs match the operation's count; a name is never made twice (no shadowing);
                control nodes export only what they declare (collect / out / state)
  V3 KG value   a literal with basis kg is written in one of the KG passages it cites (normalisation norm_value:
                Unicode NFKC, case, spaces, ω -> w as ORCA spells functionals)
  V4 basis      every other literal has a known basis and a "why" (pc: a "source")
  V5 KG refs    every reference resolves to the KG's own text (report/kgrefs.py) on the page given; every realized
                KG atom exists; KG atoms of the method that no node realizes are listed

Run:  python generate.py specs/<name>.json [--twice]   -> generated/<name>.py + .checks.json
      python generate.py --rules                         the rule table of templates.py, as text
"""
import hashlib
import json
import random
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "report"))
import kgrefs     # noqa: E402
import oplib      # noqa: E402
import templates  # noqa: E402

BASES = ("kg", "data", "software", "pc", "own")
CONTROLS = ("for_each", "if", "repeat_until")


def norm_value(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold().replace("ω", "w")
    return "".join(s.split())


def canon(x):
    if isinstance(x, dict):
        return {k: canon(x[k]) for k in sorted(x)}
    if isinstance(x, list):
        return [canon(v) for v in x]
    return x


def lit(x) -> str:
    """Rule LITERAL."""
    return repr(canon(x))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ checks
class Checker:
    def __init__(self, spec):
        self.spec, self.errors, self.notes = spec, [], []
        self.refs, self.realized, self.ids, self.made = {}, {}, set(), set()
        for k, r in sorted(spec.get("refs", {}).items()):
            res = kgrefs.resolve({"project": spec["project"], **r})  # a ref may name another KG project
            self.refs[k] = res
            if not res.get("ok"):
                self.err(f"V5 ref {k}: {res.get('error')}")
            elif res.get("page") != r["page"]:
                self.err(f"V5 ref {k}: quote is on page {res.get('page')}, spec says {r['page']}")

    def err(self, m):
        self.errors.append(m)

    def name(self, nid, n, scope):
        if not isinstance(n, str) or not n or n.startswith("_") or not n.isidentifier():
            self.err(f"V2 {nid}: '{n}' is not a valid data item name (identifier, not starting with _)")
        elif n in self.made:
            self.err(f"V2 {nid}: data item '{n}' is made twice")
        self.made.add(n)
        scope.add(n)

    def use(self, nid, ref, scope, what):
        if not isinstance(ref, dict) or "ref" not in ref:
            self.err(f"V2 {nid}.{what}: must name a data item")
        elif ref["ref"] not in scope:
            self.err(f"V2 {nid}.{what}: data item '{ref['ref']}' is not visible here")

    def literal(self, nid, name, arg):
        if "value" not in arg:
            self.err(f"V1 {nid}.{name}: needs a literal value")
            return
        b = arg.get("basis")
        if b not in BASES:
            self.err(f"V4 {nid}.{name}: basis '{b}' not one of {BASES}")
        elif b == "kg":
            cited = [self.refs[k] for k in arg.get("refs", []) if self.refs.get(k, {}).get("ok")]
            if not cited:
                self.err(f"V3 {nid}.{name}: basis kg but no resolved reference")
            elif not any(norm_value(arg["value"]) in norm_value(r["text"]) for r in cited):
                self.err(f"V3 {nid}.{name}: value {arg['value']!r} is not written in the cited passages")
        elif b == "pc" and not arg.get("source"):
            self.err(f"V4 {nid}.{name}: basis pc needs a 'source'")
        elif b != "pc" and not arg.get("why"):
            self.err(f"V4 {nid}.{name}: basis {b} needs a 'why'")

    def body(self, nodes, scope):
        """Check a body in place; returns the names it made (all visible after it in this scope)."""
        for n in nodes:
            nid = n.get("id", "?")
            if nid in self.ids:
                self.err(f"V1 {nid}: id used twice")
            self.ids.add(nid)
            for k in n.get("refs", []):
                if k not in self.refs:
                    self.err(f"V5 {nid}: unknown reference {k}")
            for r in n.get("realizes", []):
                self.realized.setdefault(r["atom"], []).append(nid)
            c = n.get("control")
            if c is None:
                self.op(n, nid, scope)
            elif c == "for_each":
                self.use(nid, n.get("over"), scope, "over")
                inner = set(scope)
                self.name(nid, n.get("key"), inner)
                self.name(nid, n.get("item"), inner)
                made = self.body(n.get("body", []), inner)
                for outer, iname in sorted(n.get("collect", {}).items()):
                    if iname not in made:
                        self.err(f"V2 {nid}: collect '{iname}' is not made in the loop body")
                    self.name(nid, outer, scope)
            elif c == "if":
                self.use(nid, n.get("cond"), scope, "cond")
                outs = n.get("out", [])
                # a name may be made once per branch: check each branch on its own
                saved = set(self.made)
                m_then = self.body(n.get("then", []), set(scope))
                self.made = saved | (self.made - set(outs))
                m_else = self.body(n.get("else", []), set(scope))
                for o in outs:
                    for br, m in (("then", m_then), ("else", m_else)):
                        if o not in m:
                            self.err(f"V2 {nid}: '{o}' is not made in the {br} branch")
                    scope.add(o)
            elif c == "repeat_until":
                inner = set(scope)
                for s, d in sorted(n.get("state", {}).items()):
                    self.use(nid, d.get("init"), scope, f"state {s}.init")
                    self.name(nid, s, inner)
                self.literal(nid, "max_iter", n.get("max_iter", {}))
                if not isinstance(n.get("max_iter", {}).get("value"), int) or n["max_iter"]["value"] < 1:
                    self.err(f"V1 {nid}: max_iter must be a positive integer")
                made = self.body(n.get("body", []), inner)
                for s, d in sorted(n.get("state", {}).items()):
                    if d.get("next") not in made:
                        self.err(f"V2 {nid}: state {s}.next '{d.get('next')}' is not made in the body")
                if n.get("until") not in made:
                    self.err(f"V2 {nid}: until '{n.get('until')}' is not made in the body")
                for o in n.get("out", []):
                    if o not in n.get("state", {}):
                        self.err(f"V2 {nid}: out '{o}' is not a state variable")
                    scope.add(o)
            else:
                self.err(f"V1 {nid}: unknown control '{c}' (known: {CONTROLS})")
        return scope

    def op(self, n, nid, scope):
        op = oplib.OPS.get(n.get("op"))
        if op is None:
            self.err(f"V1 {nid}: operation '{n.get('op')}' is not in the library")
            for o in n.get("out", []):
                scope.add(o)
            return
        args = n.get("args", {})
        if set(args) != set(op["params"]):
            self.err(f"V1 {nid}: parameters {sorted(args)} != {sorted(op['params'])}")
        if len(n.get("out", [])) != op["outputs"]:
            self.err(f"V2 {nid}: {len(n.get('out', []))} outputs named, operation has {op['outputs']}")
        for name, arg in sorted(args.items()):
            kind = op["params"].get(name)
            if kind == "ref":
                self.use(nid, arg, scope, name)
            elif kind == "value":
                self.literal(nid, name, arg)
        for o in n.get("out", []):
            self.name(nid, o, scope)

    def coverage(self):
        km = self.spec.get("kg_method")
        if not km:
            return {}
        p = self.spec["project"]
        for atom_id in sorted(self.realized):
            res = kgrefs.resolve_atom({"project": p, "paper": km["paper"], "method": km["method"], "atom": atom_id})
            if not res.get("ok"):
                self.err(f"V5 realizes {atom_id}: {res.get('error')}")
        row = kgrefs.db(p).execute("select json from method_atoms where paper_id=? and method=?",
                                   (km["paper"], km["method"])).fetchone()
        ids = [a["id"] for s in json.loads(row[0])["steps"] for a in s["atoms"]] if row else []
        cov = {"kg_atoms": len(ids), "realized": sorted(i for i in ids if i in self.realized),
               "not_realized": [i for i in ids if i not in self.realized]}
        if cov["not_realized"]:
            self.notes.append(f"KG atoms not realized by any node: {cov['not_realized']}")
        return cov


# ------------------------------------------------------------------ emission (rules: templates.py)
class Emitter:
    def __init__(self, spec, refs, t):
        self.spec, self.refs, self.t, self.lines = spec, refs, t, []

    def put(self, depth, line):
        self.lines.append(templates.INDENT * depth + line if line else "")

    def comments(self, n, depth, rule):
        real = ", ".join(f"{r['atom']} ({r['via']})" for r in n.get("realizes", []))
        head = n.get("op") or n.get("control")
        doc = oplib.OPS[n["op"]]["doc"] if n.get("op") else ""
        self.put(depth, f"# {n['id']} {head}" + (f": {doc}" if doc else "") + f"  [rule {rule}]"
                 + (f"  | realizes KG atoms: {real}" if real else ""))
        for k in n.get("refs", []):
            r = self.refs[k]
            self.put(depth, f"#   KG [{k}] {r.get('title', '')[:60]}, p. {r.get('page')}: \"{self.spec['refs'][k]['quote']}\"")

    def basis(self, depth, name, arg):
        b = arg["basis"]
        if b == "kg":
            self.put(depth, f"#   {name}: written in KG {', '.join(arg['refs'])}")
        elif b == "data":
            self.put(depth, f"#   {name}: data - {arg['why']}")
        elif b == "pc":
            self.put(depth, f"#   {name}: personal communication - {arg['source']}" + (f" ({arg['why']})" if arg.get("why") else ""))
        else:
            self.put(depth, f"#   {name}: RED no KG source ({b}) - {arg['why']}")

    def body(self, nodes, depth):
        for n in nodes:
            c = n.get("control")
            if c is None:
                self.op(n, depth)
            elif c == "for_each":
                self.comments(n, depth, "python.FOR_EACH")
                f = {"over": n["over"]["ref"], "key": n["key"], "item": n["item"]}
                for line in self.t["FOR_EACH"]:
                    if line == "{BODY}":
                        self.body(n["body"], depth + 1)
                    elif line == "{collect_init}":
                        for outer in sorted(n.get("collect", {})):
                            self.put(depth, self.t["FOR_EACH_collect_init"].format(outer=outer))
                    elif line == "{collect_set}":
                        for outer, inner in sorted(n.get("collect", {}).items()):
                            self.put(depth, self.t["FOR_EACH_collect_set"].format(outer=outer, key=n["key"], inner=inner))
                    else:
                        self.put(depth, line.format(**f))
            elif c == "if":
                self.comments(n, depth, "python.IF")
                for line in self.t["IF"]:
                    if line in ("{THEN}", "{ELSE}"):
                        self.body(n["then" if line == "{THEN}" else "else"], depth + 1)
                    else:
                        self.put(depth, line.format(cond=n["cond"]["ref"]))
            elif c == "repeat_until":
                self.comments(n, depth, "python.REPEAT_UNTIL")
                self.basis(depth, "max_iter", n["max_iter"])
                f = {"max_iter": lit(n["max_iter"]["value"]), "until": n["until"], "id": n["id"]}
                for line in self.t["REPEAT_UNTIL"]:
                    if line == "{BODY}":
                        self.body(n["body"], depth + 1)
                    elif line == "{state_init}":
                        for s, d in sorted(n["state"].items()):
                            self.put(depth, self.t["REPEAT_UNTIL_state_init"].format(name=s, init=d["init"]["ref"]))
                    elif line == "{state_next}":
                        for s, d in sorted(n["state"].items()):
                            self.put(depth, self.t["REPEAT_UNTIL_state_next"].format(name=s, next=d["next"]))
                    else:
                        self.put(depth, line.format(**f))
            self.put(0, "") if depth == 0 else None

    def op(self, n, depth):
        op = oplib.OPS[n["op"]]
        self.comments(n, depth, f"python.OPS.{n['op']}")
        vals = {}
        for name in op["params"]:
            arg = n["args"][name]
            if "ref" in arg:
                vals[name] = arg["ref"]
            else:
                vals[name] = lit(arg["value"])
                self.basis(depth, name, arg)
        call = self.t["OPS"][n["op"]].format(**vals)
        outs = n.get("out", [])
        rule = "ASSIGN_0" if not outs else "ASSIGN_1" if len(outs) == 1 else "ASSIGN_N"
        self.put(depth, self.t[rule].format(call=call, out0=outs[0] if outs else "", outs=", ".join(outs)))


def modules(nodes) -> set:
    """Runtime modules the operations of a body use (nested bodies included)."""
    out = set()
    for n in nodes:
        if n.get("op"):
            out.add(oplib.OPS[n["op"]].get("module", "oprt"))
        for b in ("body", "then", "else"):
            out |= modules(n.get(b, []))
    return out


def header(spec, t) -> list:
    """First lines of the code: rules header and IMPORT."""
    out = []
    for line in t["header"]:
        if line == "{imports}":
            out += [t["IMPORT"].format(module=m) for m in sorted(modules(spec.get("body", spec.get("atoms", []))))]
        else:
            out.append(line)
    return out


def generate(spec, target="python"):
    ch = Checker(spec)
    ch.body(spec.get("body", spec.get("atoms", [])), set())
    cov = ch.coverage()
    spec_hash = sha(json.dumps(canon(spec), ensure_ascii=False))
    rep = {"ok": not ch.errors, "errors": ch.errors, "notes": ch.notes, "coverage": cov, "spec_sha256": spec_hash}
    if ch.errors:
        return None, rep
    t = templates.TARGETS[target]
    mods = sorted(modules(spec.get("body", spec.get("atoms", []))))
    em = Emitter(spec, ch.refs, t)
    head = ['"""' + f"Generated by atom2code/generate.py from specs/{spec['name']}.json (target {target}). "
            "Do not edit: change the spec.", spec["title"],
            f"Run in: {spec['run_in']}, with {' and '.join(m + '.py' for m in mods)} next to this file.",
            f"spec sha256 {spec_hash[:16]}  oplib {sha(json.dumps(canon(oplib.OPS), ensure_ascii=False))[:16]}  "
            f"templates {sha((HERE / 'templates.py').read_text(encoding='utf-8'))[:16]}  "
            + "  ".join(f"{m} {sha((HERE / (m + '.py')).read_text(encoding='utf-8'))[:16]}" for m in mods), '"""']
    em.lines = head + header(spec, t)
    em.body(spec.get("body", spec.get("atoms", [])), 0)
    return "\n".join(em.lines).rstrip() + "\n", rep


def shuffled(x, rnd):
    if isinstance(x, dict):
        ks = list(x)
        rnd.shuffle(ks)
        return {k: shuffled(x[k], rnd) for k in ks}
    if isinstance(x, list):
        return [shuffled(v, rnd) for v in x]
    return x


def rules_text(t=templates.PYTHON):
    L = [f"rule counts: {templates.count_rules(t)}", "", f"header: {t['header']}", "IMPORT: " + t["IMPORT"],
         "LITERAL: " + t["LITERAL"]]
    for k in ("ASSIGN_0", "ASSIGN_1", "ASSIGN_N"):
        L.append(f"{k}: {t[k]}")
    L.append("")
    for k, v in t["OPS"].items():
        L.append(f"OPS.{k}: {v}    <- {oplib.OPS[k]['doc']}")
    for k in ("FOR_EACH", "IF", "REPEAT_UNTIL"):
        L += ["", f"{k}:"] + ["  | " + line for line in t[k]]
        L += [f"  {p}: {t[p]}" for p in t if p.startswith(k + "_")]
    return "\n".join(L)


def main():
    if "--rules" in sys.argv:
        print(rules_text())
        return
    path = Path(sys.argv[1])
    spec = json.loads(path.read_text(encoding="utf-8"))
    code, rep = generate(spec)
    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    if "--twice" in sys.argv and code:
        code2, _ = generate(shuffled(spec, random.Random(1)))
        rep["same_bytes_from_shuffled_spec"] = code2 == code
    (out / f"{spec['name']}.checks.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    if not code:
        print("NOT GENERATED")
        for e in rep["errors"]:
            print("  ", e)
        sys.exit(1)
    (out / f"{spec['name']}.py").write_text(code, encoding="utf-8", newline="\n")
    print("generated", out / f"{spec['name']}.py", "sha256", sha(code)[:16])
    for n in rep["notes"]:
        print("  note:", n)
    if "same_bytes_from_shuffled_spec" in rep:
        print("  same bytes from key-shuffled spec:", rep["same_bytes_from_shuffled_spec"])


if __name__ == "__main__":
    main()
