"""Build ../../benchmark/from_atoms/website/where_the_code_comes_from.html: every line of the tested methods with its origin. Usage: python build_origin.py [RESULT_DIR]"""
import ast, html, json, re, sqlite3, sys
from pathlib import Path
import from_atoms as F
e = lambda s: html.escape(str(s), quote=True); TPL = (F.HERE.parent / "report/template.html").read_text(encoding="utf-8"); css = re.search(r"<style>(.*?)</style>", TPL, re.S).group(1)
css += """
.l{border-left:4px solid var(--line);padding:5px 0 5px 12px;margin:8px 0}.l pre,.src{background:var(--code);padding:6px 9px;border-radius:5px;margin:4px 0;white-space:pre-wrap;overflow-wrap:anywhere;font:13px "JetBrains Mono",monospace}
.l.at{border-color:#2f8f5b}.l.pr{border-color:#3d74c4}.l.ad{border-color:var(--car)}.w{font-size:13.5px;font-weight:600}.at .w{color:#2f8f5b}.pr .w{color:#3d74c4}.ad .w,.red{color:var(--car)}.l p{margin:2px 0;font-size:15px}body,td,li{overflow-wrap:anywhere}.q{color:var(--mute)}"""
con = sqlite3.connect(f"file:{F.DB.as_posix()}?mode=ro", uri=True); R = Path(sys.argv[1]) if len(sys.argv) > 1 else None
T = [("yarp", "YARP"), ("mtd", "Nanoreactor (mtd)"), ("metamd", "Meta-MD for two molecules"), ("chemoton", "Chemoton"), ("afir", "MC-AFIR"), ("rmg", "RMG"), ("synthegy", "Synthegy")]; POP = (F.HERE / 'pop.html').read_text(encoding='utf-8'); refs = []; secs = []; rows = []
for n, title in T:
    plan = json.loads((F.HERE / f"plans/{n}.json").read_text(encoding="utf-8")); o = json.loads((F.OUT / f"{plan['name']}.origin.json").read_text(encoding="utf-8")); get = lambda m: json.loads(con.execute("SELECT json FROM method_atoms WHERE method=?", (m,)).fetchone()[0]); layer = get(plan["method"]); num = {}
    doi = con.execute("SELECT doi FROM papers WHERE id=?", (layer["paper_id"],)).fetchone()[0]; refs.append((layer["paper"], doi)); k = len(refs)
    for pre, m in plan.get("more", {}).items():
        x = get(m); F.merge(layer, x, pre); refs.append((x["paper"], con.execute("SELECT doi FROM papers WHERE id=?", (x["paper_id"],)).fetchone()[0])); num[pre] = len(refs)
    ref = lambda i: num.get(i.split(":")[0], k)
    A = {a["id"]: a for s in layer["steps"] for a in s["atoms"]}; ev = {x["id"]: x for x in layer["evidence"]}
    q = lambda i: " ".join(f'<span class="ev" tabindex="0" data-t="p. {ev[x]["page"]}: {e(ev[x]["text"])}">[{ref(i)}, p. {ev[x]["page"]}]</span>' for x in A[i]["evidence"])
    miss = lambda i: f'<p class="red">Not in the paper: {e(A[i]["missing"])}</p>' if A[i]["missing"] else ""
    if plan.get("cannot_run"):
        secs.append(f'<article class="ap" id="{n}"><div class="aphead"><h3>{title}</h3><span class="kgname">{e(layer["paper"])}</span></div><p><b>Not run.</b> This method cannot propose reactions of OH from its own atoms:</p><ul>{"".join(f"<li>{e(x)}</li>" for x in plan["cannot_run"])}</ul></article>'); rows.append(f'<tr><td><a href="#{n}">{title}</a> [{k}]</td><td class="n">0</td><td class="n">0</td><td class="n">{len(A)}</td><td class="n">0</td><td>cannot run</td></tr>'); continue
    calls = lambda i: (lambda c: f'<p class="red">Calls functions added by Claude: {", ".join(f"<code>{h}</code>" for h in c)}</p>' if c else "")(sorted(F.reads_writes(A[i]["code"])[0] & set(o["helpers"])))
    st = o["atoms"].values(); src = (F.OUT / f"{plan['helpers']}.py").read_text(encoding="utf-8"); L = []
    for x in plan["run"]:
        if isinstance(x, str): L.append(f'<div class="l at"><span class="w">Atom {x}, unchanged</span><p>{e(A[x]["action"])} {q(x)}</p><pre>{e(A[x]["code"])}</pre>{calls(x)}{miss(x)}</div>')
        elif "take" in x: L.append(f'<div class="l ad"><span class="w">Added line; the number is from atom {x["from"]}</span><pre>{x["take"]} = {x["literal"]!r}</pre></div>')
        else: L.append(f'<div class="l ad"><span class="w">Added line: starts {e(x["by"])}</span><pre>{e(x["software"])}</pre></div><div class="l pr"><span class="w">These atoms are carried out inside that program</span>' + ("".join(f'<p><span class="mono">{i}</span> {e(A[i]["action"])} {q(i)}</p>' for i in x["performs"]) or "<p>The same atoms as in the first call.</p>") + "</div>")
    fn = "".join(f'<p><code>{h}</code>: {e(v["why"])}</p>' for h, v in o["helpers"].items()); red = "".join(f'<li class="red">{e(r["what"])}: {e(r["why"])}</li>' for r in o["red"]) or "<li>None.</li>"
    not_run = "".join(f'<li><span class="mono">{i}</span> {e(A[i]["action"])} <span class="q">{e(v[9:])}</span></li>' for i, v in o["atoms"].items() if v.startswith("not run"))
    res, cell = "", "not run yet"; f = R / f"{n}.json" if R else None
    if f and f.exists():
        d = json.loads(f.read_text(encoding="utf-8")); cell = f'{len(d["candidates"])} candidates'; ab = [c for c in d["candidates"] if "abstraction" in c["rclass"]]
        res = f'<h4>What it proposes for ethanolamine + OH</h4><p>{len(d["candidates"])} candidates, {len(ab)} of them hydrogen abstractions. {len(d["dropped"])} further products were dropped by the added translation code.</p><details><summary>All candidates</summary><ul>' + "".join(f'<li>{e(c["reaction"])} <span class="q">{e(c["rclass"])}</span></li>' for c in d["candidates"]) + "</ul></details>" + (f'<details><summary>Dropped products</summary><ul>' + "".join(f'<li>{e(" + ".join(x["products"]) if "products" in x else "bonds broken " + str(x["broken"]) + ", formed " + str(x["formed"]))}: {e(x["why"])}</li>' for x in d["dropped"]) + "</ul></details>" if d["dropped"] else "")
    secs.append(f'<article class="ap" id="{n}"><div class="aphead"><h3>{title}</h3><span class="kgname">{e(layer["paper"])}</span></div>{res}<h4>The program, line by line</h4>{"".join(L)}<h4>Functions added by Claude</h4>{fn}<details><summary>Their code</summary><pre class="src">{e(src)}</pre></details><h4>Choices that are in no atom</h4><ul>{red}</ul><details><summary>Atoms of this paper that are not run, with the reason</summary><ul>{not_run}</ul></details></article>')
    rows.append(f'<tr><td><a href="#{n}">{title}</a> [{k}]</td><td class="n">{sum(v == "run as written" for v in st)}</td><td class="n">{sum(v.startswith("perf") for v in st)}</td><td class="n">{sum(v.startswith("not") for v in st)}</td><td class="n red">{len(o["red"])}</td><td>{cell}</td></tr>')
page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Where the code comes from</title><style>{css}</style></head><body>
<header class="band"><div class="wrap"><h1>Where the code of the tested methods comes from</h1><p class="lede">Each tested method is generated from the atoms of its paper. An atom's line of code is copied into the program unchanged. Everything Claude had to add is marked.</p>
<p><b style="color:#2f8f5b">Green</b>: an atom's own line. <b style="color:#3d74c4">Blue</b>: atoms carried out by a program: the paper's own one, except for MC-AFIR (another group's program, and for the path relaxation code written by Claude). <b class="red">Red</b>: added by Claude, not generated by the rules. Tap a page number to read the sentence.</p></div></header>
<section class="band"><div class="wrap"><h2>Overview</h2><div class="scroll"><table><thead><tr><th>Method</th><th class="n">Atoms copied</th><th class="n">Atoms run by the program</th><th class="n">Atoms not run</th><th class="n">Choices in no atom</th><th>Result</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>The atoms were written by Claude ({e(layer["model"])}) from the papers' sentences and have not been checked by a chemist. That a program carries out an atom is taken from the paper's description of the program; only some of RMG's steps were counted while it ran.</p></div></section>
<section class="band"><div class="wrap"><h2>Methods</h2>{"".join(secs)}</div></section>
<section class="band"><div class="wrap"><h2>Added for all methods</h2><p>This code gives the methods our reactants and turns their products into the benchmark's format. It proposes no reaction.</p><details><summary>added_candidates.py</summary><pre class="src">{e((F.OUT / "added_candidates.py").read_text(encoding="utf-8"))}</pre></details></div></section>
<section class="band"><div class="wrap"><h2>References</h2><ol>{"".join(f'<li>{e(t)}. <a href="https://doi.org/{e(d)}">doi:{e(d)}</a></li>' for t, d in refs)}</ol></div></section>{POP}</body></html>"""
(F.OUT / "website").mkdir(exist_ok=True); (F.OUT / "website/where_the_code_comes_from.html").write_text(page, encoding="utf-8"); print("ok", len(page))
