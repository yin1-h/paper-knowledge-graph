"""rules_page: the rule table of templates.py as one standalone web page (website/rules.html), in plain English.

Everything that is code on the page is read from the code itself, nothing is copied by hand:
  templates.PYTHON     every template line and the rule counts
  oplib.OPS            each operation's description, inputs and number of outputs
  generated/*.py       how often each rule is used
  specs/<example>.json the worked example: generate.py is run again here, every line of the result is tied to the
                       spec node that made it, and the page refuses to build if the result differs from
                       generated/<example>.py
Only the plain-English sentences in PLAIN and CHECKS are written by hand (they explain; they define nothing).

Run:  python rules_page.py [example spec name, default batch1_useful]
"""
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate as G  # noqa: E402
import oplib          # noqa: E402
import templates      # noqa: E402

T = templates.PYTHON

PLAIN = {
    "header": "Every generated file starts by loading the runtime modules it needs, followed by an empty line.",
    "IMPORT": "One line for each runtime module that the steps of the spec use, in alphabetical order.",
    "LITERAL": "A fixed value (a number, a word, a list, a table) is written exactly as it is. The keys of a "
               "table are sorted first, so the same table is always written the same way.",
    "ASSIGN_0": "The step gives nothing back: the call is written on its own.",
    "ASSIGN_1": "The step gives one result: it is stored under the name the spec chose.",
    "ASSIGN_N": "The step gives several results: they are stored under several names at once.",
    "FOR_EACH": "Do the same steps once for every item of a collection, in alphabetical order of the item names. "
                "Start with an empty box, and after each pass put that pass's result into the box under the "
                "item's name.",
    "IF": "Look at a yes/no result. If yes, do the first group of steps; if no, do the second group. Both groups "
          "must produce the same named results, so whatever follows can rely on them.",
    "REPEAT_UNTIL": "Start from a value, do the same steps again and again and update the value each time, and "
                    "stop as soon as a condition is met. If the condition is still not met after the allowed "
                    "number of passes, stop with an error instead of carrying on with an unfinished value.",
}
PARTS = {
    "FOR_EACH_collect_init": "the empty box, made before the loop",
    "FOR_EACH_collect_set": "put this pass's result into the box",
    "REPEAT_UNTIL_state_init": "the starting value",
    "REPEAT_UNTIL_state_next": "update the value after each pass",
}
CHECKS = [
    ("V1", "Known steps only", "Every step is an operation of the library or one of the three control "
     "structures, it gives exactly the inputs that operation asks for, and no step id is used twice."),
    ("V2", "Data flows forward", "A step may only use results made before it (or the current item of a loop "
     "around it). It names exactly as many results as the operation gives back, and a name is never used for "
     "two different results."),
    ("V3", "Values from the papers are in the papers", "A fixed value whose basis is the knowledge graph must "
     "be written in one of the passages it cites (ignoring case, spaces and the spelling of ω)."),
    ("V4", "Every other value says where it comes from", "Data, software, personal communication (with its "
     "source) or our own choice; every one comes with a reason. Our own choices are marked red in the code."),
    ("V5", "References are real", "Every cited passage is found in the knowledge graph on the page given, every "
     "method atom the spec claims to carry out exists, and atoms of the method that no step carries out are "
     "listed."),
]
GROUP_OPS = [
    ("Read input", ["read_xyz_dir", "read_din", "read_csv_rows"]),
    ("Quantum chemistry with ORCA", ["write_orca_inputs", "run_orca", "orca_final_energy", "orca_thermo"]),
    ("Molecules and geometries", ["reactant_graph", "edit_bonds", "find_bonds", "embed_molecules", "molecule_structures",
                                  "place_fragments", "write_xyz", "read_xyz"]),
    ("Distance constraints", ["distances_set", "distances_now", "distances_covalent", "round_distances"]),
    ("Validate a reaction with xtb and ChemTraYzer", ["xtb_opt", "xtb_path", "write_cty_config", "run_cty", "cty_outcome",
                                                      "cty_ts_energies", "barrier_heights"]),
    ("Records and files", ["read_json", "write_json", "read_json_files", "write_json_files", "copy_file", "set_field",
                           "set_value", "merge_records", "join_lists"]),
    ("Combine and compare", ["stoich_energy", "split_by_suffix", "mad", "compare_published",
                             "compare_with_column"]),
    ("Small helpers", ["field", "pick", "to_number", "constant", "equals", "less_equal", "count_true",
                       "count_values", "is_present", "same", "halve", "show"]),
]


def esc(s):
    return html.escape(str(s), quote=True)


def code_html(text):
    """Escape a template and mark its placeholders."""
    s = esc(text)
    return re.sub(r"\{(\w+)\}", r'<span class="ph">{\1}</span>', s)


def usage():
    """rule name -> {generated file: count}, from the [rule python.X] comments of generated/*.py."""
    u = {}
    for f in sorted((HERE / "generated").glob("*.py")):
        for m in re.finditer(r"\[rule python\.([\w.]+)\]", f.read_text(encoding="utf-8")):
            u.setdefault(m.group(1), {}).setdefault(f.stem, 0)
            u[m.group(1)][f.stem] += 1
        # assignment rules are not named in comments: count op nodes by their number of outputs
    return u


def assign_usage():
    u = {"ASSIGN_0": {}, "ASSIGN_1": {}, "ASSIGN_N": {}}

    def walk(nodes, stem):
        for n in nodes:
            if n.get("op"):
                k = len(n.get("out", []))
                r = "ASSIGN_0" if k == 0 else "ASSIGN_1" if k == 1 else "ASSIGN_N"
                u[r][stem] = u[r].get(stem, 0) + 1
            for b in ("body", "then", "else"):
                walk(n.get(b, []), stem)
    for f in sorted((HERE / "specs").glob("*.json")):
        if (HERE / "generated" / (f.stem + ".py")).exists():
            walk(json.loads(f.read_text(encoding="utf-8")).get("body", []), f.stem)
    return u


class Tracker(G.Emitter):
    """The emitter of generate.py, unchanged, except that it remembers which spec node wrote each line."""

    def __init__(self, *a):
        super().__init__(*a)
        self.owner, self.cur = [], None

    def put(self, depth, line):
        super().put(depth, line)
        self.owner.append(self.cur)

    def body(self, nodes, depth):
        for n in nodes:
            saved, self.cur = self.cur, n["id"]
            super().body([n], depth)
            self.cur = saved


def example(name):
    spec = json.loads((HERE / "specs" / f"{name}.json").read_text(encoding="utf-8"))
    code, rep = G.generate(spec)
    if not code:
        sys.exit(f"spec {name} does not generate: {rep['errors']}")
    on_disk = (HERE / "generated" / f"{name}.py").read_text(encoding="utf-8")
    if code != on_disk:
        sys.exit(f"generated/{name}.py differs from what generate.py writes now: regenerate it first")
    ch = G.Checker(spec)
    ch.body(spec["body"], set())
    tr = Tracker(spec, ch.refs, T)
    tr.lines = G.header(spec, T)
    tr.owner = [None] * len(tr.lines)
    tr.body(spec["body"], 0)
    body_text = "\n".join(tr.lines).rstrip() + "\n"
    if not code.endswith(body_text):
        sys.exit("line tracking does not reproduce generate.py's output")
    head_n = code[:len(code) - len(body_text)].count("\n")
    lines = code.rstrip("\n").split("\n")
    owner = [None] * head_n + tr.owner[:len(lines) - head_n]

    nodes = {}

    def walk(ns, parent):
        for n in ns:
            shown = {k: (f"[{len(v)} nested step(s), shown in their own lines]" if k in ("body", "then", "else")
                         else v) for k, v in n.items()}
            rule = ("OPS." + n["op"]) if n.get("op") else n["control"].upper()
            nodes[n["id"]] = {"json": json.dumps(shown, indent=1, ensure_ascii=False), "rule": rule,
                              "parent": parent}
            for b in ("body", "then", "else"):
                walk(n.get(b, []), n["id"])
    walk(spec["body"], None)
    return spec, lines, owner, nodes, rep


def rule_card(key, title, plain, template_lines, used, parts=()):
    use = ", ".join(f"{k} ({v}×)" for k, v in sorted(used.items())) or "not used in the generated examples"
    tpl = "\n".join(code_html(x) for x in template_lines)
    out = [f'<div class="card" id="r-{esc(key)}"><div class="ch"><span class="rk">{esc(key)}</span>'
           f'<span class="rt">{esc(title)}</span></div><p>{esc(plain)}</p>'
           f'<div class="lbl">Template</div><pre class="tpl">{tpl}</pre>']
    for pk, pd in parts:
        out.append(f'<div class="part"><span class="rk sm">{esc(pk)}</span> {esc(pd)}'
                   f'<pre class="tpl">{code_html(T[pk])}</pre></div>')
    out.append(f'<div class="use">Used in: {esc(use)}</div></div>')
    return "".join(out)


def page(ex_name):
    u, ua = usage(), assign_usage()
    counts = templates.count_rules()
    spec, lines, owner, nodes, rep = example(ex_name)

    general = [rule_card("header", "File start", PLAIN["header"], T["header"], {}),
               rule_card("IMPORT", "Load a runtime module", PLAIN["IMPORT"], [T["IMPORT"]], {})]
    general.append(rule_card("LITERAL", "Write a fixed value", PLAIN["LITERAL"],
                             ["repr(value), with every table's keys sorted"], {}))
    for k, t in (("ASSIGN_0", "No result"), ("ASSIGN_1", "One result"), ("ASSIGN_N", "Several results")):
        general.append(rule_card(k, t, PLAIN[k], [T[k]], ua[k]))
    control = []
    for k, t in (("FOR_EACH", "Do it for each item"), ("IF", "Choose one of two ways"),
                 ("REPEAT_UNTIL", "Repeat until a condition is met")):
        parts = [(p, PARTS[p]) for p in T if p.startswith(k + "_")]
        control.append(rule_card(k, t, PLAIN[k], T[k], u.get(k, {}), parts))

    listed = [o for _, g in GROUP_OPS for o in g]
    missing = [o for o in T["OPS"] if o not in listed]
    groups = GROUP_OPS + ([("Other", missing)] if missing else [])
    ops = []
    for gname, names in groups:
        rows = []
        for o in names:
            d = oplib.OPS[o]
            ins = ", ".join(f'<span class="{"inref" if kind == "ref" else "inval"}">{esc(p)}</span>'
                            for p, kind in d["params"].items())
            used = ", ".join(f"{k} ({v}×)" for k, v in sorted(u.get("OPS." + o, {}).items())) or "–"
            rows.append(f'<tr id="r-OPS.{esc(o)}"><td><span class="rk">{esc(o)}</span></td>'
                        f'<td>{esc(d["doc"][0].upper() + d["doc"][1:])}</td><td>{ins}</td>'
                        f'<td class="num">{d["outputs"]}</td><td><code>{code_html(T["OPS"][o])}</code></td>'
                        f'<td class="usecol">{esc(used)}</td></tr>')
        ops.append(f'<h3>{esc(gname)}</h3><table class="ops"><thead><tr><th>Operation</th><th>What it does</th>'
                   f'<th>Inputs</th><th>Results</th><th>Template</th><th>Used in</th></tr></thead>'
                   f'<tbody>{"".join(rows)}</tbody></table>')

    checks = "".join(f'<div class="chk"><span class="rk">{c}</span><b>{esc(t)}</b><p>{esc(p)}</p></div>'
                     for c, t, p in CHECKS)

    code_rows = []
    for i, (ln, own) in enumerate(zip(lines, owner)):
        cls = "cm" if ln.lstrip().startswith("#") else ""
        if "RED no KG source" in ln:
            cls += " red"
        txt = esc(ln) if ln else "&nbsp;"
        txt = re.sub(r"\[rule python\.([\w.]+)\]",
                     lambda m: f'<a class="rl" href="#r-{m.group(1)}">[rule {m.group(1)}]</a>', txt)
        code_rows.append(f'<div class="ln {cls}" data-n="{esc(own or "")}"><span class="no">{i + 1}</span>'
                         f'<span class="tx">{txt}</span></div>')

    data = json.dumps(nodes, ensure_ascii=False).replace("</", "<\\/")
    n_lines = len(lines)
    return TEMPLATE.format(
        n_general=counts["literal"] + counts["assign"] + counts["import"] + 1, n_control=counts["control"],
        n_parts=counts["control_parts"], n_ops=counts["op"],
        general="".join(general), control="".join(control), ops="".join(ops), checks=checks,
        ex=esc(ex_name), ex_title=esc(spec["title"]), ex_lines=n_lines, ex_nodes=len(nodes),
        code="".join(code_rows), data=data,
        tsha=G.sha((HERE / "templates.py").read_text(encoding="utf-8"))[:16],
        osha=G.sha(json.dumps(G.canon(oplib.OPS), ensure_ascii=False))[:16])


TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>atom2code: the rule table</title>
<style>
:root{{--bg:#fbfaf7;--card:#fff;--ink:#1f1e1b;--mut:#6b6862;--line:#e6e2da;--acc:#0f6e56;--accbg:#e1f5ee;
--vio:#534ab7;--viobg:#eeedfe;--red:#a32d2d;--redbg:#fcebeb;--code:#f4f2ed;--hl:#fff4cc}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:28px 24px 80px}}
h1{{font-size:26px;font-weight:600;margin:0 0 4px}}h2{{font-size:20px;font-weight:600;margin:40px 0 6px}}
h3{{font-size:15px;font-weight:600;margin:22px 0 8px;color:var(--mut)}}
.sub{{color:var(--mut);margin:0 0 18px}}.lead{{max-width:820px}}
.flow{{display:flex;gap:8px;align-items:stretch;flex-wrap:wrap;margin:18px 0}}
.st{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;flex:1;min-width:170px}}
.st b{{display:block}}.st span{{color:var(--mut);font-size:13px}}.st.model{{border-color:var(--vio);background:var(--viobg)}}
.ar{{align-self:center;color:var(--mut)}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:16px 0}}
.stat{{background:var(--code);border-radius:10px;padding:10px 14px}}.stat .v{{font-size:22px;font-weight:600}}.stat .k{{color:var(--mut);font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;scroll-margin-top:20px}}
.card p{{margin:6px 0 10px}}.ch{{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}}.rt{{font-weight:600}}
.rk{{font-family:ui-monospace,Consolas,monospace;font-size:12.5px;background:var(--accbg);color:var(--acc);padding:1px 7px;border-radius:6px;white-space:nowrap}}
.rk.sm{{font-size:11.5px}}.lbl{{font-size:12px;color:var(--mut);margin-bottom:3px}}
pre,code{{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}}
pre.tpl{{background:var(--code);border-radius:8px;padding:8px 10px;margin:0;white-space:pre-wrap;overflow-x:auto}}
.ph{{color:var(--vio);font-weight:600}}.part{{margin-top:8px;font-size:13px;color:var(--mut)}}.part pre{{margin-top:3px}}
.use{{margin-top:10px;font-size:12.5px;color:var(--mut)}}
table.ops{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:13.5px}}
.ops th{{text-align:left;font-weight:600;font-size:12.5px;color:var(--mut);background:var(--code);padding:7px 10px}}
.ops td{{padding:7px 10px;border-top:1px solid var(--line);vertical-align:top}}.ops tr{{scroll-margin-top:20px}}
.ops td code{{white-space:pre-wrap;word-break:break-word}}.num{{text-align:center}}.usecol{{color:var(--mut);font-size:12.5px}}
.inref,.inval{{font-family:ui-monospace,Consolas,monospace;font-size:12px;padding:0 5px;border-radius:5px;margin-right:2px;white-space:nowrap}}
.inref{{background:var(--accbg);color:var(--acc)}}.inval{{background:var(--viobg);color:var(--vio)}}
.key{{font-size:13px;color:var(--mut);margin:6px 0 10px}}
.checks{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}}
.chk{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}}.chk b{{margin-left:8px}}.chk p{{margin:6px 0 0;font-size:14px}}
.ex{{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:14px;align-items:start}}
.code{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px 0;font-family:ui-monospace,Consolas,monospace;font-size:12.3px;overflow-x:auto}}
.ln{{display:flex;white-space:pre;padding:0 10px 0 0;cursor:default}}.ln .no{{color:#b5b0a6;width:38px;text-align:right;padding-right:10px;flex:none;user-select:none}}
.ln.cm .tx{{color:#7b776f}}.ln.red .tx{{color:var(--red)}}.ln.on{{background:var(--hl)}}.ln.on2{{background:#fffaf0}}
a.rl{{color:var(--acc);text-decoration:none;border-bottom:1px dotted var(--acc)}}
.side{{position:sticky;top:14px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;min-height:200px}}
.side pre{{background:var(--code);border-radius:8px;padding:8px 10px;margin:6px 0 0;white-space:pre-wrap;word-break:break-word;max-height:70vh;overflow:auto}}
.side .hint{{color:var(--mut);font-size:13.5px}}.card.flash,tr.flash td{{animation:fl 1.6s}}
@keyframes fl{{0%{{background:var(--hl)}}100%{{background:inherit}}}}
footer{{margin-top:40px;color:var(--mut);font-size:12.5px}}
@media(max-width:860px){{.ex{{grid-template-columns:1fr}}.side{{position:static}}}}
</style></head><body><main>
<h1>atom2code: the rule table</h1>
<p class="sub">How a method written as a structured spec becomes Python code, with no language model in the step.</p>
<p class="lead">A method from the papers is first written as a <b>spec</b>: a list of steps, each naming one operation and
where its inputs come from. <code>generate.py</code> then turns each step into code by looking it up in one table,
<code>templates.py</code>, and filling in the blanks. It adds nothing of its own except indentation and comment lines.
So this table <i>is</i> the whole mapping from spec to code: to check any generated line, find its rule below.</p>
<div class="flow">
 <div class="st model"><b>Paper sentences</b><span>method atoms in the knowledge graph</span></div><div class="ar">→</div>
 <div class="st model"><b>Spec (JSON)</b><span>written by a language model or an expert</span></div><div class="ar">→</div>
 <div class="st"><b>Checks V1–V5</b><span>one failure and no code is written</span></div><div class="ar">→</div>
 <div class="st"><b>Look up and fill in</b><span>the rules on this page</span></div><div class="ar">→</div>
 <div class="st"><b>Python code</b><span>same spec, same bytes</span></div>
</div>
<p class="key">Violet boxes: steps where a model or a person decides. White boxes: fixed rules, the same every time.</p>
<div class="stats">
 <div class="stat"><div class="v">{n_general}</div><div class="k">general rules (file start, values, results)</div></div>
 <div class="stat"><div class="v">{n_control}</div><div class="k">control structures, with {n_parts} helper parts</div></div>
 <div class="stat"><div class="v">{n_ops}</div><div class="k">operations, one line of code each</div></div>
 <div class="stat"><div class="v">0</div><div class="k">code lines written outside these rules (comment lines and the file's opening note aside)</div></div>
</div>

<h2>General rules</h2>
<p class="sub">How a file starts, how a value is written, and how a step's results are kept. They do not depend on the field of science.</p>
<div class="grid">{general}</div>

<h2>Control structures</h2>
<p class="sub">Steps run in the order they are listed. These three add choosing and repeating; there is no jump. A <span class="ph">{{BODY}}</span>,
<span class="ph">{{THEN}}</span> or <span class="ph">{{ELSE}}</span> line is replaced by the nested steps, written with the same rules one level deeper.
Names the rules make up themselves start with <code>_</code>, which spec names may not, so they never clash.</p>
<div class="grid">{control}</div>

<h2>Operations</h2>
<p class="sub">Each operation is one line that calls the function of the same job in <code>oprt.py</code> or <code>oprt_chem.py</code>, the hand-written and reviewed runtime.
An operation that is not in this list cannot be generated: the spec is refused, which shows where the library has to grow.
Only these rules belong to a field (here: quantum chemistry benchmarks); the rules above stay the same in any field.</p>
<p class="key">Inputs: <span class="inref">name</span> a result of an earlier step, <span class="inval">name</span> a fixed value, which must say where it comes from.
<span class="ph">{{placeholders}}</span> in a template are filled with the step's inputs.</p>
{ops}

<h2>Checks before any code is written</h2>
<p class="sub">If any check fails, no code is written at all, and the failures are listed.</p>
<div class="checks">{checks}</div>

<h2>Worked example: {ex}</h2>
<p class="sub">{ex_title}. The code below is generated again while this page is built, and the page is only built if it is
byte for byte the same as <code>generated/{ex}.py</code> ({ex_lines} lines from {ex_nodes} steps).
Point at a line to see the spec step that wrote it; click a <a class="rl">[rule …]</a> to jump to the rule. Red comments mark values that are our own choice.</p>
<div class="ex"><div class="code" id="code">{code}</div>
<div class="side" id="side"><div class="hint">Point at a line of the code to see the step of the spec that wrote it.</div></div></div>

<footer>Built by <code>atom2code/rules_page.py</code> from templates.py (sha256 {tsha}…) and oplib.py (sha256 {osha}…).
Template lines, operation descriptions, rule counts and usage are read from the code; only the plain-English explanations are written by hand.</footer>
</main>
<script>
const N={data};
const side=document.getElementById('side'),rows=[...document.querySelectorAll('.ln')];
let cur=null;
function esc(s){{return s.replace(/[&<>]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;'}})[c]);}}
function show(id){{
 if(id===cur)return;cur=id;
 rows.forEach(r=>r.classList.remove('on','on2'));
 if(!id||!N[id]){{side.innerHTML='<div class="hint">This line belongs to the file header, not to a step.</div>';return;}}
 const fam=new Set([id]);let grew=true;
 while(grew){{grew=false;for(const k in N)if(!fam.has(k)&&fam.has(N[k].parent)){{fam.add(k);grew=true;}}}}
 rows.forEach(r=>{{if(r.dataset.n===id)r.classList.add('on');else if(fam.has(r.dataset.n))r.classList.add('on2');}});
 const n=N[id];let path=[],p=n.parent;while(p){{path.unshift(p);p=N[p].parent;}}
 side.innerHTML='<div><span class="rk">'+esc(id)+'</span> written by rule <a class="rl" href="#r-'+n.rule+'">'+esc(n.rule)+'</a></div>'+
  (path.length?'<div class="hint">inside '+path.map(esc).join(' → ')+'</div>':'')+
  '<div class="lbl" style="margin-top:8px">Spec step (JSON)</div><pre>'+esc(n.json)+'</pre>';
}}
rows.forEach(r=>r.addEventListener('mouseenter',()=>show(r.dataset.n)));
document.addEventListener('click',e=>{{const a=e.target.closest('a.rl');if(!a||!a.getAttribute('href'))return;
 const t=document.getElementById(a.getAttribute('href').slice(1));if(!t)return;e.preventDefault();
 t.scrollIntoView({{behavior:'smooth',block:'center'}});t.classList.remove('flash');void t.offsetWidth;t.classList.add('flash');}});
</script></body></html>
"""


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "batch1_useful"
    out = HERE / "website"
    out.mkdir(exist_ok=True)
    (out / "rules.html").write_text(page(name), encoding="utf-8")
    print("wrote", out / "rules.html")


if __name__ == "__main__":
    main()
