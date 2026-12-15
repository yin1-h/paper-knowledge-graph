"""codelinks: the code that implements an atom of a method's atomic layer (atoms.py).

A function implements an atom when it carries the decorator

    @atom(paper="<paper id>", method="<method name>", id="s1a2")

(benchmark/approaches/_atom.py defines it; any decorator named `atom` with these keywords counts). The project's
code folders (projects.json: "code_dirs" of the project) are read with `ast`: nothing is imported or run, so
code that needs software this machine lacks (RMG-Py, ChemTraYzer on the cluster) is still found. The result is
cached per file by its modification time.
"""
import ast
from pathlib import Path

import projects

_cache = {}   # path -> (mtime, [impl])


def code_dirs() -> list:
    reg = projects._load()
    cur = next((p for p in reg.get("projects", []) if p["name"] == reg.get("current")), None) or {}
    return [Path(d) for d in cur.get("code_dirs", [])]


def _kw(call, name, consts):
    """A keyword's value: a string literal, or a module-level NAME = "string" constant."""
    for k in call.keywords:
        if k.arg == name:
            if isinstance(k.value, ast.Constant):
                return k.value.value
            if isinstance(k.value, ast.Name):
                return consts.get(k.value.id)
    return None


def _scan(path: Path) -> list:
    mtime = path.stat().st_mtime
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    text = path.read_text(encoding="utf-8", errors="replace")
    out = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    lines = text.splitlines()
    consts = {t.id: n.value.value for n in (tree.body if tree else [])
              if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
              for t in n.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree) if tree else []:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            f = dec.func
            if (f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None) != "atom":
                continue
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            out.append({"paper_id": _kw(dec, "paper", consts), "method": _kw(dec, "method", consts), "atom": _kw(dec, "id", consts),
                        "function": node.name, "file": str(path), "line": node.lineno,
                        "doc": ast.get_docstring(node) or "",
                        "source": "\n".join(lines[start - 1:node.end_lineno])})
    _cache[path] = (mtime, out)
    return out


def implementations(paper_id: str = "", method: str = "") -> list:
    found = []
    for d in code_dirs():
        if d.is_dir():
            for f in sorted(d.rglob("*.py")):
                found += _scan(f)
    return [x for x in found if (not paper_id or x["paper_id"] == paper_id) and (not method or x["method"] == method)]


def for_method(paper_id: str, method: str) -> dict:
    """atom id -> its implementations (a list: an atom may be implemented in more than one place)."""
    out = {}
    for x in implementations(paper_id, method):
        out.setdefault(x["atom"], []).append(x)
    return out
