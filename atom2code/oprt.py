"""oprt: the runtime of the operation library (oplib.py). Every operation of oplib calls exactly one function here.
These functions are written and reviewed by hand, once; the generated code (generate.py) only calls them with the
literal arguments of the canonical atoms, so it holds no logic of its own.

Python 3.8+, standard library only (runs on Corinth and locally).
"""
import hashlib
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor


# ---------- structures ----------
def read_xyz_dir(directory, suffix=".xyz"):
    """All XYZ files of a directory -> {name: {"charge", "mult", "atoms": [lines]}}. Line 1 atom count, line 2
    "<charge> <multiplicity>" (format of the BH9 files of the GMTKN download, 20_bh9), then one line per atom;
    the atom lines are kept as written (no reformatting of coordinates)."""
    out = {}
    for f in sorted(os.listdir(directory)):
        if not f.endswith(suffix):
            continue
        lines = open(os.path.join(directory, f)).read().splitlines()
        n = int(lines[0].split()[0])
        charge, mult = (int(x) for x in lines[1].split()[:2])
        atoms = [l for l in lines[2:2 + n]]
        if len(atoms) != n:
            raise ValueError(f"{f}: {len(atoms)} atom lines, header says {n}")
        out[f[:-len(suffix)]] = {"charge": charge, "mult": mult, "atoms": atoms}
    return out


# ---------- ORCA ----------
def orca_input(structure, keywords, blocks=""):
    """ORCA input text: '! <keywords>', optional %blocks, then '* xyz <charge> <mult>' ... '*'."""
    head = f"! {keywords}\n" + (blocks if blocks.endswith("\n") or not blocks else blocks + "\n")
    return head + f"* xyz {structure['charge']} {structure['mult']}\n" + "\n".join(structure["atoms"]) + "\n*\n"


def write_inputs(structures, keywords, workdir, blocks_for=None):
    """One .inp per structure in workdir; blocks_for = {name: blocks} for the structures that need extra blocks."""
    os.makedirs(workdir, exist_ok=True)
    paths = {}
    for name, s in sorted(structures.items()):
        text = orca_input(s, keywords, (blocks_for or {}).get(name, ""))
        p = os.path.join(workdir, name + ".inp")
        with open(p, "w") as fh:
            fh.write(text)
        paths[name] = p
    return paths


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_orca(inputs, orca, parallel, reuse_dirs=(), log=print):
    """Run ORCA on each input (1 core each, at most `parallel` at once) -> ({name: output path}, {name: how}).
    reuse_dirs: directories of earlier runs, tried in order; an earlier output is reused only if the .inp next to
    it is byte-identical to ours (same SHA-256) and ORCA terminated normally; otherwise ORCA runs here.
    how[name] = "reused:<dir>" or "ran"."""
    how, outs, todo = {}, {}, []
    for name, inp in sorted(inputs.items()):
        out = inp[:-4] + ".out"
        outs[name] = out
        for d in reuse_dirs:
            old_inp, old_out = os.path.join(d, name + ".inp"), os.path.join(d, name + ".out")
            if os.path.exists(old_inp) and os.path.exists(old_out) and _sha(old_inp) == _sha(inp) \
                    and "ORCA TERMINATED NORMALLY" in open(old_out, errors="replace").read():
                shutil.copyfile(old_out, out)
                how[name] = "reused:" + os.path.basename(os.path.normpath(d))
                break
        else:
            todo.append((name, inp, out))

    def one(job):
        name, inp, out = job
        with open(out, "w") as fh:
            subprocess.run(["nice", orca, os.path.basename(inp)], cwd=os.path.dirname(inp), stdout=fh,
                           stderr=subprocess.STDOUT, check=False)
        how[name] = "ran"
        log(f"ran {name}")

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
        list(ex.map(one, todo))
    return outs, how


def count_values(d):
    """{key: value} -> {value: count}."""
    out = {}
    for v in d.values():
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def orca_final_energy(outputs):
    """{name: .out path} -> {name: last 'FINAL SINGLE POINT ENERGY' in Hartree, or None if missing}."""
    res = {}
    for name, p in sorted(outputs.items()):
        m = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", open(p, errors="replace").read()) \
            if os.path.exists(p) else []
        res[name] = float(m[-1]) if m else None
    return res


# ---------- reaction data ----------
def read_din(path):
    """GMTKN .din file -> [(entry name, reference value, [(coefficient, species)])]. Format: pairs of lines
    (coefficient, species) end with a line '0' followed by '<reference> <name>'; '#' lines are comments."""
    lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    out, cur, i = [], [], 0
    while i < len(lines):
        if lines[i] == "0":
            v, name = lines[i + 1].split()
            out.append((name, float(v), cur))
            cur = []
        else:
            cur.append((float(lines[i]), lines[i + 1]))
        i += 2
    return out


def stoich_energy(entries, energies, factor):
    """For each entry: sum(coefficient * E(species)) * factor -> [(name, value, reference)]; entries with a missing
    energy are left out (counted by the caller)."""
    out = []
    for name, ref, terms in entries:
        es = [energies.get(s) for _, s in terms]
        if None in es:
            continue
        out.append((name, sum(c * e for (c, _), e in zip(terms, es)) * factor, ref))
    return out


def split_by_suffix(rows, suffixes):
    """[(name, value, ref)] -> {suffix: rows whose name ends with _<suffix>}."""
    return {s: [r for r in rows if r[0].endswith("_" + s)] for s in suffixes}


def mad(rows):
    """Mean absolute deviation of value from reference over [(name, value, ref)]."""
    return sum(abs(v - r) for _, v, r in rows) / len(rows) if rows else float("nan")


def pick(d, key):
    """d[key]."""
    return d[key]


def compare_published(rows, csv_path, key_column, value_column, key_index):
    """Per-entry difference to a published column. The CSV key of an entry is name.split("_")[key_index].
    -> {"n", "max_abs_diff", "n_abs_diff_gt_0.5", "mad_published"} (mad_published: MAD of the published values
    against the same references, over the same entries)."""
    import csv
    pub = {r[key_column]: float(r[value_column]) for r in csv.DictReader(open(csv_path))}
    d, mp = [], []
    for n, v, ref in rows:
        p = pub[n.split("_")[key_index]]
        d.append(v - p)
        mp.append(abs(p - ref))
    return {"n": len(d), "max_abs_diff": max(map(abs, d)) if d else float("nan"),
            "n_abs_diff_gt_0.5": sum(abs(x) > 0.5 for x in d), "mad_published": sum(mp) / len(mp) if mp else float("nan")}


def show(label, value):
    """Print one result line."""
    if isinstance(value, float):
        value = round(value, 4)
    print(f"{label}: {value}")


# ---------- tables and simple values (used with the control nodes) ----------
def read_csv_rows(path, key_column):
    """CSV file -> {key: row dict}; the key column must be unique."""
    import csv
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r[key_column] in out:
            raise ValueError(f"{path}: key {r[key_column]!r} twice")
        out[r[key_column]] = r
    return out


def field(row, name):
    """row[name]."""
    return row[name]


def to_number(text):
    """'2.1' -> 2.1; '' or None -> None (a missing value stays missing)."""
    return None if text in ("", None) else float(text)


def equals(a, b):
    return a == b


def less_equal(a, b):
    """a <= b; False when a is missing (None)."""
    return a is not None and a <= b


def constant(value):
    return value


def count_true(mapping):
    """Number of True values."""
    return sum(1 for v in mapping.values() if v is True)


def compare_with_column(computed, rows, name):
    """computed {key: bool} against the text column rows[key][name] ('True'/'False') -> {"n", "mismatches"}."""
    bad = sorted(k for k, v in computed.items() if str(v) != rows[k][name])
    return {"n": len(computed), "mismatches": bad}


def halve(x):
    return x / 2


# ---------- records, JSON files and small decisions (validation specs) ----------
def read_json(path):
    import json
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(record, path):
    """Write in one move (temporary file, then rename), so that a file that exists is complete."""
    import json
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1))
    os.replace(path + ".tmp", path)


def read_json_files(paths):
    """{name: path} -> {name: content}."""
    return {k: read_json(p) for k, p in sorted(paths.items())}


def write_json_files(records, pattern):
    """One file per record; {name} in the pattern becomes the record's key."""
    for k, r in sorted(records.items()):
        write_json(r, pattern.replace("{name}", k))


def set_field(record, name, item):
    """Copy of the record with one more field; a missing item (None) is not written."""
    return dict(record) if item is None else dict(record, **{name: item})


def merge_records(a, b):
    """Fields of both records; the same field in both is an error."""
    both = set(a) & set(b)
    if both:
        raise ValueError(f"merge_records: {sorted(both)} in both records")
    return dict(a, **b)


def join_lists(a, b):
    return list(a) + list(b)


def is_present(x):
    """False for a missing result (None)."""
    return x is not None


def same(a, b):
    return a == b


def copy_file(source, target):
    """Copy a file -> absolute path of the copy."""
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    shutil.copyfile(source, target)
    return os.path.abspath(target)
