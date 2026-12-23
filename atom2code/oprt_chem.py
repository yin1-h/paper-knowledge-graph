"""oprt_chem: second runtime module of the operation library (oplib.py, entries with "module": "oprt_chem"): molecular
graphs, xtb, ChemTraYzer and ORCA reference calculations, for the validation of one candidate reaction.

Written by hand and reviewed once, like oprt.py: the generated code only calls these functions. Numbers that decide
something (distances, thresholds, temperatures, limits) are never set here; they are parameters, so that they stand
in the spec with their basis. What the functions do follows benchmark/validate.py and benchmark/chem.py (batch 1).

External programs (xtb, ChemTraYzer) are run once per input: a finished result in the work folder is reused only if
its input files and its command are the same as now; otherwise an existing folder is moved aside, never deleted.
Each external step prints "ran <folder>" or "reused <folder>".

Needs numpy, rdkit and pyyaml (environment cty on Corinth). A missing input (None) gives a missing result (None).
"""
import json
import os
import re
import shutil
import subprocess
import sys


def _read(path):
    with open(path, errors="replace") as f:
        return f.read()


# ---------- molecular graphs ----------
def reactant_graph(smiles):
    """SMILES of the separate reactants -> (elements, bonds) with explicit H, atoms numbered through all reactants.
    bonds is a set of frozensets. It is filled in the order RDKit gives, because the order in which the set is read
    again decides the order of the xtb constraint lines (same as batch 1)."""
    from rdkit import Chem
    elements, bonds, offset = [], set(), 0
    for smi in smiles:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        elements += [a.GetSymbol() for a in m.GetAtoms()]
        for b in m.GetBonds():
            bonds.add(frozenset((b.GetBeginAtomIdx() + offset, b.GetEndAtomIdx() + offset)))
        offset += m.GetNumAtoms()
    return elements, bonds


def edit_bonds(bonds, broken, formed):
    """Bond set after breaking and forming the given atom pairs."""
    out = set(bonds)
    for b in broken:
        out.discard(frozenset(b))
    for b in formed:
        out.add(frozenset(b))
    return out


def find_bonds(geometry, radii, scale):
    """Atom pairs closer than scale x (sum of their covalent radii)."""
    import numpy as np
    el, xyz = geometry
    return {frozenset((i, j)) for i in range(len(el)) for j in range(i + 1, len(el))
            if np.linalg.norm(xyz[i] - xyz[j]) < scale * (radii[el[i]] + radii[el[j]])}


def _embed(smi, seed):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:  # no MMFF parameters (small radicals): the embedded geometry is kept
        pass
    return [a.GetSymbol() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def embed_molecules(smiles, seed):
    """3D geometry of each molecule: RDKit embedding, then MMFF where it has parameters -> [(elements, xyz)]."""
    return [_embed(s, seed) for s in smiles]


def molecule_structures(smiles, seed):
    """{"r0": structure, "r1": ...} as ORCA structures (oprt.orca_input): embedded geometry, charge 0, doublet for a
    molecule with a radical centre and singlet otherwise."""
    from rdkit import Chem
    out = {}
    for k, s in enumerate(smiles):
        el, xyz = _embed(s, seed)
        rad = sum(a.GetNumRadicalElectrons() for a in Chem.MolFromSmiles(s).GetAtoms())
        if rad > 1:
            raise ValueError(f"{s}: more than one unpaired electron")
        out[f"r{k}"] = {"charge": 0, "mult": rad + 1,
                        "atoms": [f"{e} {x:.6f} {y:.6f} {z:.6f}" for e, (x, y, z) in zip(el, xyz)]}
    return out


def place_fragments(molecules, formed, distance):
    """Reactant complex (elements, xyz): the second molecule is turned so that its reacting atom points back at the
    first one's, and set at `distance` from it. The reacting atoms are those of the first formed bond between the two
    molecules (without one: the first atom of each)."""
    import numpy as np
    elements, xyz, frags = [], [], []
    for el, pos in molecules:
        frags.append(list(range(len(elements), len(elements) + len(el))))
        elements = elements + el
        xyz.append(pos)
    xyz = np.vstack(xyz)
    if len(frags) == 1:
        return elements, xyz
    if len(frags) != 2:
        raise ValueError("place_fragments: one or two molecules")
    side = {i: k for k, f in enumerate(frags) for i in f}
    inter = [b for b in formed if side[b[0]] != side[b[1]]]
    a, b = inter[0] if inter else (frags[0][0], frags[1][0])
    if side[a] != 0:
        a, b = b, a
    f0, f1 = frags
    d = xyz[a] - xyz[f0].mean(0)
    d = d / (np.linalg.norm(d) or 1.0)
    c1 = xyz[f1].mean(0)
    v = xyz[b] - c1
    if np.linalg.norm(v) > 1e-6:
        v = v / np.linalg.norm(v)
        axis = np.cross(v, -d)
        s, c = np.linalg.norm(axis), float(np.dot(v, -d))
        if s > 1e-8:  # Rodrigues rotation of v onto -d
            axis = axis / s
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = np.eye(3) + s * K + (1 - c) * K @ K
        else:
            R = np.eye(3) if c > 0 else -np.eye(3)
        xyz[f1] = (xyz[f1] - c1) @ R.T
    else:
        xyz[f1] = xyz[f1] - c1
    xyz[f1] += xyz[a] + distance * d - xyz[b]
    return elements, xyz


# ---------- distance constraints: lists of (atom i, atom j, distance in Angstrom), atoms from 0 ----------
def distances_set(pairs, distance):
    """The same distance for every pair."""
    return [(i, j, distance) for i, j in pairs]


def _extra(el, i, j, stretch):
    return stretch["H" if "H" in (el[i], el[j]) else "other"]


def distances_now(geometry, pairs, stretch):
    """The pairs' present distances plus stretch["H"] (pair with a hydrogen) or stretch["other"]."""
    import numpy as np
    el, xyz = geometry
    return [(i, j, float(np.linalg.norm(xyz[i] - xyz[j])) + _extra(el, i, j, stretch))
            for i, j in (tuple(sorted(p)) if isinstance(p, frozenset) else tuple(p) for p in pairs)]


def distances_covalent(geometry, pairs, radii, stretch):
    """Sum of the two covalent radii plus stretch["H"] or stretch["other"]."""
    el = geometry[0]
    return [(i, j, radii[el[i]] + radii[el[j]] + _extra(el, i, j, stretch)) for i, j in pairs]


def round_distances(constraints, digits):
    """Rounded for the record."""
    return [[i, j, round(d, digits)] for i, j, d in constraints]


# ---------- geometry files ----------
def write_xyz(geometry, path):
    """XYZ file, 6 decimals -> its path."""
    el, xyz = geometry
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [str(len(el)), ""] + [f"{e} {x:.6f} {y:.6f} {z:.6f}" for e, (x, y, z) in zip(el, xyz)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.abspath(path)


def read_xyz(path):
    """First frame of an XYZ file -> (elements, xyz)."""
    import numpy as np
    lines = _read(path).splitlines()
    n = int(lines[0].split()[0])
    rows = [l.split() for l in lines[2:2 + n]]
    if len(rows) != n:
        raise ValueError(f"{path}: {len(rows)} atom lines, header says {n}")
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


# ---------- external programs ----------
def _set_aside(folder):
    k = 1
    while os.path.exists(f"{folder}.old{k}"):
        k += 1
    os.rename(folder, f"{folder}.old{k}")


def _xtb(workdir, files, args, log, result, timeout):
    """Run `xtb <args>` in workdir with the given input files {name: text}. Reused if every input file is identical,
    the log names the same command and xtb ended there (normally or with its own error). -> path of `result`, or None."""
    logf, resf = os.path.join(workdir, log), os.path.join(workdir, result)

    def read(p):
        return _read(p) if os.path.exists(p) else None

    old = read(logf)
    ended = old is not None and ("* finished run on" in old or "abnormal termination of xtb" in old)
    call = re.search(r"program call\s*:\s*(.+)", old or "")
    same = ended and call and call.group(1).split() == ["xtb"] + args \
        and all(read(os.path.join(workdir, n)) == t for n, t in files.items())
    if same:
        print("reused", workdir)
    else:
        if os.path.exists(workdir):
            _set_aside(workdir)
        os.makedirs(workdir)
        for n, t in files.items():
            with open(os.path.join(workdir, n), "w") as f:
                f.write(t)
        env = dict(os.environ, OMP_NUM_THREADS="1", OMP_STACKSIZE="1G")
        with open(logf, "w") as f:
            try:
                rc = subprocess.run(["xtb"] + args, cwd=workdir, stdout=f, stderr=subprocess.STDOUT, env=env,
                                    timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = None
        if rc != 0:  # leave a trace, so that the failure is read again and not repeated
            with open(logf, "a") as f:
                f.write(f"\nabnormal termination of xtb (return code {rc})\n")
        print("ran", workdir)
    text = read(logf)
    ok = "abnormal termination of xtb" not in text and os.path.exists(resf)
    return (os.path.abspath(resf) if ok else None), text


XTB_METHODS = {"GFN2-xTB": ["--gfn", "2"], "GFN1-xTB": ["--gfn", "1"]}


def _xtb_model(method, unpaired, etemp, iterations):
    return XTB_METHODS[method] + ["--uhf", str(unpaired), "--etemp", str(etemp), "--iterations", str(iterations)]


def xtb_opt(start, workdir, name, constraints, force_constant, method, unpaired, etemp, iterations, timeout):
    """Geometry optimisation with xtb, distances held by harmonic constraints -> path of the optimised XYZ or None."""
    if start is None:
        return None
    files, args = {"in.xyz": _read(start)}, ["in.xyz", "--opt"] + _xtb_model(method, unpaired, etemp, iterations)
    if constraints:
        files["c.inp"] = "\n".join(
            ["$constrain", f"  force constant={force_constant}"]
            + [f"  distance: {i + 1}, {j + 1}, {d:.3f}" for i, j, d in constraints] + ["$end"]) + "\n"
        args += ["--input", "c.inp"]
    return _xtb(workdir, files, args, name + ".log", "xtbopt.xyz", timeout)[0]


def xtb_path(reactant, product, workdir, settings, method, unpaired, etemp, iterations, timeout):
    """xtb double-ended path search -> (forward barrier in kcal/mol, XYZ of the highest point), both None if it
    failed. settings: [[name, value], ...] of xtb's $path block, in this order."""
    files = {"R.xyz": _read(reactant), "P.xyz": _read(product),
             "path.inp": "$path\n" + "".join(f"   {k}={v}\n" for k, v in settings) + "$end\n"}
    args = ["R.xyz", "--path", "P.xyz", "--input", "path.inp"] + _xtb_model(method, unpaired, etemp, iterations)
    ts, text = _xtb(workdir, files, args, "path.log", "xtbpath_ts.xyz", timeout)
    m = re.findall(r"forward\s+barrier \(kcal\)\s*:\s*([-\d.]+)", text)
    return (float(m[-1]), ts) if ts and m else (None, None)


# ---------- ChemTraYzer ----------
def write_cty_config(geometry, workdir, active_atoms, reactants, products, charge, multiplicity, method, software,
                     executable, resources, ts_options, irc_options, minimum_options, check_options):
    """config.yaml and ts_guess.xyz of one ChemTraYzer TSInvestigation -> path of the config. An existing config with
    the same content and the same geometry is left as it is."""
    import yaml
    from rdkit import Chem

    def inchi(smiles):
        return [Chem.MolToInchi(Chem.MolFromSmiles(s)) for s in smiles]

    def qm(extra):
        return dict({"available_resources": dict(resources), "mthd": {"name": method, "software": software}}, **extra)

    cfg = {"config": {"job_system": {"type": "blocking"}, "console_level": "info", "log_level": "debug"},
           "submit": {"initial_geo": "ts_guess.xyz", "e_state": [charge, multiplicity],
                      "active_atoms": list(active_atoms), "expected_reaction": [inchi(reactants), inchi(products)],
                      "options": dict(check_options, preopt_options=None, spe_options=None,
                                      tsopt_options=qm(ts_options), irc_options=qm(irc_options),
                                      endpoint_opt_options=qm(minimum_options), opt_options=qm(minimum_options),
                                      programs=[{"name": software, "executable": executable}])}}
    path, geo, text = os.path.join(workdir, "config.yaml"), os.path.join(workdir, "ts_guess.xyz"), _read(geometry)
    if os.path.exists(path) and yaml.safe_load(_read(path)) == cfg and os.path.exists(geo) and _read(geo) == text:
        return os.path.abspath(path)
    if os.path.exists(workdir):
        _set_aside(workdir)
    os.makedirs(workdir)
    with open(geo, "w") as f:
        f.write(text)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return os.path.abspath(path)


def run_cty(config, submit_script, drive_script):
    """Submit the investigation and drive it to its end (an interrupted workspace is continued) -> path of the result
    file, or None. Reused if the result file next to this config exists."""
    d = os.path.dirname(config)
    res = os.path.join(d, "cty_result.json")
    if os.path.exists(res):
        print("reused", d)
        return res
    if not os.path.exists(os.path.join(d, "ws")):
        with open(os.path.join(d, "cty.log"), "w") as f:
            subprocess.run([sys.executable, submit_script, "submit", "ws", "-c", "config.yaml"], cwd=d, stdout=f,
                           stderr=subprocess.STDOUT, check=False)
    with open(os.path.join(d, "cty_drive.log"), "a") as f:
        subprocess.run([sys.executable, drive_script, "ws"], cwd=d, stdout=f, stderr=subprocess.STDOUT, check=False)
    print("ran", d)
    return res if os.path.exists(res) else None


def cty_outcome(result_file):
    """What ChemTraYzer found -> record. confirmed: the investigation finished without any failure, which includes
    that the IRC ends are the expected reactants and products (otherwise it carries a WrongReactionFailure).
    No result file: not confirmed, failure "NoResult"."""
    if result_file is None:
        return {"confirmed": False, "failure": "NoResult"}
    d = json.loads(_read(result_file))
    chain = d.get("failure_chain") or []
    out = {"cty_status": d.get("status"),
           "confirmed": d.get("status") == "FINISHED" and not d.get("failed") and not chain}
    for c in chain:
        m = re.search(r"actual reaction[^:]*:\s*(.+)", c.get("msg") or "")
        if m:
            out["actual_reaction"] = m.group(1).strip()
    if chain:
        out["failure"] = chain[-1]["type"]
        out["failure_chain"] = [c["type"] for c in chain]
        msgs = [c["msg"] for c in chain if c.get("msg")]
        if msgs:
            out["reason"] = msgs[-1]
    elif not out["confirmed"]:
        out["failure"] = "NotFinished"
    return out


def _orca_energies(text):
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", text)
    z = re.findall(r"Zero point energy\s+\.\.\.\s+([-\d.]+)\s+Eh", text)
    return (float(e[-1]) if e else None), (float(z[-1]) if z else None)


def cty_ts_energies(config):
    """Last TS optimisation of the workspace: {"ts_out", "E_ts", "zpe_ts", "imag_freqs"} (Hartree; 1/cm), {} if none."""
    jobs = os.path.join(os.path.dirname(config), "ws", "jobs")
    outs = []
    for j in sorted(os.listdir(jobs)) if os.path.isdir(jobs) else []:
        f = os.path.join(jobs, j, "results.out")
        if os.path.exists(os.path.join(jobs, j, "OrcaTSOptJob.inp")) and os.path.exists(f):
            outs.append((os.path.getmtime(f), f))
    if not outs:
        return {}
    f = max(outs)[1]
    text = _read(f)
    out = {"ts_out": f}
    e, z = _orca_energies(text)
    if e is not None:
        out["E_ts"] = e
    if z is not None:
        out["zpe_ts"] = z
    last = text.rsplit("VIBRATIONAL FREQUENCIES", 1)[-1].split("NORMAL MODES", 1)[0]  # the final frequencies only
    out["imag_freqs"] = [float(x) for x in
                         re.findall(r"^\s*\d+:\s+(-[\d.]+)\s+cm\*\*-1\s+\*\*\*imaginary mode\*\*\*", last, re.M)]
    return out


# ---------- energies ----------
def orca_thermo(output):
    """One ORCA opt + freq output -> {"E", "zpe", "ok"}: last energy and zero-point energy in Hartree, ORCA ended
    normally."""
    text = _read(output)
    e, z = _orca_energies(text)
    return {"E": e, "zpe": z, "ok": "ORCA TERMINATED NORMALLY" in text}


def barrier_heights(ts, references, factor):
    """(dE, dE0): energy of the TS minus the sum of the separate reactants, electronic and with zero-point energies,
    times factor; None where a term is missing."""
    refs = list(references.values())
    e, z = ts.get("E_ts"), ts.get("zpe_ts")
    if e is None or not refs or any(r["E"] is None for r in refs):
        return None, None
    er = sum(r["E"] for r in refs)
    de = (e - er) * factor
    if z is None or any(r.get("zpe") is None for r in refs):
        return de, None
    return de, (e + z - er - sum(r["zpe"] for r in refs)) * factor
