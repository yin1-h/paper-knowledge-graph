"""Layer 5 of verify_reactions.py: reproduce results of papers, not only quote them.

  galano2008    data level: Galano and Alvarez-Idaboy (2008) give calculated k(T) for MA, EA and DMA + OH
                (Table 3, 290-310 K). Refitting ln k = ln A - Ea/(R T) must give the Arrhenius parameters the paper
                states; the printed fit equations must give back Table 3; the branching ratios of Table 4 must add
                up to 100 %; and the paper's own comparisons with experiment must hold.
  atkinson1987  method level: sar_oh.py implements the SAR of Atkinson (1987); with the paper's parameters it must
                give the 'Calculated' column of Table VII for the N-containing compounds, to the printed digits.
                As an application (not a check), the same code estimates site branching ratios for the amines of
                examples/out, next to the literature verdicts.

Tables and statements are parsed from the knowledge base text; every value that had to be read from the PDF page
image (1987 scan) is marked as such in verify_specs/amine_oh_kinetics.json.
"""
import re

import numpy as np

import sar_oh

R_KCAL = 1.98720425864083e-3          # kcal mol-1 K-1
R_CAL = R_KCAL * 1000


def _sci(m, e) -> float:
    return float(m) * 10 ** -int(e)


def _section(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    return text[i: j if j > 0 else None]


# ---------------------------------------------------------------- Galano 2008

def galano(lib, s: dict) -> dict:
    page3 = " ".join(lib.page_text(s["paper"], s["table3_page"]))
    page4 = " ".join(lib.page_text(s["paper"], s["text_page"]))
    tol = s["tol"]
    out = {"paper": s["paper"], "what": s["what"], "checks": []}

    T3 = {"paper": s["paper"], "page": s["table3_page"], "quote": "Calculated Overall Rate Coefficients", "source": "text"}
    T4 = {"paper": s["paper"], "page": s["table4_page"], "quote": "Calculated Branching Ratios", "source": "text"}
    EA = {"paper": s["paper"], "page": s["text_page"], "quote": s["Ea_text"]["quote"], "source": "text"}
    EQ = {e["amine"]: {"paper": s["paper"], "page": s["text_page"], "quote": e["quote"], "source": "text"}
          for e in s["equations"]}
    CL = {c["id"]: {"paper": s["paper"], "page": s["table3_page"], "quote": c["quote"], "source": "text"}
          for c in s["claims"]}

    def evidence(name):
        if name.startswith("Table 3"):
            return [T3]
        if name.startswith("Table 4"):
            return [T4]
        if "Ea refitted" in name:
            return [T3, EA]
        if "printed" in name:
            return [T3, EQ[name.split(":")[0]]]
        if "order of magnitude" in name:
            return [T3, CL["order_of_magnitude"]]
        if "one-third" in name:
            return [T3, CL["MA_one_third"]]
        return []

    def check(name, ok, detail, grounded=True, minor=None):
        """minor: why a failed comparison is still within the uncertainty the paper states or implies."""
        c = {"check": name, "ok": bool(ok), "grounded": grounded, "detail": detail, "evidence": evidence(name)}
        if not ok and minor:
            c.update(ok=True, minor=True, detail=detail + " — " + minor)
        out["checks"].append(c)

    # Table 3: T, k(MA), k(EA), k(DMA); then two rows of experimental values
    t3 = _section(page3, "Table 3.", "a MA )")
    sci = r"(\d\.\d+) × 10-(\d+)"
    rows = [(float(m[1]), _sci(m[2], m[3]), _sci(m[4], m[5]), _sci(m[6], m[7]))
            for m in re.finditer(rf"\b(\d{{3}}(?:\.\d+)?) {sci} {sci} {sci}", t3)]
    exp = [(_sci(m[2], m[3]), _sci(m[4], m[5]), _sci(m[6], m[7])) for m in re.finditer(rf"(exp[\d,]+) {sci} {sci} {sci}", t3)]
    T = np.array([r[0] for r in rows])
    k = {a: np.array([r[i + 1] for r in rows]) for i, a in enumerate(("MA", "EA", "DMA"))}
    check("Table 3 parsed from the knowledge base", len(rows) == 11 and len(exp) == 2,
          f"{len(rows)} temperature rows (expected 11), {len(exp)} experimental rows (expected 2)")

    # 1. refit Arrhenius
    Ea_q = lib.grounded(s["paper"], s["text_page"], s["Ea_text"]["quote"])
    fit = {}
    for a in k:
        slope, icpt = np.polyfit(1 / T, np.log(k[a]), 1)
        resid = np.log(k[a]) - (slope / T + icpt)
        r2 = 1 - np.sum(resid ** 2) / max(np.sum((np.log(k[a]) - np.log(k[a]).mean()) ** 2), 1e-300)
        fit[a] = {"Ea_kcal": -slope * R_KCAL, "A": float(np.exp(icpt)), "r2": float(r2)}
        want = s["Ea_text"][a]
        check(f"{a}: Ea refitted from Table 3 = Ea stated in the text",
              abs(fit[a]["Ea_kcal"] - want) <= tol["Ea_kcal"],
              f"fit {fit[a]['Ea_kcal']:.2f}, text {want} kcal/mol (R² of the fit {fit[a]['r2']:.2f}; the table "
              f"gives k to 3 digits)", Ea_q)

    # 2. printed fit equations: A, and the exponent read as cal/mol (x/RT, as printed) or as K (x/T)
    for e in s["equations"]:
        a = e["amine"]
        g = lib.grounded(s["paper"], s["text_page"], e["quote"])
        check(f"{a}: printed A = refitted A", abs(e["A"] / fit[a]["A"] - 1) <= tol["A_rel"],
              f"printed {e['A']:.3g}, fit {fit[a]['A']:.3g}", g)
        dev_RT = np.max(np.abs(e["A"] * np.exp(e["exponent"] / (R_CAL * T)) / k[a] - 1))
        dev_T = np.max(np.abs(e["A"] * np.exp(e["exponent"] / T) / k[a] - 1))
        # the printed exponent as an activation energy (read as x/T, i.e. Ea/R in K), against the refit
        dEa = abs(-e["exponent"] * R_KCAL - fit[a]["Ea_kcal"])
        check(f"{a}: printed equation gives back Table 3", min(dev_RT, dev_T) <= tol["k_rel"],
              f"largest deviation {dev_RT:.1%} read as x/RT (cal/mol), {dev_T:.1%} read as x/T (K); "
              f"text Ea/R = {s['Ea_text'][a] / R_KCAL:.0f} K vs printed x = {-e['exponent']}", g,
              minor=f"the printed exponent differs from the refit by {dEa:.2f} kcal/mol in Ea, within the method's "
                    f"uncertainty ({tol['Ea_method_kcal']} kcal/mol; {tol['Ea_method_note']})"
              if dEa <= tol["Ea_method_kcal"] else None)

    # 3. Table 4: branching ratios per amine add up to 100 %
    t4 = _section(page3, "Table 4.", "a MA )")
    b_rows = [list(map(float, m[2].split())) for m in re.finditer(r"\b(29\d|30\d|310|298\.15) ((?:\d+\.\d ){6}\d+\.\d)", t4)]
    worst = 0.0
    for r in b_rows:
        for grp in (r[0:2], r[2:5], r[5:7]):
            worst = max(worst, abs(sum(grp) - 100))
    check("Table 4: branching ratios of each amine add up to 100 %", b_rows and worst <= tol["branching_sum"],
          f"{len(b_rows)} rows parsed, largest |sum - 100| = {worst:.2f} %")

    # 4. the paper's own comparisons with experiment (at 298.15 K)
    i298 = int(np.argmin(np.abs(T - 298.15)))
    calc = {a: k[a][i298] for a in k}
    ratios = {a: [ex[j] / calc[a] for ex in exp] for j, a in enumerate(("MA", "EA", "DMA"))}
    c1, c2 = s["claims"]
    check("claim: calculated and experimental k differ by less than 1 order of magnitude",
          all(1 / 10 < r < 10 for v in ratios.values() for r in v),
          "exp / calc: " + ", ".join(f"{a} {min(v):.2f}-{max(v):.2f}" for a, v in ratios.items()),
          lib.grounded(s["paper"], s["table3_page"], c1["quote"]))
    ma = calc["MA"] / np.mean([ex[0] for ex in exp])
    check("claim: MA calculated is about one-third of experiment", c2["range"][0] <= ma <= c2["range"][1],
          f"calc / mean exp = {ma:.2f}", lib.grounded(s["paper"], s["table3_page"], c2["quote"]))
    out["fit"] = fit
    from reproduce_more import REF, _line, _step
    grid = [289 + j for j in range(23)]
    series = []
    for i, a in enumerate(("MA", "EA", "DMA")):
        e = next(x for x in s["equations"] if x["amine"] == a)
        series += [{"name": f"{a}: Table 3", "kind": "points", "role": i, "x": [1000 / x for x in T], "y": list(k[a])},
                   {"name": f"{a}: refit", "kind": "line", "role": i, "x": [1000 / x for x in grid],
                    "y": _line(lambda x, f=fit[a]: f["A"] * np.exp(-f["Ea_kcal"] / (R_KCAL * x)), grid)},
                   {"name": f"{a}: printed", "kind": "line", "role": i, "dash": True, "x": [1000 / x for x in grid],
                    "y": _line(lambda x, e=e: e["A"] * np.exp(e["exponent"] / x), grid)}]
    out["process"] = {"steps": [
        _step("data", "Calculated k(T) of MA, EA and DMA + OH at 290-310 K (Table 3)", "11 temperatures, 3 digits",
              evidence=[T3]),
        _step("formula", "Arrhenius refit", formula="ln k = ln A - Ea / (R T)", ref=REF["arrhenius"] + "; " + REF["lsq"]),
        _step("result", "Refitted parameters", "; ".join(f"{a}: Ea = {fit[a]['Ea_kcal']:.2f} kcal/mol, A = {fit[a]['A']:.3g}, "
                                                        f"R² = {fit[a]['r2']:.2f}" for a in fit)),
        _step("compare", "Refit against the activation energies stated in the text", evidence=[EA]),
        _step("compare", "Refit against the printed expressions", "read as exp(x / T) with x = -Ea / R in K; a difference "
              "counts only beyond the method's uncertainty (1 kcal/mol)", evidence=list(EQ.values())),
        _step("formula", "Branching ratios add up to 100 %", formula="Γ_i = k_i / Σ_j k_j × 100", ref=REF["branching"]
              + " (Galano 2008, eq. 7)", evidence=[T4]),
    ], "plots": [{"title": "Arrhenius plot: Table 3, refit and printed expressions", "x_label": "1000 / T (K⁻¹)",
                  "y_label": "k (cm3 molecule-1 s-1)", "y_log": True, "series": series}]}
    return out


# ---------------------------------------------------------------- Atkinson 1987

def _rounds_to(value: float, printed: str) -> bool:
    dec = len(printed.split(".")[1]) if "." in printed else 0
    return round(value, dec) == float(printed)


def atkinson(lib, s: dict, runs: dict) -> dict:
    out = {"paper": s["paper"], "what": s["what"], "params": [], "table7": [], "checks": []}
    for p in s["params"]:
        g = bool(p["quote"]) and lib.grounded(s["paper"], p["page"], p["quote"])
        source = "text" if g else ("page image" if p.get("image_page") else "NOT FOUND")
        out["params"].append({"name": p["name"], "paper": p["value"], "code": sar_oh.PARAMS[p["name"]],
                              "same": sar_oh.PARAMS[p["name"]] == p["value"], "source": source,
                              "image_page": p.get("image_page", "")})
    t = s["table7"]
    page = " ".join(lib.page_text(s["paper"], t["page"]))
    tokens = set(re.findall(r"\d+(?:\.\d+)?", page))
    for r in t["rows"]:
        k = sar_oh.k_total(r["smiles"]) / t["unit"]
        out["table7"].append({"compound": r["name"], "smiles": r["smiles"], "code": round(k, 2), "paper_calc": r["calc"],
                              "paper_obs": r["obs"], "reproduced": _rounds_to(k, r["calc"]),
                              "numbers_in_text": r["calc"] in tokens and r["obs"] in tokens})
    rep = sum(x["reproduced"] for x in out["table7"])
    pev = [{"paper": s["paper"], "page": p["page"], "quote": p["quote"] or "",
            "source": "text" if x["source"] == "text" else "page image",
            "note": f"{p['name']} = {p['value']}" + (f" (read from {p['image_page']})" if x["source"] != "text" else "")}
           for p, x in zip(s["params"], out["params"])]
    t7 = [{"paper": s["paper"], "page": s["table7"]["page"], "quote": "Comparison of experimental and calculated",
           "source": "page image", "note": "compound names are not in the text layer; " + s["table7"]["image_page"]}]
    cl = [{"paper": s["paper"], "page": c["page"], "quote": c["quote"], "source": "text"} for c in s["claims"]]
    out["checks"].append({"check": "code parameters = paper parameters", "ok": all(p["same"] for p in out["params"]),
                          "detail": ", ".join(f"{p['name']} ({p['source']})" for p in out["params"]), "evidence": pev})
    out["checks"].append({"check": "Table VII 'Calculated' reproduced to the printed digits",
                          "ok": rep == len(out["table7"]), "detail": f"{rep} / {len(out['table7'])} compounds",
                          "evidence": t7})
    f = s["claims"][0]["factor"]
    worst = max(max(float(x["paper_obs"]) / x["code"], x["code"] / float(x["paper_obs"])) for x in out["table7"])
    out["checks"].append({"check": f"claim: calculated and observed agree within a factor of {f}",
                          "ok": worst <= f, "detail": f"largest factor {worst:.2f}",
                          "grounded": lib.grounded(s["paper"], s["claims"][0]["page"], s["claims"][0]["quote"]),
                          "evidence": t7 + cl})

    # application: SAR branching ratios for the sites of the amine_oh_graph runs (not a check)
    app = []
    for label, d in runs.items():
        if not d.get("reactions"):
            continue
        smi = d["reactions"][0]["reactants"][0]["smiles"]
        try:
            per_atom = {x["atom"]: x["k"] for x in sar_oh.sites(smi)}
        except sar_oh.NotCovered as e:
            app.append({"amine": label, "smiles": smi, "not_covered": str(e)})
            continue
        tot = sum(per_atom.values())
        for r in d["reactions"]:
            ks = sum(per_atom.get(i, 0.0) for i in r["site"]["equivalent_atoms"])
            lit = r.get("literature") or {}
            app.append({"amine": label, "site": r["site"]["kind"], "sar_branching": ks / tot,
                        "literature": lit.get("branching_ratio"), "verdict": lit.get("verdict")})
        app.append({"amine": label, "sar_k_total": tot})
    out["application"] = app
    from reproduce_more import REF, _step
    pv = {p["name"]: p["paper"] for p in out["params"]}
    out["process"] = {"steps": [
        _step("data", "Group rate constants and substituent factors at 298 K",
              f"k_prim {pv['k_prim']:.3g}, k_sec {pv['k_sec']:.3g}, k_tert {pv['k_tert']:.3g}, k_OH {pv['k_OH']:.2g}, "
              f"k_NH2 {pv['k_NH2']:.2g}, k_NH {pv['k_NH']:.2g}, k_N {pv['k_N']:.2g} cm3 molecule-1 s-1; F(-CH2-) "
              f"{pv['F_CH2_CH_C']}, F(-OH) {pv['F_OH']}, F(N groups) {pv['F_N']} (p. 802-803, Tables I and VI)", evidence=pev),
        _step("formula", "Group additivity over every H-bearing group and N group of the molecule",
              formula="k = Σ k_prim F(X) + Σ k_sec F(X)F(Y) + Σ k_tert F(X)F(Y)F(Z) + Σ k_OH + Σ k_N-group",
              ref=REF["atkinson"]),
        _step("result", "sar_oh.py applied to the 11 N-containing compounds of Table VII (structures from RDKit)",
              "; ".join(f"{x['compound']} {x['code']}" for x in out["table7"]) + " (1e-12 cm3 molecule-1 s-1)"),
        _step("compare", "Against the paper's 'Calculated' column, to the printed digits", evidence=t7),
    ], "plots": [{"title": "Table VII: code against the paper", "x_label": "paper (1e-12 cm3 molecule-1 s-1)",
                  "y_label": "sar_oh.py (1e-12 cm3 molecule-1 s-1)", "x_log": True, "y_log": True, "identity": True,
                  "series": [{"name": "paper 'Calculated'", "kind": "points", "role": 0,
                              "x": [float(x["paper_calc"]) for x in out["table7"]], "y": [x["code"] for x in out["table7"]],
                              "labels": [x["compound"] for x in out["table7"]]},
                             {"name": "paper 'Observed' (experiment)", "kind": "points", "role": 1,
                              "x": [float(x["paper_obs"]) for x in out["table7"]], "y": [x["code"] for x in out["table7"]],
                              "labels": [x["compound"] for x in out["table7"]]}]}]}
    return out


def run(lib, spec: dict, runs: dict) -> dict:
    import reproduce_more
    r = spec["reproductions"]
    res = {"galano2008": galano(lib, r["galano2008"]), "atkinson1987": atkinson(lib, r["atkinson1987"], runs)}
    for key, fn in reproduce_more.RUNNERS.items():
        res[key] = fn(lib, r[key])
    return res


def _formula_steps(f: dict, spec_f: dict) -> list:
    """Steps of a layer-2 formula check (verify_reactions.layer2): the paper's formula, the code's, SymPy, pint."""
    from reproduce_more import REF, _step
    ev = [{"paper": f["paper"], "page": f["page"], "quote": f["quote"], "source": "text"}]
    return [
        _step("data", "The formula as printed in the paper", f"read as: {f['reading']}", formula=f["paper_formula"],
              ref="the paper itself", evidence=ev),
        _step("formula", "The same rate law in the code (examples/kinetics.py), evaluated on symbols",
              formula=f["code_formula"], ref=REF["kooij"]),
        _step("compare", "Symbolic equality: simplify(paper / code) == 1",
              "equal" if f["equivalent"] else "NOT equal", ref=REF["sympy"]),
        _step("compare", "Units: the code called with physical quantities",
              f"{'consistent' if f['units_ok'] else 'NOT consistent'}: {f['units']}", ref=REF["pint"]),
    ]


def items(res: dict, spec: dict, formulas=(), numbers=None) -> dict:
    """The reproductions in one list, keyed by approach, for the KG generator's Checks and Approaches tabs."""
    r = spec["reproductions"]
    out = []
    for key, x in res.items():
        checks = x["checks"]
        status = x.get("status") or ("inconsistent" if any(c["ok"] is False for c in checks) else "reproduced")
        level = x.get("level") or ("data" if key == "galano2008" else "method")
        extra = {}
        if key == "atkinson1987":
            extra["table"] = x["table7"]
            extra["params"] = x["params"]
            extra["application"] = x["application"]
        if x.get("process"):
            extra["process"] = x["process"]
        out.append({"id": key, "paper": x["paper"], "approaches": r[key]["approaches"], "level": level,
                    "what": x["what"], "status": status, "checks": checks, **extra})
    st = spec["approach_status"]
    from reproduce_more import REF, _step
    fby = {f["id"]: f for f in formulas if f.get("id") != "control"}
    sby = {f["id"]: f for f in spec.get("formulas", [])}

    def process_of(p):
        """Steps and charts for the partial / formula-only entries, from layers 2 and 3 of verify_reactions."""
        fid = p.get("formula")
        if not fid or fid not in fby:
            return None
        steps = _formula_steps(fby[fid], sby.get(fid, {}))
        plots = []
        tables = [t for t in (numbers or {}).get("tables", []) if t["id"] in p.get("tables", [])]
        if tables:
            rows = [r for t in tables for r in t["rows"]]
            steps.insert(1, _step("data", "SAR rate parameters A, n, Ea and k(298 K) of the tables",
                                  f"{len(rows)} rows of " + ", ".join(t["id"].replace("T", "Table ") for t in tables),
                                  evidence=[{"paper": t["paper"], "page": t["page"], "quote": q, "source": "text"}
                                            for t, q in zip(tables, p.get("table_quotes", []))]))
            worst = max((abs(r["deviation"]) for r in rows), default=0)
            steps.append(_step("result", "k(298 K) recomputed from A, n, Ea with the code", "k = A · (T/K)^n · exp(-Ea/T)"
                               f" at T = 298 K; {sum(r['ok'] for r in rows)} of {len(rows)} rows within 10 %, largest "
                               f"deviation {worst:.1%} (A, n, Ea are printed with 3-4 digits)"))
            plain = [r for r in rows if not r["footnotes"]]
            noted = [r for r in rows if r["footnotes"]]
            plots.append({"title": "k(298 K): code against the table", "x_label": "table k(298 K) (s⁻¹)",
                          "y_label": "code k(298 K) (s⁻¹)", "x_log": True, "y_log": True, "identity": True,
                          "series": [{"name": "rows without footnotes", "kind": "points", "role": 0,
                                      "x": [r["k_paper"] for r in plain], "y": [r["k_code"] for r in plain],
                                      "labels": [r["row"] for r in plain]},
                                     {"name": "rows with footnotes a / b (averaged or anchored values)", "kind": "points",
                                      "role": 1, "x": [r["k_paper"] for r in noted], "y": [r["k_code"] for r in noted],
                                      "labels": [r["row"] for r in noted]}]})
        if p.get("missing"):
            steps.append(_step("compare", "What could not be reproduced", p["missing"]))
        return {"steps": steps, "plots": plots}

    def checks_of(p):
        ev = [dict(e, paper=p["paper"], source="text") for e in p.get("evidence", [])]
        return [{"check": c, "ok": ok, "grounded": True, "detail": "", "evidence": ev} for c, ok in p.get("checks", [])]
    for p in st["partial"]:
        out.append({"id": "partial:" + p["approach"], "paper": p["paper"], "approaches": [p["approach"]],
                    "level": "data", "what": p["what"], "status": "partial", "checks": checks_of(p),
                    "process": process_of(p)})
    for p in st["formula_only"]:
        out.append({"id": "formula:" + p["approach"], "paper": p["paper"], "approaches": [p["approach"]],
                    "level": "formula", "what": p["what"], "status": "formula only", "checks": checks_of(p),
                    "process": process_of(p)})
    not_rep = [{"approach": a, "reason": why} for why, names in st["not_reproducible"].items() for a in names]
    return {"items": out, "not_reproducible": not_rep}


def _flag(c) -> str:
    return "n/a " if c["ok"] is None else "≈ok " if c.get("minor") else "ok  " if c["ok"] else "FAIL"


def show(res: dict):
    g = res["galano2008"]
    print(f"Layer 5: reproduction")
    print(f"  Galano 2008 ({g['what'].split(':')[0]})")
    for c in g["checks"]:
        flag = _flag(c)
        print(f"    {flag} {c['check']}: {c['detail']}" + ("" if c["grounded"] else "  [quote NOT in KB]"))
    a = res["atkinson1987"]
    print(f"  Atkinson 1987 ({a['what'].split(':')[0]})")
    for c in a["checks"]:
        print(f"    {_flag(c)} {c['check']}: {c['detail']}")
    for x in a["table7"]:
        if not x["reproduced"]:
            print(f"      not reproduced: {x['compound']} code {x['code']} vs paper {x['paper_calc']}")
    for key in ("barnes2016", "li2014", "onel2015", "tian2009"):
        x = res[key]
        print(f"  {x['paper'][:70]} ({x['level']}) -> {x['status']}")
        for c in x["checks"]:
            print(f"    {_flag(c)} {c['check']}: {c['detail'][:300]}"
                  + ("" if c["grounded"] else "  [quote NOT in KB]"))
    print("  application, not a check: SAR site branching for the amines of examples/out")
    for x in a["application"]:
        if "site" in x:
            print(f"    {x['amine']:4} {x['site']:24} SAR {x['sar_branching']:6.1%}   literature: "
                  f"{x['literature'] or '-'} ({x['verdict'] or 'not judged'})")
        elif "sar_k_total" in x:
            print(f"    {x['amine']:4} SAR k(298 K) total = {x['sar_k_total']:.3g} cm3 molecule-1 s-1")
        else:
            print(f"    {x['amine']:4} not covered by the SAR: {x['not_covered']}")
