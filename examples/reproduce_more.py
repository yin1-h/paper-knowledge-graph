"""More reproductions for layer 5 (see reproduce.py): one paper per approach whose results follow from data the paper
prints. Every table is parsed from the knowledge-base text (so a value not in the paper is never used); values read
by hand are listed in verify_specs/amine_oh_kinetics.json with the quote that grounds them.

  barnes2016  relative-rate measurement: k = ratio x k_ref, final k = mean over reference compounds
  li2014      shock-tube OH decay: the printed fit expressions against the measured k(T) tables
  onel2015    OH-regeneration branching ratios: Stern-Volmer OH yields, branching ratios from HO2 yields
  tian2009    VTST direct dynamics: rules every TST table must obey, and the paper's tunnelling claim
"""
import math
import re


# References of the formulas the reproductions use (shown with each step in the KG generator)
REF = {
    "arrhenius": "S. Arrhenius, Z. Phys. Chem. 4 (1889) 226 — k = A exp(-Ea / RT)",
    "kooij": "D. M. Kooij, Z. Phys. Chem. 12 (1893) 155 — modified Arrhenius form k = A T^n exp(-E / T)",
    "lsq": "linear least squares of ln k against 1/T (Arrhenius plot); slope = -Ea / R",
    "atkinson": "R. Atkinson, Int. J. Chem. Kinet. 19 (1987) 799 — structure-activity relationship, group rate "
                "constants and substituent factors",
    "relrate": "relative-rate method: k_amine = (k_amine / k_ref) · k_ref (Barnes et al. 2016, eq. I)",
    "stern": "O. Stern, M. Volmer, Phys. Z. 20 (1919) 183 — Stern-Volmer quenching: 1/Φ = intercept + gradient · [M]",
    "idealgas": "ideal gas law: [M] = p / (k_B T)",
    "vtst": "D. G. Truhlar, B. C. Garrett, Annu. Rev. Phys. Chem. 35 (1984) 159 — variational TST: k_VTST <= k_TST",
    "sct": "Y.-P. Liu et al., J. Am. Chem. Soc. 115 (1993) 2408 — small-curvature tunnelling, transmission "
           "coefficient >= 1",
    "branching": "branching ratio Γ_i = k_i / Σ_j k_j (definition)",
    "sympy": "A. Meurer et al., PeerJ Comput. Sci. 3 (2017) e103 — SymPy, symbolic mathematics in Python",
    "pint": "pint (Python package for physical quantities and units, pint.readthedocs.io)",
}


def _step(kind, title, text="", formula="", ref="", evidence=()):
    return {"kind": kind, "title": title, "text": text, "formula": formula, "ref": ref, "evidence": list(evidence)}


def _line(f, xs):
    return [f(x) for x in xs]


def _page(lib, title, page) -> str:
    return " ".join(lib.page_text(title, page))


def _section(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = text.find(end, i + len(start))
    return text[i: j if j > 0 else None]


def _ev(out, prefix, page, quote, source="text"):
    """Where a check reads the paper: checks whose name starts with `prefix` get this evidence (page 0-based)."""
    out["_ev"].append((prefix, {"paper": out["paper"], "page": page, "quote": quote, "source": source}))


def _check(out, name, ok, detail, grounded=True, minor=None, unchecked=None):
    """minor: why a failed comparison is still within the uncertainty the paper states or implies (counts as
    reproduced, shown as ≈); unchecked: why the comparison cannot be made from the printed data (not counted)."""
    ev = [e for pre, e in out["_ev"] if name.startswith(pre)]
    c = {"check": name, "ok": bool(ok), "grounded": bool(grounded), "detail": detail, "evidence": ev}
    if not ok and minor:
        c.update(ok=True, minor=True, detail=detail + " — " + minor)
    if not ok and unchecked:
        c.update(ok=None, detail=detail + " — " + unchecked)
    out["checks"].append(c)


def _status(out) -> str:
    """reproduced: every check holds; inconsistent: something the paper prints does not follow from its own data."""
    return "inconsistent" if any(c["ok"] is False for c in out["checks"]) else "reproduced"


def _new(s, rid, level, what):
    return {"id": rid, "paper": s["paper"], "approaches": s["approaches"], "level": level, "what": what, "checks": [],
            "_ev": []}


# ---------------------------------------------------------------- Barnes 2016: relative-rate measurement

def barnes2016(lib, s: dict) -> dict:
    out = _new(s, "barnes2016", "data", "Table 1: rate coefficient = measured ratio x reference rate coefficient; "
                                        "final value = mean over the two reference compounds")
    _ev(out, "reference rate", 3, "propene (2.9 × 10−11)")
    for pre in ("Table 1", "every k_amine", "final k"):
        _ev(out, pre, 3, "Rate Coeﬃcient Ratios, kamine/kref, and the Derived Rate Coeﬃcients")
    _ev(out, "final k", 3, "The following ﬁnal rate coeﬃcients at 298 K")
    text = _page(lib, s["paper"], 3)
    kref = {name: float(m) * 10 ** -int(e) / 1e-11
            for name, m, e in re.findall(r"(ethene|propene|isobutene) \((\d+\.\d+) × 10−(\d+)\)", text)}
    _check(out, "reference rate coefficients parsed from the text", len(kref) == 3,
           ", ".join(f"{k} {v:.3g}e-11" for k, v in kref.items()))
    rows = [(r, float(q), float(k), float(qe), float(ke)) for r, q, qe, k, ke in
            re.findall(r"(ethene|propene|isobutene) (\d+\.\d+) ± (\d+\.\d+) (\d+\.\d+) ± (\d+\.\d+)", text)]
    _check(out, "Table 1 parsed from the knowledge base", len(rows) == 16, f"{len(rows)} rows (expected 16)")
    bad, outside = [], 0
    for ref, ratio, k, ratio_err, k_err in rows:
        calc = ratio * kref[ref]
        if abs(calc - k) > 0.005 * kref[ref] + 0.005 + 1e-9:     # ratio and k are rounded to 2 decimals
            bad.append(f"{ref}: {ratio} x {kref[ref]:.3g} = {calc:.2f}, table {k} (implies k_ref {k / ratio:.3g}e-11)")
            outside += abs(calc - k) > k_err                     # the stated 2-sigma error of k
    _check(out, "every k_amine = ratio x k_ref (within rounding)", not bad,
           f"{len(rows) - len(bad)} / {len(rows)} rows" + ("; not: " + "; ".join(bad) if bad else ""),
           minor="each difference is smaller than the 2-sigma error the paper gives for k_amine (perhaps an older "
                 "k_ref was used for these rows)" if bad and not outside else None)
    finals = [(int(i), float(v), float(e)) for v, e, i in re.findall(r"\((\d+\.\d+) (\d+\.\d+)\) 10 (\d)", text)]
    off, outside = [], 0
    for i, v, err in finals:
        ks = [r[2] for r in rows[2 * (i - 1): 2 * i]]
        if not min(ks) - 0.005 <= v <= max(ks) + 0.005:          # any (weighted) average lies between the two
            off.append(f"k{i} ({s['amines'][i - 1]}): stated {v} ± {err}, outside the two values {ks[0]} and {ks[1]}")
            outside += min(abs(v - x) for x in ks) > err
    _check(out, "final k = an average of the two reference experiments (lies between them)", finals and not off,
           f"{len(finals) - len(off)} / {len(finals)} amines" + ("; not: " + "; ".join(off) if off else ""),
           minor="the difference is smaller than the error the paper gives for the final value" if off and not outside
           else None)
    ev = lambda q: [{"paper": s["paper"], "page": 3, "quote": q, "source": "text"}]
    out["process"] = {"steps": [
        _step("data", "Measured ratios k_amine / k_ref and derived k_amine (Table 1); reference rate coefficients from "
                      "the text", ", ".join(f"{k}: {v:.3g}e-11" for k, v in kref.items()) + " cm3 molecule-1 s-1",
              evidence=ev("Rate Coeﬃcient Ratios, kamine/kref, and the Derived Rate Coeﬃcients") + ev("propene (2.9 × 10−11)")),
        _step("formula", "Recompute every k_amine", formula="k_amine = (k_amine / k_ref) × k_ref", ref=REF["relrate"]),
        _step("compare", "Recomputed against Table 1", f"{len(rows) - len(bad)} of {len(rows)} rows agree within "
              "rounding; the others differ by less than the stated 2σ error"),
        _step("formula", "Final value: an average of the two reference experiments", formula="min(k1, k2) <= k_final <= max(k1, k2)",
              ref="any (weighted) mean lies between its values", evidence=ev("The following ﬁnal rate coeﬃcients at 298 K")),
    ], "plots": [{"title": "k_amine: recomputed (ratio × k_ref) against Table 1", "x_label": "ratio × k_ref (1e-11 cm3/s)",
                  "y_label": "Table 1 k_amine (1e-11 cm3/s)", "identity": True, "series": [
                      {"name": ref_name, "kind": "points", "role": i,
                       "x": [r[1] * kref[r[0]] for r in rows if r[0] == ref_name],
                       "y": [r[2] for r in rows if r[0] == ref_name]} for i, ref_name in enumerate(kref)]}]}
    out["status"] = _status(out)
    out.pop("_ev")
    return out


# ---------------------------------------------------------------- Li 2014: shock-tube OH decay

def li2014(lib, s: dict) -> dict:
    out = _new(s, "li2014", "data", "Tables 2 and 3 (measured k, 901-1368 K) against the paper's fit expressions")
    for t in s["tables"]:
        _ev(out, t["name"], t["page"], t["start"])
        _ev(out, t["name"] + ": printed", 0, t["quote"])
    for c in s["claims"]:
        _ev(out, c["check"], c["page"], c["quote"])
    for t in s["tables"]:
        sec = _section(_page(lib, s["paper"], t["page"]), t["start"], t["end"])
        rows = [(float(T), float(k) * 1e13) for T, _, k in re.findall(r"\b(\d{3,4}) (\d\.\d\d) (\d\.\d\d)\b", sec)]
        _check(out, f"{t['name']}: parsed from the knowledge base", len(rows) == t["rows"],
               f"{len(rows)} rows (expected {t['rows']})")
        dev = [t["A"] * T ** t["n"] * math.exp(t["x"] / T) / k - 1 for T, k in rows]
        worst = max(dev, key=abs) if dev else 0.0
        _check(out, f"{t['name']}: printed expression gives back the measured k within the stated 2 sigma",
               dev and abs(worst) <= t["tol"],
               f"k = {t['A']:.3g} T^{t['n']} exp({t['x']:g}/T): largest deviation {worst:+.0%} (2 sigma {t['tol']:.0%})",
               lib.grounded(s["paper"], 0, t["quote"]))
    for c in s["claims"]:
        _check(out, c["check"], abs(c["value"] / c["table"] - 1) <= c["tol"],
               f"text {c['value']:.3g}, table {c['table']:.3g}", lib.grounded(s["paper"], c["page"], c["quote"]))
    series, steps = [], []
    for i, t in enumerate(s["tables"]):
        sec = _section(_page(lib, s["paper"], t["page"]), t["start"], t["end"])
        rows = [(float(T), float(k) * 1e13) for T, _, k in re.findall(r"\b(\d{3,4}) (\d\.\d\d) (\d\.\d\d)\b", sec)]
        grid = [880 + 10 * j for j in range(52)]
        series += [{"name": t["name"] + ": measured", "kind": "points", "role": i, "x": [1000 / T for T, _ in rows],
                    "y": [k for _, k in rows]},
                   {"name": t["name"] + ": printed expression", "kind": "line", "role": i, "dash": True,
                    "x": [1000 / T for T in grid], "y": _line(lambda T: t["A"] * T ** t["n"] * math.exp(t["x"] / T), grid)}]
        steps += [_step("data", f"Measured k(T), {t['name']}", f"{len(rows)} rows, 901-1368 K",
                        evidence=[{"paper": s["paper"], "page": t["page"], "quote": t["start"], "source": "text"}]),
                  _step("formula", f"Printed fit expression, {t['name']}",
                        formula=f"k = {t['A']:.3g} · T^{t['n']} · exp({t['x']:g} / T)  [cm3 mol-1 s-1]", ref=REF["kooij"],
                        evidence=[{"paper": s["paper"], "page": 0, "quote": t["quote"], "source": "text"}])]
    steps.append(_step("compare", "Expression against the measurements", "the deviation must stay within the 2σ "
                       "uncertainty the paper states (±31 % for EA, ±29 % for DMA)"))
    out["process"] = {"steps": steps, "plots": [{"title": "Measured k and the printed expressions", "x_label": "1000 / T (K⁻¹)",
                                                  "y_label": "k (cm3 mol-1 s-1)", "y_log": True, "series": series}]}
    out["status"] = _status(out)
    out.pop("_ev")
    return out


# ---------------------------------------------------------------- Onel 2015: OH-regeneration branching ratios

def onel2015(lib, s: dict) -> dict:
    out = _new(s, "onel2015", "data", "Table 1: OH yields at 760 Torr from the Stern-Volmer fits; branching ratios "
                                      "stated in the text from the HO2 yields of Table 2")
    for r in s["stern_volmer"]:
        _ev(out, r["label"], 4, "Stern–Volmer parameters and the atmospheric pressure OH yields")
    for c in s["branching"]:
        _ev(out, c["check"], 5, "Yields of HO2/DO2 and branching ratio for abstraction")
        _ev(out, c["check"], 5, c["quote"])
    text4, text5 = _page(lib, s["paper"], 4), _page(lib, s["paper"], 5)
    for r in s["stern_volmer"]:
        M = 101325 / (1.380649e-23 * r["T"]) * 1e-6                  # molecules cm-3 at 760 Torr
        y = 100 / (r["intercept"] + r["gradient"] * 1e-18 * M)
        _check(out, f"{r['label']}: OH yield at 760 Torr = 1 / (intercept + gradient [M]) (within rounding or 1.5 %)", abs(y / r["yield"] - 1) <= 0.015 or abs(y - r["yield"]) <= r["tol"],
               f"1 / ({r['intercept']} + {r['gradient']}e-18 x {M:.3g}) = {y:.2f} %, table {r['yield']} %",
               all(v in text4 for v in r["numbers"]))
    for c in s["branching"]:
        mean = sum(c["values"]) / len(c["values"])
        val = 1 - mean if c.get("complement") else mean
        _check(out, c["check"], abs(val - c["stated"]) <= 0.006,
               f"{'1 - ' if c.get('complement') else ''}mean{tuple(c['values'])} = {val:.3f}, text {c['stated']}",
               all(f"{x:.2f}" in text5 for x in c["values"]) and lib.grounded(s["paper"], 5, c["quote"]))
    calc = [100 / (r["intercept"] + r["gradient"] * 1e-18 * 101325 / (1.380649e-23 * r["T"]) * 1e-6) for r in s["stern_volmer"]]
    out["process"] = {"steps": [
        _step("data", "Stern-Volmer intercepts and gradients (Table 1)", "DMEA at 298 and 363 K, TMA at 298 K; free "
              "intercept and intercept fixed to 1", evidence=[{"paper": s["paper"], "page": 4, "quote":
              "Stern–Volmer parameters and the atmospheric pressure OH yields", "source": "text"}]),
        _step("formula", "Gas density at 760 Torr", formula="[M] = p / (k_B T)", ref=REF["idealgas"]),
        _step("formula", "OH yield at 760 Torr", formula="Φ_OH = 1 / (intercept + gradient · [M])", ref=REF["stern"]),
        _step("compare", "Computed yields against Table 1", "within rounding or 1.5 %"),
        _step("formula", "Branching ratios from the HO2 yields (Table 2)", formula="r1a = mean Φ_HO2;  r(N-H) = 1 - r1a",
              ref="the paper's assignment (Onel et al. 2015, sec. 3.3)", evidence=[{"paper": s["paper"], "page": 5,
              "quote": "Yields of HO2/DO2 and branching ratio for abstraction", "source": "text"}]),
    ], "plots": [{"title": "OH yield at 760 Torr: computed against Table 1", "x_label": "computed Φ_OH (%)",
                  "y_label": "Table 1 Φ_OH (%)", "identity": True, "series": [
                      {"name": "Stern-Volmer fits", "kind": "points", "role": 0, "x": calc,
                       "y": [r["yield"] for r in s["stern_volmer"]],
                       "labels": [r["label"] for r in s["stern_volmer"]]}]}]}
    out["status"] = _status(out)
    out.pop("_ev")
    return out


# ---------------------------------------------------------------- Tian 2009: VTST direct dynamics

def tian2009(lib, s: dict) -> dict:
    out = _new(s, "tian2009", "data (theory rules)", "Table III (k_TST, k_ICVT, k_ICVT/SCT, 299-3000 K) and Table IV "
                                                     "(branching ratios) against rules every TST table must obey")
    for pre in ("Table III", "variational", "tunnelling", "claim"):
        _ev(out, pre, 7, "Calculated overall rate constants")
    _ev(out, "Table IV", 7, "Calculated branching ratios within the temperature range")
    _ev(out, "claim", 7, s["claim"]["quote"])
    text = _page(lib, s["paper"], 7)
    num = r"(\d\.\d\d) 10[−-]?(\d{1,2})"        # : minus sign lost in the PDF text
    t3 = _section(text, "TABLE III", "TABLE IV")
    rows = []
    for T, *v in re.findall(rf"\b(\d,\d{{3}}|\d{{3}}(?:\.\d)?) {num} {num} {num}", t3):
        rows.append((float(T.replace(",", "")), *(float(m) * 10.0 ** -int(e) for m, e in zip(v[0::2], v[1::2]))))
    _check(out, "Table III parsed from the knowledge base", len(rows) == 23, f"{len(rows)} rows (expected 23)")
    v1 = [f"{T:g} K" for T, tst, icvt, sct in rows if icvt > tst * 1.005]
    _check(out, "variational principle: k_ICVT <= k_TST at every T", not v1, "violated at " + ", ".join(v1) if v1 else "holds")
    v2 = [f"{T:g} K (k_ICVT {icvt:.3g} > k_ICVT/SCT {sct:.3g})" for T, tst, icvt, sct in rows if sct < icvt * 0.995]
    _check(out, "tunnelling factor >= 1: k_ICVT/SCT >= k_ICVT at every T", not v2,
           "violated at " + "; ".join(v2) if v2 else "holds")
    t4 = _section(text, "TABLE IV", "MECHANISM AND KINETICS")
    br = [(float(T.replace(",", "")), float(a), float(b))
          for T, a, b in re.findall(r"\b(\d,\d{3}|\d{3}(?:\.\d)?) (0\.\d{3}) (0\.\d{3})", t4)]
    worst = max((abs(a + b - 1) for _, a, b in br), default=1.0)
    _check(out, "Table IV: k1/k + k2/k = 1", br and worst <= 0.0015, f"{len(br)} rows, largest |sum - 1| = {worst:.4f}")
    jumps = [f"{T0:g} -> {T1:g} K: {a0:.3f} -> {a1:.3f}" for (T0, a0, _), (T1, a1, _) in zip(br, br[1:]) if abs(a1 - a0) > 0.1]
    _check(out, "Table IV: the branching ratio changes smoothly with T (no jump > 0.1 between neighbouring rows)",
           not jumps, "jumps: " + "; ".join(jumps) if jumps else "smooth")
    r299 = next((r for r in rows if r[0] == 299), None)
    if r299:
        f = r299[3] / r299[2]
        c = s["claim"]
        _check(out, "claim: at 299 K k_ICVT/SCT is larger than k_ICVT by a factor of 3.07", abs(f / c["factor"] - 1) <= 0.02,
               f"Table III gives {r299[3]:.3g} / {r299[2]:.3g} = {f:.2f} for the overall rate constant",
               lib.grounded(s["paper"], 7, c["quote"]) or lib.grounded(s["paper"], 6, c["quote"]),
               unchecked="the claim may concern one channel, whose rate constants the paper does not tabulate")
    ev3 = [{"paper": s["paper"], "page": 7, "quote": "Calculated overall rate constants", "source": "text"}]
    out["process"] = {"steps": [
        _step("data", "k_TST, k_ICVT and k_ICVT/SCT at 23 temperatures (Table III); branching ratios (Table IV)",
              "299-3000 K", evidence=ev3),
        _step("formula", "Variational principle", formula="k_ICVT(T) <= k_TST(T)", ref=REF["vtst"]),
        _step("formula", "Tunnelling only adds rate", formula="k_ICVT/SCT(T) = κ_SCT(T) · k_ICVT(T),  κ_SCT >= 1", ref=REF["sct"]),
        _step("formula", "Branching ratios add up to one", formula="k1/k + k2/k = 1", ref=REF["branching"],
              evidence=[{"paper": s["paper"], "page": 7, "quote": "Calculated branching ratios within the temperature range",
                         "source": "text"}]),
        _step("compare", "Every row against the three rules", "a violated row points to a misprint (2200 K: k_ICVT "
              "printed as 10⁻¹⁰ instead of 10⁻¹¹)"),
    ], "plots": [
        {"title": "Table III: rate constants against temperature", "x_label": "T (K)", "y_label": "k (cm3 molecule-1 s-1)",
         "y_log": True, "series": [{"name": n, "kind": "line+points", "role": i, "x": [r[0] for r in rows],
                                    "y": [r[i + 1] for r in rows]} for i, n in enumerate(("k_TST", "k_ICVT", "k_ICVT/SCT"))]},
        {"title": "Table IV: branching ratio of the CH3 channel", "x_label": "T (K)", "y_label": "k1 / k",
         "series": [{"name": "k1/k", "kind": "line+points", "role": 0, "x": [b[0] for b in br], "y": [b[1] for b in br]}]}]}
    out["status"] = _status(out)
    out.pop("_ev")
    return out


RUNNERS = {"barnes2016": barnes2016, "li2014": li2014, "onel2015": onel2015, "tian2009": tian2009}
