"""OH rate constants at 298 K from the structure-activity relationship (SAR) of Atkinson (1987), for saturated
amines, alcohols, ethers, hydrazines, nitrosamines and nitramines, site by site.

    k(CH3-X)      = k_prim F(X)
    k(X-CH2-Y)    = k_sec  F(X) F(Y)
    k(X-CH(Y)-Z)  = k_tert F(X) F(Y) F(Z)
    k(-OH)        = k_OH                          H abstraction from O-H
    k(N group)    = k_-NH2, k_>NH, k_>N-           OH interaction with the N atom (0 for >NNO, >NNO2)

Atkinson, R. Int. J. Chem. Kinet. 19 (1987) 799-828. Parameters from p. 802 (k_prim, k_sec, k_tert, F(-CH2-)),
p. 803 (k_OH), Table I (F(-OH), F(-O-)) and Table VI (amines). The SAR is valid only for the groups listed here;
anything else (double bonds, aromatics, carbonyls, halogens, S) raises NotCovered instead of guessing.

  python sar_oh.py "NCCO"        site-resolved estimate for one SMILES
"""
import sys

from rdkit import Chem

PARAMS = {                       # 298 K; k in cm3 molecule-1 s-1
    "k_prim": 1.44e-13,
    "k_sec": 8.38e-13,
    "k_tert": 1.83e-12,
    "k_OH": 3.6e-14,
    "F_CH3": 1.00,
    "F_CH2_CH_C": 1.29,          # F(-CH2-) = F(>CH-) = F(>C<)
    "F_OH": 3.4,
    "F_O_ether": 6.1,
    "F_N": 10.0,                 # F(-NH2) = F(-NH-) = F(-N<) = F(-NNO) = F(-NNO2)
    "k_NH2": 2.0e-11,
    "k_NH": 6.0e-11,
    "k_N": 6.0e-11,
    "k_NNO": 0.0,                # >NNO and >NNO2: assumed 0 (Table VI, footnote d)
}


class NotCovered(ValueError):
    """The molecule has a group the SAR parameters here do not cover."""


def _nitro_or_nitroso(atom) -> bool:
    """N of an N=O or N(+)(=O)O(-) group."""
    return atom.GetSymbol() == "N" and any(
        b.GetOtherAtom(atom).GetSymbol() == "O" and b.GetBondType() == Chem.BondType.DOUBLE for b in atom.GetBonds())


def _factor(nbr, p) -> float:
    """Substituent factor F(X) of the group that starts at atom `nbr`."""
    sym, nh = nbr.GetSymbol(), nbr.GetTotalNumHs()
    if sym == "C":
        if nbr.GetIsAromatic() or any(b.GetBondType() != Chem.BondType.SINGLE for b in nbr.GetBonds()):
            raise NotCovered("unsaturated carbon substituent")
        return p["F_CH3"] if nh == 3 else p["F_CH2_CH_C"]
    if sym == "O":
        if any(b.GetBondType() != Chem.BondType.SINGLE for b in nbr.GetBonds()):
            raise NotCovered("carbonyl substituent")
        return p["F_OH"] if nh == 1 else p["F_O_ether"]
    if sym == "N":
        if _nitro_or_nitroso(nbr):
            raise NotCovered("C-NO or C-NO2 substituent")
        return p["F_N"]
    raise NotCovered(f"substituent {sym}")


def sites(smiles: str, p: dict = PARAMS) -> list[dict]:
    """One entry per heavy atom that reacts: atom index, element, group and its k at 298 K."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    out = []
    for a in mol.GetAtoms():
        sym, nh = a.GetSymbol(), a.GetTotalNumHs()
        heavy = [b.GetOtherAtom(a) for b in a.GetBonds()]
        if sym == "C":
            if a.GetIsAromatic() or any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds()):
                raise NotCovered("unsaturated carbon")
            if nh == 0:
                continue
            if nh == 4:
                raise NotCovered("methane")
            base = {3: "k_prim", 2: "k_sec", 1: "k_tert"}[nh]
            k = p[base]
            for n in heavy:
                k *= _factor(n, p)
            out.append({"atom": a.GetIdx(), "element": "C", "group": {3: "-CH3", 2: "-CH2-", 1: ">CH-"}[nh], "k": k})
        elif sym == "O":
            if any(b.GetBondType() != Chem.BondType.SINGLE for b in a.GetBonds()) or a.GetFormalCharge():
                continue                                  # O of N=O / NO2: no H, no reaction
            if nh == 1:
                out.append({"atom": a.GetIdx(), "element": "O", "group": "-OH", "k": p["k_OH"]})
        elif sym == "N":
            if _nitro_or_nitroso(a):
                continue
            if nh == 3:
                raise NotCovered("ammonia")
            if any(_nitro_or_nitroso(n) for n in heavy):
                out.append({"atom": a.GetIdx(), "element": "N", "group": ">NNO / >NNO2", "k": p["k_NNO"]})
            else:
                key, group = {2: ("k_NH2", "-NH2"), 1: ("k_NH", ">NH"), 0: ("k_N", ">N-")}[nh]
                out.append({"atom": a.GetIdx(), "element": "N", "group": group, "k": p[key]})
        else:
            raise NotCovered(f"element {sym}")
    return out


def k_total(smiles: str, p: dict = PARAMS) -> float:
    return sum(s["k"] for s in sites(smiles, p))


if __name__ == "__main__":
    smi = sys.argv[1] if len(sys.argv) > 1 else "NCCO"
    ss = sites(smi)
    tot = sum(s["k"] for s in ss)
    print(f"{smi}: k(298 K) = {tot:.3g} cm3 molecule-1 s-1")
    for s in ss:
        print(f"  atom {s['atom']:2} {s['group']:14} k = {s['k']:.3g}  ({s['k'] / tot:.1%})")
