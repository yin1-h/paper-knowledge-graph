"""Minimal typed execution graph for amine + OH reactions (idea from El Agente Grafico, Bai et al. 2026).

Nodes:
  EnumerateSites    code: find every H atom OH can abstract (N-H, C-H, O-H), grouping symmetry-equivalent atoms
  BuildProducts     code: build amine + OH -> radical + H2O for each site; each reaction is checked for atom
                    balance, charge and spin before it is accepted
  LiteratureFilter  decision point: passages about the amine + OH from a KG generator knowledge base (local
                    retrieval, no LLM), then ONE LLM call (ANSWER_MODEL from .env, not the Sol quota) judges each
                    candidate keep / drop / uncertain with cited passages and may propose reported channels.
                    The answer is validated (every candidate judged once, cited passages exist, proposed
                    reactions balanced); one correction round, then the graph stops instead of guessing.

The graph contract follows the paper:
  - the return type of a node's run() lists the only nodes that may come next (checked before the run starts)
  - data passed between nodes are Pydantic models, validated when they are created
  - the state keeps a one-line summary per step (working memory) and an audit trail of every transition
Later nodes (literature filter with an LLM, follow-up oxidation, TSInvestigation) plug in the same way.

Usage:
  python amine_oh_graph.py                      MEA (ethanolamine), project "Amine OH reactions"
  python amine_oh_graph.py "CC(C)(N)CO" AMP     any amine SMILES and a label
  python amine_oh_graph.py --no-llm             show the passages found, without the LLM call
  python amine_oh_graph.py --no-literature      only the two code nodes
  python amine_oh_graph.py --kb <path>          another knowledge_base.db (e.g. a copy)
  python amine_oh_graph.py --show-validation    show a wrong reaction being rejected
"""
import json
import sys
import types
import typing
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, get_type_hints

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------- typed data

class Molecule(BaseModel):
    smiles: str
    charge: int = 0
    multiplicity: int = Field(1, ge=1)

    @field_validator("smiles")
    @classmethod
    def parsable(cls, v):
        if Chem.MolFromSmiles(v) is None:
            raise ValueError(f"RDKit cannot parse SMILES {v!r}")
        return v

    @model_validator(mode="after")
    def charge_and_spin_match_structure(self):
        mol = Chem.MolFromSmiles(self.smiles)
        charge = sum(a.GetFormalCharge() for a in mol.GetAtoms())
        unpaired = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
        if charge != self.charge:
            raise ValueError(f"{self.smiles}: charge {self.charge} given, structure has {charge}")
        if self.multiplicity - 1 > unpaired or (self.multiplicity - 1 - unpaired) % 2:
            raise ValueError(f"{self.smiles}: multiplicity {self.multiplicity} impossible with {unpaired} unpaired electrons")
        return self


def atom_counts(m: Molecule) -> Counter:
    return Counter(a.GetSymbol() for a in Chem.AddHs(Chem.MolFromSmiles(m.smiles)).GetAtoms())


class Site(BaseModel):
    atom_index: int                 # one representative heavy atom of the amine
    equivalent_atoms: list[int]     # symmetry-equivalent heavy atoms
    element: str
    kind: str                       # e.g. "alpha C-H (next to N)"
    n_h: int = Field(ge=1)          # abstractable H atoms on all equivalent atoms (reaction path degeneracy)


class Reaction(BaseModel):
    reactants: list[Molecule]
    products: list[Molecule]
    site: Site
    rule: str
    basis: str = "generated"        # "generated" by a code rule, "literature" when proposed from passages
    literature: dict | None = None  # verdict, branching ratio and evidence from LiteratureFilter

    @model_validator(mode="after")
    def conserved(self):
        left, right = Counter(), Counter()
        for m in self.reactants:
            left += atom_counts(m)
        for m in self.products:
            right += atom_counts(m)
        if left != right:
            raise ValueError(f"atoms not balanced: {dict(left)} -> {dict(right)}")
        if sum(m.charge for m in self.reactants) != sum(m.charge for m in self.products):
            raise ValueError("charge not conserved")
        # spin: the number of unpaired electrons may only change by pairing (an even number)
        s_left = sum(m.multiplicity - 1 for m in self.reactants)
        s_right = sum(m.multiplicity - 1 for m in self.products)
        if (s_left - s_right) % 2:
            raise ValueError(f"spin not conserved: {s_left} -> {s_right} unpaired electrons")
        return self


# ---------------------------------------------------------------- graph machinery

@dataclass
class State:
    query: str
    amine: Molecule
    oxidant: Molecule
    sites: list[Site] = field(default_factory=list)
    reactions: list[Reaction] = field(default_factory=list)
    names: str = ""                 # how papers call the amine, for the literature search
    literature: bool = True         # run LiteratureFilter after BuildProducts
    use_llm: bool = True
    llm_task: str = "answer"        # which .env model judges the passages (task of extractor.TASK_MODELS)
    passages: list[dict] = field(default_factory=list)
    workflow_summary: list[str] = field(default_factory=list)   # working memory: one line per step
    history: list[dict] = field(default_factory=list)           # audit trail of transitions


@dataclass
class End:
    reason: str


class Node:
    def run(self, state: State):
        raise NotImplementedError

    @classmethod
    def successors(cls) -> set:
        """The admissible next nodes, read from the return type hint of run()."""
        hint = get_type_hints(cls.run).get("return")
        if hint is None:
            raise TypeError(f"{cls.__name__}.run() has no return type: its next nodes are undefined")
        args = typing.get_args(hint) if typing.get_origin(hint) in (Union, types.UnionType) else (hint,)
        return set(args)


class Graph:
    def __init__(self, nodes: list):
        self.nodes = set(nodes)
        for n in nodes:                                   # topology is checked before anything runs
            for s in n.successors():
                if s is not End and s not in self.nodes:
                    raise TypeError(f"{n.__name__} may go to {s.__name__}, which is not in the graph")

    def run(self, start: Node, state: State) -> End:
        node = start
        while not isinstance(node, End):
            nxt = node.run(state)
            if type(nxt) not in type(node).successors():
                raise RuntimeError(f"{type(node).__name__} returned {type(nxt).__name__}, not an admissible next node")
            state.history.append({"from": type(node).__name__, "to": type(nxt).__name__,
                                  "reason": getattr(nxt, "reason", "")})
            node = nxt
        return node


# ---------------------------------------------------------------- nodes

def classify(atom) -> str:
    el = atom.GetSymbol()
    if el == "N":
        return "N-H (amino)"
    if el == "O":
        return "O-H (hydroxyl)"
    neighbours = {n.GetSymbol() for n in atom.GetNeighbors()}
    if "N" in neighbours and "O" in neighbours:
        return "C-H next to N and O"
    if "N" in neighbours:
        return "alpha C-H (next to N)"
    if "O" in neighbours:
        return "C-H next to OH"
    return "other C-H"


class EnumerateSites(Node):
    """Find the H atoms OH can abstract, one site per set of symmetry-equivalent heavy atoms."""

    def run(self, state: State) -> "BuildProducts | End":
        mol = Chem.MolFromSmiles(state.amine.smiles)
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
        groups = {}
        for atom in mol.GetAtoms():
            if atom.GetTotalNumHs() > 0:
                groups.setdefault(ranks[atom.GetIdx()], []).append(atom)
        for atoms in groups.values():
            a = atoms[0]
            state.sites.append(Site(atom_index=a.GetIdx(), equivalent_atoms=[x.GetIdx() for x in atoms],
                                    element=a.GetSymbol(), kind=classify(a),
                                    n_h=sum(x.GetTotalNumHs() for x in atoms)))
        state.workflow_summary.append(f"EnumerateSites: {len(state.sites)} distinct H-abstraction sites "
                                      f"({sum(s.n_h for s in state.sites)} H atoms)")
        if not state.sites:
            return End("the molecule has no abstractable H")
        return BuildProducts()


class BuildProducts(Node):
    """Build amine + OH -> radical + H2O for every site; each Reaction validates itself."""

    def run(self, state: State) -> "LiteratureFilter | End":
        for site in state.sites:
            mol = Chem.RWMol(Chem.AddHs(Chem.MolFromSmiles(state.amine.smiles)))
            heavy = mol.GetAtomWithIdx(site.atom_index)
            h = next(n for n in heavy.GetNeighbors() if n.GetSymbol() == "H")
            mol.RemoveAtom(h.GetIdx())
            heavy = mol.GetAtomWithIdx(site.atom_index)   # heavy atoms keep their indices (H atoms come last)
            heavy.SetNumRadicalElectrons(heavy.GetNumRadicalElectrons() + 1)
            heavy.SetNoImplicit(True)
            Chem.SanitizeMol(mol)
            radical = Molecule(smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)), multiplicity=2)
            state.reactions.append(Reaction(reactants=[state.amine, state.oxidant],
                                            products=[radical, Molecule(smiles="O")],
                                            site=site, rule="H-abstraction by OH"))
        state.workflow_summary.append(f"BuildProducts: {len(state.reactions)} reactions, all balanced in atoms, charge and spin")
        if not state.literature:
            return End("stopped after BuildProducts (--no-literature)")
        return LiteratureFilter()


# ---------------------------------------------------------------- literature filter (the LLM decision point)

class ChannelVerdict(BaseModel):
    channel: int                                        # number of the candidate in the prompt
    verdict: typing.Literal["keep", "drop", "uncertain"]
    branching_ratio: str                                # as stated in a passage, else ""
    passages: list[int]                                 # passage numbers that support the verdict
    reason: str


class ProposedChannel(BaseModel):
    products: list[str]                                 # product SMILES, radicals in brackets, e.g. N[CH]CO
    description: str
    passages: list[int]


class FilterOutput(BaseModel):
    channels: list[ChannelVerdict]
    proposed: list[ProposedChannel]                     # channels the passages report that the list lacks


FILTER_SYSTEM = """You check candidate elementary reactions against passages from research papers, using ONLY the passages.
For every candidate give a verdict:
- keep: a passage reports this channel as occurring, or gives it a branching ratio or rate above negligible
- drop: a passage states this channel is negligible or does not occur
- uncertain: the passages do not settle it
Cite the numbers of the passages your verdict rests on (keep and drop need at least one). Give a branching ratio only
when a passage states it, copied with its unit or as a percentage. Under "proposed", list only reactions of this
amine with OH that a passage explicitly describes and the candidate list lacks; write products as SMILES."""


def _load_kg(kb_path: str):
    """Import the KG generator (the folder above this script) and point it at one knowledge base, read only."""
    import os
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    os.chdir(root)                                      # .env, models and projects.json are found from here
    env = root / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
    import kb
    kb.DB_PATH = kb_path


def _check(out: FilterOutput, n_channels: int, n_passages: int, amine: Molecule) -> tuple[list[str], list[Reaction]]:
    """Rules the schema alone cannot express; the errors go back to the LLM once for correction."""
    errors, proposed = [], []
    seen = [c.channel for c in out.channels]
    if sorted(seen) != list(range(1, n_channels + 1)):
        errors.append(f"give exactly one verdict for each candidate 1..{n_channels}; you gave {seen}")
    for c in out.channels:
        bad = [p for p in c.passages if not 1 <= p <= n_passages]
        if bad:
            errors.append(f"candidate {c.channel}: passages {bad} do not exist (1..{n_passages})")
        if c.verdict != "uncertain" and not c.passages:
            errors.append(f"candidate {c.channel}: '{c.verdict}' needs at least one passage, else say 'uncertain'")
    for i, p in enumerate(out.proposed, 1):
        try:
            mols = [Molecule(smiles=s, multiplicity=1 + sum(a.GetNumRadicalElectrons()
                                                           for a in Chem.MolFromSmiles(s).GetAtoms()))
                    for s in p.products]
            proposed.append(Reaction(reactants=[amine, Molecule(smiles="[OH]", multiplicity=2)], products=mols,
                                     site=Site(atom_index=-1, equivalent_atoms=[], element="?",
                                               kind="from literature", n_h=1),
                                     rule="reported in literature", basis="literature",
                                     literature={"verdict": "proposed", "description": p.description,
                                                 "passages": p.passages}))
        except (ValidationError, AttributeError) as e:
            errors.append(f"proposed {i} ({p.products}): not a valid reaction of the amine with OH: "
                          f"{str(e).splitlines()[0][:200]}")
    return errors, proposed


class LiteratureFilter(Node):
    """Find passages about this amine + OH in the knowledge base (local, no LLM), then one LLM call judges every
    candidate channel against them. The answer is validated; one correction round, then stop rather than guess."""

    def run(self, state: State) -> "End":
        import graphrag
        found = {}
        for q in (f"{state.names} reaction with OH radicals rate coefficient",
                  f"{state.names} OH hydrogen abstraction site branching ratio",
                  f"{state.names} OH oxidation products amino radical"):
            for c in graphrag.retrieve(q, k_chunks=10)["chunks"]:
                pos = c.get("pos") or {}
                if "doco:Bibliography" in (pos.get("roles") or []):
                    continue                            # a reference list names the topic but reports nothing
                found.setdefault(c["id"], c)
        state.passages = [{"n": i + 1, "paper": c["title"], "page": c["page"] + 1,
                           "section": (c.get("pos") or {}).get("label", ""), "text": c["text"][:1200],
                           "best_sentence": c.get("focus", "")} for i, c in enumerate(list(found.values())[:12])]
        state.workflow_summary.append(f"LiteratureFilter: {len(state.passages)} passages found in the knowledge base")
        if not state.passages:
            return End("no passages about this amine and OH in the knowledge base")
        if not state.use_llm:
            return End("passages collected; judging skipped (--no-llm)")

        import extractor
        candidates = "\n".join(f"{i}. {r.site.kind}: {r.reactants[0].smiles} + OH -> {r.products[0].smiles} + H2O "
                               f"({r.site.n_h} equivalent H)" for i, r in enumerate(state.reactions, 1))
        passages = "\n\n".join(f"[{p['n']}] {p['paper']}, p. {p['page']}\n{p['text']}" for p in state.passages)
        messages = [{"role": "system", "content": FILTER_SYSTEM},
                    {"role": "user", "content": f"Amine: {state.names} ({state.amine.smiles})\n\n"
                                                f"Candidates:\n{candidates}\n\nPassages:\n{passages}"}]
        for attempt in (1, 2):
            text = extractor.complete(messages, state.llm_task, FilterOutput.model_json_schema(),
                                      timeout_s=180, reasoning="low", label="amine_oh_graph literature filter")
            try:
                out = FilterOutput.model_validate_json(text)
                errors, proposed = _check(out, len(state.reactions), len(state.passages), state.amine)
            except ValidationError as e:
                out, errors, proposed = None, [str(e)[:500]], []
            if not errors:
                break
            state.workflow_summary.append(f"LiteratureFilter: answer {attempt} rejected: {'; '.join(errors)[:300]}")
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Your answer breaks these rules, correct it:\n- " + "\n- ".join(errors)}]
        else:
            return End("the LLM answer stayed invalid after one correction; nothing was filtered (no guessing)")

        for c in out.channels:
            r = state.reactions[c.channel - 1]
            r.literature = {"verdict": c.verdict, "branching_ratio": c.branching_ratio, "reason": c.reason,
                            "evidence": [{k: state.passages[p - 1][k] for k in ("paper", "page", "best_sentence")}
                                         for p in c.passages]}
        state.reactions += proposed
        counts = Counter(c.verdict for c in out.channels)
        state.workflow_summary.append(f"LiteratureFilter: keep {counts['keep']}, drop {counts['drop']}, "
                                      f"uncertain {counts['uncertain']}, proposed {len(proposed)}")
        return End("candidates judged against the literature (next nodes, e.g. follow-up oxidation, are not built yet)")


# ---------------------------------------------------------------- main

def show_validation():
    print("A reaction that loses an H atom (forgot the H2O):")
    try:
        Reaction(reactants=[Molecule(smiles="NCCO"), Molecule(smiles="[OH]", multiplicity=2)],
                 products=[Molecule(smiles="N[CH]CO", multiplicity=2)],
                 site=Site(atom_index=1, equivalent_atoms=[1], element="C", kind="alpha C-H (next to N)", n_h=2),
                 rule="H-abstraction by OH")
    except ValidationError as e:
        print("  rejected:", e.errors()[0]["msg"])
    print("A radical written as a singlet:")
    try:
        Molecule(smiles="N[CH]CO", multiplicity=1)
    except ValidationError as e:
        print("  rejected:", e.errors()[0]["msg"])


KNOWN_NAMES = {"NCCO": "monoethanolamine (MEA, 2-aminoethanol)",
                "CC(C)(N)CO": "2-amino-2-methyl-1-propanol (AMP)",
                "C1CNCCN1": "piperazine (PZ)",
                "OCCNCCO": "diethanolamine (DEA)",
                "CN(CCO)CCO": "N-methyldiethanolamine (MDEA)"}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Typed execution graph: candidate amine + OH reactions")
    ap.add_argument("smiles", nargs="?", default="NCCO")
    ap.add_argument("label", nargs="?", default="")
    ap.add_argument("--names", default="", help="how papers call the amine, e.g. 'monoethanolamine (MEA)'")
    ap.add_argument("--project", default="Amine OH reactions", help="KG generator project to search")
    ap.add_argument("--kb", default="", help="path of a knowledge_base.db (overrides --project)")
    ap.add_argument("--no-literature", action="store_true", help="stop after BuildProducts")
    ap.add_argument("--no-llm", action="store_true", help="collect passages but do not call the LLM")
    ap.add_argument("--task", default="answer", help=".env model task for the judgement (answer = ANSWER_MODEL)")
    ap.add_argument("--show-validation", action="store_true", help="show a wrong reaction being rejected")
    a = ap.parse_args()
    if a.show_validation:
        show_validation()
        return
    label = a.label or {"NCCO": "MEA"}.get(a.smiles, "amine")
    names = a.names or KNOWN_NAMES.get(a.smiles, label)

    state = State(query=f"H-abstraction channels of {label} + OH", amine=Molecule(smiles=a.smiles),
                  oxidant=Molecule(smiles="[OH]", multiplicity=2), names=names,
                  use_llm=not a.no_llm, llm_task=a.task)
    state.literature = not a.no_literature
    graph = Graph([EnumerateSites, BuildProducts, LiteratureFilter])
    if state.literature:
        kb_path = a.kb
        if not kb_path:
            root = Path(__file__).resolve().parent.parent
            reg = json.loads((root / "projects.json").read_text(encoding="utf-8"))
            p = next((p for p in reg["projects"] if p["name"].lower() == a.project.lower()), None)
            if p is None:
                sys.exit(f"no project {a.project!r} in projects.json")
            kb_path = str(Path(p["folder"]) / ".paperkg" / "knowledge_base.db")
        _load_kg(kb_path)
    end = graph.run(EnumerateSites(), state)

    print(f"{label} ({a.smiles}) + OH\n")
    print(f"{'site':<24}{'H':>3}   {'product radical':<18}literature")
    for r in state.reactions:
        lit = r.literature or {}
        verdict = lit.get("verdict", "-")
        extra = f" {lit['branching_ratio']}" if lit.get("branching_ratio") else ""
        print(f"{r.site.kind:<24}{r.site.n_h:>3}   {r.products[0].smiles:<18}{verdict}{extra}")
        for ev in lit.get("evidence", [])[:2]:
            print(f"{'':>30}<- {ev['paper'][:60]}, p. {ev['page']}")
    if state.passages and not state.use_llm:
        print("\npassages found:")
        for p in state.passages:
            print(f"  [{p['n']}] {p['paper'][:70]}, p. {p['page']}")
            print(f"      {p['best_sentence'][:160]}")
    print("\nworking memory:")
    for line in state.workflow_summary:
        print("  " + line)
    print("transitions:")
    for t in state.history:
        print(f"  {t['from']} -> {t['to']}  {t['reason']}")

    out = Path(__file__).parent / "out" / f"{label}_oh_reactions.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"query": state.query, "end": end.reason,
                               "reactions": [r.model_dump() for r in state.reactions],
                               "passages": state.passages,
                               "workflow_summary": state.workflow_summary, "history": state.history},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
