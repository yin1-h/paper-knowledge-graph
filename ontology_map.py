"""Map the program's graph and generated reactions to the ontologies of The World Avatar (Cambridge CARES):
OntoKin (reaction mechanisms), OntoSpecies (species) and OntoCompChem (quantum-chemistry calculations).

IRIs checked against the OWL files of github.com/TheWorldAvatar/ontology (2026-11-23):
  OntoKin       http://www.theworldavatar.com/ontology/ontokin/OntoKin.owl#
  OntoSpecies   http://www.theworldavatar.com/ontology/ontospecies/OntoSpecies.owl#   (Species is a subclass of OntoKin:Species)
  OntoCompChem  http://theworldavatar.com/ontology/ontocompchem/ontocompchem.owl#     (no "www.")
  reactant / product links come from OntoCAPE: .../ontocape/material/substance/reaction_mechanism.owl#hasReactant
OntoKin:hasPreExponentialFactor and hasTemperatureExponent were read from a summary of the (long) OWL file, not
verbatim; hasActivationEnergy and hasActivationEnergyUnits were verified verbatim.

Graph export (rdf.py): deterministic rules add a second type to some nodes:
  material / concept node whose label is one chemical formula (OH, HO2, CH3NH2)  -> OntoSpecies:Species
  method node whose label is an electronic-structure level of theory (M06-2X/6-31G(2df,p), CCSD(T), B3LYP)
                                                                                  -> OntoCompChem:LevelOfTheory
Generated reactions (examples/verify_reactions.py) are written as OntoKin:GasPhaseReaction with OntoSpecies species,
and printed Arrhenius expressions of reproduced papers as OntoKin:ArrheniusCoefficient.
"""
import re

ONTOKIN = "http://www.theworldavatar.com/ontology/ontokin/OntoKin.owl#"
ONTOSPECIES = "http://www.theworldavatar.com/ontology/ontospecies/OntoSpecies.owl#"
ONTOCOMPCHEM = "http://theworldavatar.com/ontology/ontocompchem/ontocompchem.owl#"
ONTOCAPE_RM = "http://www.theworldavatar.com/ontology/ontocape/material/substance/reaction_mechanism.owl#"
PREFIXES = (f"@prefix ontokin: <{ONTOKIN}> .\n@prefix ontospecies: <{ONTOSPECIES}> .\n"
            f"@prefix ontocompchem: <{ONTOCOMPCHEM}> .\n@prefix ontocape_rm: <{ONTOCAPE_RM}> .\n")

ELEMENT = r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Fe|Cu|Zn|Br|Pt|C|H|N|O|F|P|S|K|I)"
SPECIES = re.compile(rf"^(?:{ELEMENT}\d*){{2,}}[•·]?$|^{ELEMENT}\d+$")
# electronic-structure methods and basis sets: a label made of these (with / and parentheses) is a level of theory
QC_METHOD = re.compile(r"\b(?:CCSD\(T\)(?:-F12a?)?|CCSD|MP2|MP4|CBS-QB3|G3X?-?K?|G4|CASPT2|CASSCF|DLPNO-CCSD\(T\)|"
                       r"B3LYP|M06-2X|M06|M08-HX|MN15|wB97X-D|ωB97X-D|BH&HLYP|PBE0?|TPSS|BP86|HF|DFT)\b", re.I)
BASIS = re.compile(r"\b(?:\d-\d+\+*G\S*|(?:aug-)?cc-pV[DTQ5]Z(?:-F12)?|def2-\w+|VDZ-F12|aVTZ|aVDZ|6-31G\S*)", re.I)


def is_species(label: str) -> bool:
    return bool(SPECIES.match(re.sub(r"[\s•·]", "", label or "")))      # radical dots: CH3N•H


def is_level_of_theory(label: str) -> bool:
    """A method label that is (mostly) a method / basis-set string, e.g. 'M06-2X/6-31G(2df,p)' or 'CCSD(T)'."""
    s = (label or "").strip()
    if not QC_METHOD.search(s):
        return False
    rest = BASIS.sub("", QC_METHOD.sub("", s))
    return len(re.sub(r"[\s/(),.+*-]|calculations?|level|theory|energies|single-point|electronic structure", "", rest,
                      flags=re.I)) <= 4


def extra_types(node: dict) -> list:
    """Additional rdf:types (prefixed names) for a graph node in the Turtle export."""
    t, label = node.get("type"), node.get("label", "")
    out = []
    if t in ("material", "concept") and is_species(label):
        out.append("ontospecies:Species")
    if t == "method" and is_level_of_theory(label):
        out.append("ontocompchem:LevelOfTheory")
    return out


# ---------------------------------------------------------------- generated reactions and Arrhenius coefficients

def _lit(x) -> str:
    return '"' + str(x).replace("\\", "\\\\").replace('"', '\\"') + '"'


def reactions_turtle(runs: dict, arrhenius: list) -> str:
    """runs: {label: amine_oh_graph output}; arrhenius: [{id, label, A, A_units, n, Ea, Ea_units, source}]."""
    base = "urn:paperkg:reactions:"
    out = [PREFIXES, "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
           "@prefix dcterms: <http://purl.org/dc/terms/> .", ""]
    species = {}

    def sp(m):
        key = (m["smiles"], m["multiplicity"])
        if key not in species:
            iri = f"<{base}species/{len(species)}>"
            species[key] = iri
            out.append(f"{iri} a ontospecies:Species ; rdfs:label {_lit(m['smiles'])} ; ontospecies:SMILES {_lit(m['smiles'])} ;"
                       f"\n    ontospecies:charge {m['charge']} ; ontospecies:spinMultiplicity {m['multiplicity']} .")
        return species[key]

    for label, d in runs.items():
        mech = f"<{base}{label}>"
        out.append(f"{mech} a ontokin:ReactionMechanism ; rdfs:label {_lit(d.get('query', label))} .")
        for i, r in enumerate(d.get("reactions", [])):
            rx = f"<{base}{label}/r{i}>"
            lines = [f"{rx} a ontokin:GasPhaseReaction ; rdfs:label {_lit(r['site']['kind'] + ' by ' + r['rule'])}",
                     f"    dcterms:isPartOf {mech}"]
            lines += [f"    ontocape_rm:hasReactant {sp(m)}" for m in r["reactants"]]
            lines += [f"    ontocape_rm:hasProduct {sp(m)}" for m in r["products"]]
            out.append(" ;\n".join(lines) + " .")
    for a in arrhenius:
        node = f"<{base}arrhenius/{a['id']}>"
        out.append(f"{node} a ontokin:ArrheniusCoefficient ; rdfs:label {_lit(a['label'])} ;\n"
                   f"    ontokin:hasPreExponentialFactor {_lit(a['A'])} ; ontokin:hasPreExponentialFactorUnits {_lit(a['A_units'])} ;\n"
                   f"    ontokin:hasTemperatureExponent {_lit(a['n'])} ;\n"
                   f"    ontokin:hasActivationEnergy {_lit(a['Ea'])} ; ontokin:hasActivationEnergyUnits {_lit(a['Ea_units'])} ;\n"
                   f"    dcterms:source {_lit(a['source'])} .")
    return "\n".join(out) + "\n"
