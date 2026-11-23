"""RDF (Turtle) export of a project's knowledge graph.

Entities and their relations use the program's own vocabulary (kg:). Papers, their structure, citations and
mentions use the SPAR ontologies (http://www.sparontologies.net):
  FaBiO  the type of each paper (fabio:JournalArticle, fabio:Preprint, ...); the PDF the program read is its
         fabio:DigitalManifestation (frbr:embodiment) with the version it is (prism:versionIdentifier, e.g. arXiv v3)
  DoCO   the PDF contains (po:contains) its sections with their titles, the paragraphs and sentences that the
         program located things in, and figure / table boxes with their captions (structure.py)
  DEO    each section also has its rhetorical role (deo:Introduction, deo:Methods, deo:Results, ...)
  MiTO   every sentence that mentions an entity: a mito:Mention with the sentence as mentioning entity, the entity
         as mentioned entity and mito:explicit (the sentence names it) or mito:implicit; plus <paper> mito:mentions
  CiTO   <citing paper> cito:cites <cited work>, plus the citation types the LLM found (cito:usesMethodIn ...)
  C4O    per citation a biro:BibliographicReference with c4o:hasInTextCitationFrequency and c4o:InTextReferencePointer
         nodes whose c4o:hasContext is the citing sentence (in its paragraph and section, if found); the global
         citation count of a paper as a c4o:GlobalCitationCount
Chemistry (ontology_map.py): species nodes are also OntoSpecies:Species, level-of-theory method nodes also
OntoCompChem:LevelOfTheory (The World Avatar ontologies)
"""
import json
import urllib.parse

import citations
import kb
import ontology_map

PREFIXES = """@prefix kg: <https://paperkg.local/schema#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix prism: <http://prismstandard.org/namespaces/basic/2.0/> .
@prefix frbr: <http://purl.org/vocab/frbr/core#> .
@prefix fabio: <http://purl.org/spar/fabio/> .
@prefix cito: <http://purl.org/spar/cito/> .
@prefix c4o: <http://purl.org/spar/c4o/> .
@prefix biro: <http://purl.org/spar/biro/> .
@prefix doco: <http://purl.org/spar/doco/> .
@prefix deo: <http://purl.org/spar/deo/> .
@prefix po: <http://www.essepuntato.it/2008/12/pattern#> .
@prefix mito: <http://purl.org/spar/mito/> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
"""
BOX = {"figure": "doco:FigureBox", "table": "doco:TableBox", "scheme": "doco:FigureBox"}
LABEL = {"figure": "doco:FigureLabel", "table": "doco:TableLabel", "scheme": "doco:FigureLabel"}
ENTITY_FABIO = {"dataset": "fabio:Dataset"}  # entity types that are bibliographic things themselves


def _lit(text) -> str:
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ") + '"'


def _int(n) -> str:
    return f'"{int(n)}"^^xsd:nonNegativeInteger'


class _Doc:
    """DoCO parts of one paper's PDF, written once each: sections (with their parents), paragraphs, sentences."""

    def __init__(self, out, pdf, struct):
        self.out, self.pdf, self.struct = out, pdf, struct
        self.done = set()

    def _once(self, key, triples):
        if key not in self.done:
            self.done.add(key)
            self.out.append(triples)

    def section(self, n):
        sec = self.struct["sections"][n]
        node = f"<{self.pdf}/section/{n}>"
        if (node,) not in self.done:
            kinds = [r for r in sec["roles"] if r.startswith("doco:")] or ["doco:Section"]
            kinds += [r for r in sec["roles"] if r.startswith("deo:")]  # DEO rhetorical role
            parent = self.section(sec["parent"]) if sec.get("parent") is not None else f"<{self.pdf}>"
            title = (sec["number"] + " " + sec["title"]).strip()
            self._once((node,), f"{node} a {', '.join(kinds)} ;\n    po:containsAsHeader [ a doco:SectionTitle ; "
                                f"c4o:hasContent {_lit(title)} ] .\n{parent} po:contains {node} .")
        return node

    def sentence(self, pos, text, page):
        """IRI of the sentence at pos (structure.position), with its paragraph, caption or figure around it."""
        if not pos:
            return None
        sec = self.section(pos["section"]) if pos.get("section") is not None else f"<{self.pdf}>"
        if pos["kind"] in ("caption", "figure-text") and pos.get("figure"):
            fig = next((f for f in self.struct["figures"] if f["label"] == pos["figure"]), {"kind": "figure"})
            box = f"<{self.pdf}/{urllib.parse.quote(pos['figure'], safe='')}>"
            self._once((box,), f"{box} a {BOX[fig['kind']]} ;\n    po:contains [ a {LABEL[fig['kind']]} ; "
                               f"c4o:hasContent {_lit(pos['figure'])} ] .\n{sec} po:contains {box} .")
            if pos["kind"] == "figure-text":  # text inside the figure (axis labels, legends)
                container = box
            else:
                container = f"{box[:-1]}/caption/{pos['paragraph']}>"
                self._once((container,), f"{container} a deo:Caption .\n{box} po:contains {container} .")
        else:
            container = f"<{self.pdf}/section/{pos['section']}/paragraph/{pos['paragraph']}>"
            self._once((container,), f"{container} a doco:Paragraph ; kg:number {pos['paragraph']} .\n"
                                     f"{sec} po:contains {container} .")
        n = pos.get("sentence") or 0
        node = f"{container[:-1]}/sentence/{n}>"
        self._once((node,), f"{node} a doco:Sentence ; c4o:hasContent {_lit(text)} ; kg:page {int(page) + 1}"
                            + (f" ; kg:number {n}" if n else "") + f" .\n{container} po:contains {node} .")
        return node


def export_turtle(project: str) -> str:
    graph = kb.get_graph()
    base = f"urn:paperkg:{urllib.parse.quote(project, safe='')}:"
    q = lambda text: urllib.parse.quote(text, safe="")
    iri = lambda nid: f"<{base}{q(nid)}>"
    with kb._connect() as conn:
        papers = {r["id"]: r for r in conn.execute(
            "SELECT id, citation_count, citation_source, added_at, file_hash, metadata_json FROM papers")}
        mentions = conn.execute("SELECT rowid, ref, paper_id, quote, loc_json FROM mentions").fetchall()
    kinds = {n["id"]: n["type"] for n in graph["nodes"]}
    notes = {n["id"]: n.get("ref_notes") for n in graph["nodes"] if n.get("ref_notes")}
    out = [PREFIXES + ontology_map.PREFIXES]
    sources = set()

    # Entities; papers with their FaBiO type and global citation count (C4O)
    for n in graph["nodes"]:
        types = [f"kg:{n['type'].capitalize()}"] + ([ENTITY_FABIO[n["type"]]] if n["type"] in ENTITY_FABIO else [])
        types += ontology_map.extra_types(n)   # OntoSpecies / OntoCompChem types for species and levels of theory
        row = papers.get(n["id"])
        meta = json.loads(row["metadata_json"]) if row else {}
        if meta.get("fabio_type"):
            types.append(f"fabio:{meta['fabio_type']}")
        elif n["type"] == "paper" and "10.48550/arxiv" in (n.get("doi") or "").lower():
            types.append("fabio:Preprint")
        lines = [f"{iri(n['id'])} a {', '.join(types)} ;", f"    rdfs:label {_lit(n['label'])}"]
        if n.get("description"):
            lines.append(f"    dcterms:description {_lit(n['description'])}")
        if n.get("doi"):
            lines.append(f"    prism:doi {_lit(n['doi'])}")
        b = n.get("background") or {}
        if b.get("iri"):  # background class from the project's questions (background.py)
            lines.append(f"    skos:{'exactMatch' if b['relation'] == 'same' else 'broadMatch'} <{b['iri']}>")
        if row and row["citation_count"] is not None:
            count = ["a c4o:GlobalCitationCount", f"c4o:hasGlobalCountValue {_int(row['citation_count'])}"]
            if row["added_at"]:  # looked up when the paper was added
                count.append(f"c4o:hasGlobalCountDate {_lit(row['added_at'][:10])}^^xsd:date")
            if row["citation_source"]:
                sources.add(row["citation_source"])
                count.append(f"c4o:hasGlobalCountSource <{base}source:{q(row['citation_source'])}>")
            lines.append("    c4o:hasGlobalCitationFrequency [ " + " ; ".join(count) + " ]")
        elif n.get("ref_citation_count") is not None:
            lines.append(f"    c4o:hasGlobalCitationFrequency [ a c4o:GlobalCitationCount ; "
                         f"c4o:hasGlobalCountValue {_int(n['ref_citation_count'])} ]")
        if row:  # the PDF read by the program: a digital manifestation of this version of the paper
            lines.append(f"    frbr:embodiment <{base}pdf:{row['file_hash']}>")
        out.append(" ;\n".join(lines) + " .")
    for s in sorted(sources):
        out.append(f"<{base}source:{q(s)}> a c4o:BibliographicInformationSource ; rdfs:label {_lit(s)} .")

    # Each PDF and its structure (DoCO / DEO): sections always, paragraphs and sentences where something was located
    docs = {}
    for pid, row in papers.items():
        meta = json.loads(row["metadata_json"])
        version = meta.get("version") or {}
        pdf = f"{base}pdf:{row['file_hash']}"
        out.append(f"<{pdf}> a fabio:DigitalManifestation ; dcterms:format \"application/pdf\""
                   + (f" ;\n    rdfs:label {_lit(version['label'])}" if version.get("label") else "")
                   + (f" ;\n    prism:versionIdentifier {_lit(version['identifier'])}" if version.get("identifier") else "")
                   + " .")
        struct = kb.get_structure(pid)
        if struct:
            docs[pid] = _Doc(out, pdf, struct)
            for sec in struct["sections"]:
                docs[pid].section(sec["n"])

    # Mentions (MiTO): the sentence, at its position in the paper, mentions the entity
    for m in mentions:
        loc = json.loads(m["loc_json"])
        doc = docs.get(m["paper_id"])
        if "|" in m["ref"] or m["ref"] not in kinds or not doc:
            continue
        sentence = doc.sentence(loc.get("pos"), m["quote"], loc.get("page", 0))
        if not sentence:
            continue
        node = f"<{base}mention:{m['rowid']}>"
        out.append(f"{node} a mito:Mention ; mito:hasMentioningEntity {sentence} ;\n"
                   f"    mito:hasMentionedEntity {iri(m['ref'])} ; mito:hasMentionType mito:{loc.get('mito', 'explicit')} .")
        out.append(f"{iri(m['paper_id'])} mito:mentions {iri(m['ref'])} .")

    # Relations; citations with CiTO types and C4O counts / citing sentences
    for e in graph["edges"]:
        if e["relation"] != "cites":
            out.append(f"{iri(e['source'])} kg:{e['relation']} {iri(e['target'])} .")
            continue
        out.append(f"{iri(e['source'])} cito:cites {iri(e['target'])} .")
        for t in e.get("cito") or []:
            if t in citations.CITO:
                out.append(f"{iri(e['source'])} cito:{t} {iri(e['target'])} .")
        note = (notes.get(e["target"]) or {}).get(e["source"])
        if not note or note.get("in_text") is None:
            continue
        ref = f"<{base}{q(e['source'])}/ref/{q(e['target'])}>"
        out.append(f"{ref} a biro:BibliographicReference ;\n    dcterms:isPartOf {iri(e['source'])} ;\n"
                   f"    biro:references {iri(e['target'])} ;\n"
                   f"    c4o:hasInTextCitationFrequency {_int(note['in_text'])} .")
        doc = docs.get(e["source"])
        for k, c in enumerate(note.get("contexts") or [], 1):
            pointer = f"<{base}{q(e['source'])}/ref/{q(e['target'])}/pointer/{k}>"
            sentence = doc.sentence(c.get("pos"), c["text"], c["page"] - 1) if doc else None
            if not sentence:
                sentence = f"<{base}{q(e['source'])}/ref/{q(e['target'])}/context/{k}>"
                out.append(f"{sentence} a doco:Sentence ; c4o:hasContent {_lit(c['text'])} ; kg:page {int(c['page'])} .")
            out.append(f"{pointer} a c4o:InTextReferencePointer ; c4o:denotes {ref} ; c4o:hasContext {sentence} .")
            if c.get("cito"):  # citation statement: what this sentence does with the cited work (and which finding)
                stmt = f"<{base}{q(e['source'])}/ref/{q(e['target'])}/citation/{k}>"
                types = " , ".join(f"cito:{t}" for t in c["cito"] if t in citations.CITO)
                out.append(f"{stmt} a cito:Citation ; cito:hasCitingEntity {iri(e['source'])} ;\n"
                           f"    cito:hasCitedEntity {iri(e['target'])} ; cito:hasCitationCharacterization {types} ;\n"
                           f"    c4o:hasContext {sentence} .")
                if c.get("claim"):
                    claim = f"<{base}{q(e['target'])}/claim/{c['claim']['n']}>"
                    out.append(f"{claim} a kg:Claim ; c4o:hasContent {_lit(c['claim']['text'])} ; "
                               f"dcterms:isPartOf {iri(e['target'])} .")
                    out.append(f"{stmt} kg:aboutClaim {claim} .")
    # Research questions of the project (question.py): I-ADOPT variables, RO relation, concepts linked to ontologies
    import question
    for qid, template in question.all_saved():
        try:
            ttl = question.to_graph(template, question.iri(qid, project)).serialize(format="turtle")
        except Exception:
            continue
        out.insert(1, "\n".join(line for line in ttl.splitlines() if line.startswith("@prefix")))
        out.append("\n".join(line for line in ttl.splitlines() if not line.startswith("@prefix")))
    return "\n".join(out) + "\n"
