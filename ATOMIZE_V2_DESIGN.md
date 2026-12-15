# Atomization v2: sentence → controlled English → predicate frame → checked function call

Status: design (2026-12-14). Not implemented. Every step names the paper it rests on (project "KG to code methods"
unless stated otherwise; page numbers of the PDFs in that project folder).

## Why

v1 (`atoms.py`) gives the evidence sentences of a method step to one LLM request, which returns atoms with a
one-line Python sketch. Whether a sentence is one operation, what its inputs and outputs are, and which function
performs it are all decided inside that request. A1–A5 (`atomcheck.py`) check the result afterwards (numbers and
names in the cited sentences, NLI entailment, LLM review). Nothing in between can be inspected.

v2 splits this into layers that each can be checked on their own, and the atom keeps every layer:
original sentence → controlled-English sentences → predicate frame → function call.

## Pipeline

### S0 Evidence sentences (unchanged)
`steptrace.py` finds the sentences of a step in the paper and in cited works (up to two hops). v2 starts from the
same evidence; only what happens to it changes.

### S1 Rewrite each sentence into Attempto Controlled English (ACE)
- An LLM paraphrases one evidence sentence into one or more ACE sentences: one clause each, active voice, explicit
  subject, verb, object, then prepositional phrases for instruments, conditions and quantities.
- Basis: Shin et al. 2021 paraphrase natural utterances into a controlled, English-like sublanguage and constrain
  the paraphrase with a grammar, then map the canonical sentence mechanically to a meaning representation (p. 1
  abstract, p. 2 Fig. 1, p. 9 conclusion). ACE is "a precisely defined subset of English that can automatically and
  unambiguously be translated into first-order logic" (Fuchs, Kaljurand & Kuhn 2008, p. 1); survey of such
  languages: Kuhn 2013.
- Check (deterministic): the Attempto Parsing Engine (APE) must parse every rewritten sentence into a Discourse
  Representation Structure (DRS) (Fuchs et al. 2008, p. 1–2). A sentence APE rejects is rewritten again or, after
  N tries, the atom is marked "not controlled" (red). The KG already runs APE for the controlled-language facts of
  the generated reactions (Checks tab), so the tool chain exists.
- Check (deterministic, as A1/A2 today): every name and number in the ACE sentences must occur in the original
  sentence; anything new is an addition and is listed as "inferred".

### S2 Predicate frame from the DRS
- From each DRS take the events: predicate (verb) and its arguments: agent (subject), patient (object), and the
  prepositional arguments (instrument, quantity, condition, time).
- Basis: this is the predicate-argument structure of semantic role labelling, "who did what to whom"
  (He et al. 2017, p. 1; PropBank-style, p. 3, p. 8); AMR represents a sentence as a rooted graph built on PropBank
  frames (Banarescu et al. 2013, p. 1–2); wet-lab protocols are annotated as action predicates with their arguments,
  from which an action graph follows directly (Kulkarni et al. 2018, p. 1–2, Fig. 3).
- Open IE (OpenIE6, Kolluru et al. 2020) would give (subject; relation; object) tuples instead; the DRS route is
  preferred because APE is deterministic and its output can be checked, while Open IE is a trained model.

### S3 Does one function summarize it? (decision rule, deterministic)
- One event in the DRS = one atom candidate. A sentence with several events gives several atoms, in sentence order;
  a sentence with no action event (it reports a result or describes a state) gives no atom.
- Basis: Kulkarni et al. 2018 separate imperative statements that describe an action from sentences that describe
  the result of a previous action (p. 2); Vaucher et al. 2020 convert each procedure sentence into a sequence of
  actions, one or more per sentence (p. 1).
- Data items: an argument that is the patient/result of one event and an argument of a later event (same
  discourse referent in the DRS, or the same noun phrase) becomes one data item; that links the atoms into the
  hypergraph that v1 already draws.

### S4 Action vocabulary = signature library of the original software
- Each approach gets a library of typed function signatures: the functions of the software the paper used (e.g.
  RMG-Py 4.0.0: `KineticsFamily.generate_reactions`, `CoreEdgeReactionModel.apply_kinetics_to_reaction`, ...;
  xtb / CREST command-line options; LAMMPS commands), each with the source file:line, plus a small set of generic
  operations (arithmetic, select, filter, sort).
- Basis: Vaucher et al. 2020 define a fixed set of synthesis actions "with predefined properties" and translate text
  into them (p. 1, Table 1 p. 3); Mehr et al. 2020 (Science) translate procedures into a hardware-independent
  executable language (XDL) with SynthReader (p. 4–5). Here the executable language is the original software's API,
  so a mapped atom calls exactly what the authors ran.

### S5 Map the frame to one call with grammar-constrained decoding
- The LLM writes `outputs = function(arguments)`; decoding is restricted by a grammar built from the signature
  library of S4, so only existing functions with arguments of the right type can come out.
- Basis: input-dependent grammars for grammar-constrained decoding (Geng et al. 2023); PICARD rejects tokens that
  cannot lead to a valid program, incrementally during decoding (Scholak et al. 2021); Synchromesh adds semantic
  constraints (types, scopes) to syntactic ones (Poesia et al. 2022).
- Where the API is not reachable with constrained decoding (a hosted model without logit access), the same grammar
  is checked after generation and the call is regenerated on failure (PICARD's check, applied to whole outputs).
- A frame that no signature fits is not forced into one: the atom stays "unmapped" (red) and names the missing
  function, so the gap is visible (as "inferred" is in v1).

### S6 Implicit details
- Parameters the sentence does not give are filled from the original software's defaults, cited by file:line
  (as in `benchmark/approaches/rmg.py`), never invented; a default without a source is marked red.
- Basis: SynthReader adds implicit process information and concrete reagent locations after the actions are
  extracted (Mehr et al. 2020, p. 5).

### S7 Typed execution graph
- The atoms with their data items form a typed execution graph; a data item must have one type along all its
  uses, or the graph is rejected.
- Basis: El Agente Gráfico uses typed execution graphs to enforce admissible scientific state and lets coding
  agents author them (Bai et al. 2026, p. 1–2).

### S8 Evaluation
- Gold set: atoms mapped by hand to the original software, starting with RMG-Py (Gao 2016, 11 atoms →
  `benchmark/approaches/rmg.py`, verified by an identical Chemkin output against plain RMG).
- Metric as in Vaucher et al. 2020: share of sentences whose action sequence matches the gold one exactly and at
  ≥ 90 % (p. 1: 60.8 % exact, 71.3 % ≥ 90 % on their test set).

## Stored atom (v2 fields added to v1)

```json
{"id": "s4a3", "action": "...", "basis": "described | inferred | unmapped",
 "evidence": ["E3"],
 "ace": ["The reactor integrates the concentrations."],
 "drs": "...APE output...",
 "frame": {"predicate": "integrate", "agent": "reactor", "patient": "concentrations", "args": {"until": "flux > eps*Rchar"}},
 "call": {"function": "ReactionSystem.simulate", "source": "rmgpy/solver/base.pyx", "inputs": [...], "outputs": [...]},
 "defaults": [{"name": "atol", "value": 1e-16, "source": "input file / file:line"}]}
```

The KG atom view shows the four layers under each atom: sentence → ACE → frame → call, with the code
(`codelinks.py`) below.

## Open decisions
- LLM for S1 and S5: many short requests (one per sentence) suit a cheaper model; the user asked for cheaper,
  more frequent calls for LLM approaches.
- APE: run locally (SWI-Prolog + APE) or through the Attempto web service; the KG's current call path is reused.
- Signature libraries: one per approach, built from the installed software (RMG-Py on Corinth, xtb/CREST,
  LAMMPS, ChemTraYzer 3).
