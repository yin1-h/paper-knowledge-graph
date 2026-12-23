"""templates: every rule that turns the canonical AST (specs/*.json) into code, per target language. generate.py does
nothing but look a node up here and fill the placeholders; it adds no code of its own except indentation and the
comment lines. So this table IS the deterministic mapping: to check it by hand, read this file
(or run  python generate.py --rules  for the same table as text).

Rule kinds (target "python"):
  import       one line per runtime module used                     IMPORT
  literal      how a literal value is written                       LITERAL (one rule)
  op           one line per library operation                       OPS[op]  ({param} placeholders = the op's
                                                                     parameters; data items become their names)
  assign       how outputs are bound to the call                    ASSIGN_0 / ASSIGN_1 / ASSIGN_N
  for_each     loop over a mapping, collect per key                 FOR_EACH
  if           two-way branch on a boolean data item                IF
  repeat_until loop with state, stop on a boolean, fail closed      REPEAT_UNTIL
A placeholder {BODY}, {THEN}, {ELSE} is a nested list of nodes, emitted with the same rules one indent deeper.
Names that the templates introduce themselves start with _ (spec names may not), so they never clash.
"""
INDENT = "    "

PYTHON = {
    "header": ["{imports}", ""],         # {imports}: one IMPORT line per runtime module the spec's operations use
    "IMPORT": "import {module}",
    "LITERAL": "repr() of the value with every dict's keys sorted (generate.lit)",
    "ASSIGN_0": "{call}",
    "ASSIGN_1": "{out0} = {call}",
    "ASSIGN_N": "{outs} = {call}",
    "OPS": {
        "read_xyz_dir": "oprt.read_xyz_dir({directory})",
        "write_orca_inputs": "oprt.write_inputs({structures}, {keywords}, {workdir}, {blocks_for})",
        "run_orca": "oprt.run_orca({inputs}, {orca}, {parallel}, {reuse_dirs})",
        "count_values": "oprt.count_values({mapping})",
        "orca_final_energy": "oprt.orca_final_energy({outputs})",
        "read_din": "oprt.read_din({path})",
        "stoich_energy": "oprt.stoich_energy({entries}, {energies}, {factor})",
        "split_by_suffix": "oprt.split_by_suffix({rows}, {suffixes})",
        "pick": "oprt.pick({d}, {key})",
        "mad": "oprt.mad({rows})",
        "compare_published": "oprt.compare_published({rows}, {csv_path}, {key_column}, {value_column}, {key_index})",
        "show": "oprt.show({label}, {value})",
        "read_csv_rows": "oprt.read_csv_rows({path}, {key_column})",
        "field": "oprt.field({row}, {name})",
        "to_number": "oprt.to_number({text})",
        "equals": "oprt.equals({a}, {b})",
        "less_equal": "oprt.less_equal({a}, {b})",
        "constant": "oprt.constant({value})",
        "count_true": "oprt.count_true({mapping})",
        "compare_with_column": "oprt.compare_with_column({computed}, {rows}, {name})",
        "halve": "oprt.halve({x})",
        "read_json": "oprt.read_json({path})",
        "write_json": "oprt.write_json({record}, {path})",
        "read_json_files": "oprt.read_json_files({paths})",
        "write_json_files": "oprt.write_json_files({records}, {pattern})",
        "set_field": "oprt.set_field({record}, {name}, {item})",
        "set_value": "oprt.set_field({record}, {name}, {item})",
        "merge_records": "oprt.merge_records({a}, {b})",
        "join_lists": "oprt.join_lists({a}, {b})",
        "is_present": "oprt.is_present({x})",
        "same": "oprt.same({a}, {b})",
        "copy_file": "oprt.copy_file({source}, {target})",
        "reactant_graph": "oprt_chem.reactant_graph({smiles})",
        "edit_bonds": "oprt_chem.edit_bonds({bonds}, {broken}, {formed})",
        "find_bonds": "oprt_chem.find_bonds({geometry}, {radii}, {scale})",
        "embed_molecules": "oprt_chem.embed_molecules({smiles}, {seed})",
        "molecule_structures": "oprt_chem.molecule_structures({smiles}, {seed})",
        "place_fragments": "oprt_chem.place_fragments({molecules}, {formed}, {distance})",
        "write_xyz": "oprt_chem.write_xyz({geometry}, {path})",
        "read_xyz": "oprt_chem.read_xyz({path})",
        "distances_set": "oprt_chem.distances_set({pairs}, {distance})",
        "distances_now": "oprt_chem.distances_now({geometry}, {pairs}, {stretch})",
        "distances_covalent": "oprt_chem.distances_covalent({geometry}, {pairs}, {radii}, {stretch})",
        "round_distances": "oprt_chem.round_distances({constraints}, {digits})",
        "xtb_opt": "oprt_chem.xtb_opt({start}, {workdir}, {name}, {constraints}, {force_constant}, "
                   "{method}, {unpaired}, {etemp}, {iterations}, {timeout})",
        "xtb_path": "oprt_chem.xtb_path({reactant}, {product}, {workdir}, {settings}, {method}, {unpaired}, "
                    "{etemp}, {iterations}, {timeout})",
        "write_cty_config": "oprt_chem.write_cty_config({geometry}, {workdir}, {active_atoms}, {reactants}, "
                            "{products}, {charge}, {multiplicity}, {method}, {software}, {executable}, "
                            "{resources}, {ts_options}, {irc_options}, {minimum_options}, {check_options})",
        "run_cty": "oprt_chem.run_cty({config}, {submit_script}, {drive_script})",
        "cty_outcome": "oprt_chem.cty_outcome({result_file})",
        "cty_ts_energies": "oprt_chem.cty_ts_energies({config})",
        "orca_thermo": "oprt_chem.orca_thermo({output})",
        "barrier_heights": "oprt_chem.barrier_heights({ts}, {references}, {factor})",
    },
    # control nodes: lines; {BODY}/{THEN}/{ELSE} stand alone on a line and are replaced by the nested nodes
    "FOR_EACH": ["{collect_init}",
                 "for {key}, {item} in sorted({over}.items()):",
                 "{BODY}",
                 "{collect_set}"],
    "FOR_EACH_collect_init": "{outer} = {{}}",
    "FOR_EACH_collect_set": INDENT + "{outer}[{key}] = {inner}",
    "IF": ["if {cond}:",
           "{THEN}",
           "else:",
           "{ELSE}"],
    "REPEAT_UNTIL": ["{state_init}",
                     "for _iteration in range({max_iter}):",
                     "{BODY}",
                     "{state_next}",
                     INDENT + "if {until}:",
                     INDENT + INDENT + "break",
                     "else:",
                     INDENT + "raise RuntimeError('repeat_until {id}: {until} not reached in {max_iter} iterations')"],
    "REPEAT_UNTIL_state_init": "{name} = {init}",
    "REPEAT_UNTIL_state_next": INDENT + "{name} = {next}",
}

TARGETS = {"python": PYTHON}


def count_rules(t=PYTHON) -> dict:
    return {"import": 1, "literal": 1, "assign": 3, "op": len(t["OPS"]), "control": 3,
            "control_parts": sum(1 for k in t if k.startswith(("FOR_EACH_", "REPEAT_UNTIL_")))}
