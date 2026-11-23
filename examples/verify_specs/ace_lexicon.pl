% User lexicon for APE (Attempto Parsing Engine): the domain words of the controlled sentences in cnl_check.py.
% Multi-word terms are written with hyphens (alpha-carbon), as ACE requires.

% oxidants and amines are proper names
pn_sg('OH', 'OH', neutr).
pn_sg('HO2', 'HO2', neutr).
pn_sg('Cl', 'Cl', neutr).
pn_sg('NO3', 'NO3', neutr).
pn_sg('O3', 'O3', neutr).
pn_sg('MEA', 'MEA', neutr).
pn_sg('MMEA', 'MMEA', neutr).
pn_sg('DMEA', 'DMEA', neutr).
pn_sg('AMP', 'AMP', neutr).
pn_sg('PZ', 'PZ', neutr).
pn_sg('monoethanolamine', 'MEA', neutr).
pn_sg('ethanolamine', 'MEA', neutr).
pn_sg('piperazine', 'PZ', neutr).

% sites and quantities
noun_sg('hydrogen-atom', 'hydrogen-atom', neutr).
noun_pl('hydrogen-atoms', 'hydrogen-atom', neutr).
noun_sg('amino-group', 'amino-group', neutr).
noun_sg('alpha-carbon', 'alpha-carbon', neutr).
noun_sg('beta-carbon', 'beta-carbon', neutr).
noun_sg('hydroxyl-group', 'hydroxyl-group', neutr).
noun_sg(abstraction, abstraction, neutr).
noun_sg('branching-ratio', 'branching-ratio', neutr).
noun_sg('rate-coefficient', 'rate-coefficient', neutr).
noun_sg(pathway, pathway, neutr).

% verbs
tv_finsg(abstracts, abstract).
tv_infpl(abstract, abstract).

% adjectives
adj_itr(dominant, dominant).
adj_itr(minor, minor).
