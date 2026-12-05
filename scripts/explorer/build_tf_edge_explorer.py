"""Build the interactive IFN-β TF/edge explorer (paper Fig. 4) as one self-contained HTML file.

Inputs (all in --inputs; the copies used for the paper are in paper_results/explorer and paper_results/deltaA):
  kang_f0_edgeonly_allcells_node_activity.json  node activity per cell type, CTRL vs IFN-β (scripts/node_activity_counterfactual.py)
  kang_f0_edgeonly_delta_A_edges.csv.gz          A and ΔA(c) per edge (written by kang_edge_run.py)
  kang_measured_tf_ctrl_vs_stim.json             measured mean TF activity per cell type and condition
  kang_f0_edgeonly_tf_readout.json               learned TF output scaling (w, b)
  kang_f0_edgeonly_dA_edge_knockout.json         optional: effect of zeroing single ΔA edges (scripts/dA_edge_knockout.py)

Usage:
  python scripts/explorer/build_tf_edge_explorer.py --inputs paper_results/explorer \
      --edges paper_results/deltaA/kang_f0_edgeonly_delta_A_edges.csv.gz --out ifnb_tf_edge_explorer.html
"""
import argparse, collections, csv, gzip, json, os

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--inputs', default='paper_results/explorer')
ap.add_argument('--edges', default='paper_results/deltaA/kang_f0_edgeonly_delta_A_edges.csv.gz')
ap.add_argument('--template', default=os.path.join(here, 'tf_edge_explorer_template.html'))
ap.add_argument('--out', default='ifnb_tf_edge_explorer.html')
a = ap.parse_args()
p = lambda f: os.path.join(a.inputs, f)

na = json.load(open(p('kang_f0_edgeonly_allcells_node_activity.json')))
nodes = na['nodes']; idx = {n: i for i, n in enumerate(nodes)}; cts = na['cell_types']
key = collections.OrderedDict()
for r in csv.DictReader(gzip.open(a.edges, 'rt')):
    k = (r['source'], r['target'])
    key.setdefault(k, {'A': float(r['A']), 'dA': {}})['dA'][r['cell_type']] = float(r['delta_A'])
ks = [k for k in key if k[0] in idx and k[1] in idx]
E = {'src': [idx[s] for s, t in ks], 'tgt': [idx[t] for s, t in ks], 'A': [round(key[k]['A'], 5) for k in ks],
     'dA': {c: [round(key[k]['dA'].get(c, 0.0), 5) for k in ks] for c in cts}}
D = {'ligand': na['ligand'], 'cell_types': cts, 'n_cells': na['n_cells'], 'nodes': nodes, 'tfs': [idx[t] for t in na['tfs']],
     'h_ctrl': na['h_ctrl'], 'h_stim': na['h_stim'], 'edges': E}
M = json.load(open(p('kang_measured_tf_ctrl_vs_stim.json')))
tfn = [nodes[i] for i in D['tfs']]
D['meas'] = {c: {'n_ctrl': v['n_ctrl'], 'n_stim': v['n_stim'], 'ctrl': [v['ctrl'].get(t) for t in tfn],
                 'stim': [v['stim'].get(t) for t in tfn]} for c, v in M['by_ct'].items()}
RO = json.load(open(p('kang_f0_edgeonly_tf_readout.json')))
D['tf_w'] = [RO['w'].get(t) for t in tfn]; D['tf_b'] = [RO['b'].get(t) for t in tfn]
D['ko'] = json.load(open(p('kang_f0_edgeonly_dA_edge_knockout.json'))) if os.path.exists(p('kang_f0_edgeonly_dA_edge_knockout.json')) else {}
s = json.dumps(D, separators=(',', ':'))
open(a.out, 'w').write(open(a.template).read().replace('__DATA__', s))
print('cell types', cts, 'edges', len(ks), 'MB', round(len(s) / 1e6, 2), '->', a.out)
