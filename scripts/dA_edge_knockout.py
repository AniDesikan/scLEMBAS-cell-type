"""Explorer input: for each cell type, zero its largest-|ΔA| edges one at a time and record the change in
predicted TF activity on that cell type's training cells, without and with the ligand.

Writes <out>_dA_edge_knockout.json.
Usage: CUDA_VISIBLE_DEVICES= python scripts/dA_edge_knockout.py --config <run yaml> --weights <model.pt> --out <prefix> [--nbatches 6]
"""
import argparse, functools, os, sys, yaml
ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--weights', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--nbatches', type=int, default=6); ap.add_argument('--variant', default=None)
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
for k in ('sclembas_path', 'kang_notebook_dir', 'notebook_dir'):
    if cfg.get(k): cfg[k] = os.path.expanduser(cfg[k])
nb = cfg.get('notebook_dir') or cfg.get('kang_notebook_dir')
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(repo, 'src')); sys.path.insert(1, cfg['sclembas_path']); sys.path.insert(1, nb); sys.path.insert(1, os.path.dirname(nb))
import numpy as np, pandas as pd, torch
is_kang = 'Kang' in os.path.basename(nb)
U = __import__('Kang_utils' if is_kang else 'McCauley_utils')
from sclembas_celltype import SignalingModelDeltaA, TrainSCDeltaA, context_disabled
variant = a.variant or cfg['variant']
U.SignalingModel = functools.partial(SignalingModelDeltaA, cell_type_key=U.cat_col, delta_A_lambda_L1=float(cfg.get('lambda_L1', 0)),
    use_delta_A=(variant not in ('scLEMBAS', 'no_context')), use_cat_bias=(variant not in ('edge_only', 'no_context')), context_type='delta_A')
U.TrainSC = TrainSCDeltaA
mod, trainer = U.initialize_mod_and_trainer(fold=int(cfg['fold']), adversarial_penalty=True, randomize=False, seed=int(cfg['seed']))
sd = torch.load(a.weights, map_location='cpu', weights_only=False); sd = sd if isinstance(sd, dict) else sd.state_dict()
missing, unexpected = mod.load_state_dict(sd, strict=False)
print('missing keys:', [k for k in missing][:5], 'unexpected:', [k for k in unexpected][:5])
mod.eval(); sn = mod.signaling_network
if hasattr(sn, 'steady_state_impl'): sn.steady_state_impl = 'dense_per_type'
ligs = list(mod.X_in.columns)
ct_map = sn.cat_mapper[U.cat_col]; ct_names = {v: k for k, v in ct_map.items()}
ct_col = [i for i, g in sn._cat_group_idx.items() if g == U.cat_col][0] if isinstance(sn._cat_group_idx, dict) else list(sn._cat_group_idx).index(U.cat_col)
tf_names = list(U.tf_adata.var_names)

# Per-edge dA knockout: for each cell type, take its largest-|dA| edges, set that one dA to 0, and measure the
# change in predicted TF activity (output layer) on that cell type training cells, with no ligand and with the ligand.
import json
TOPK, CUT, MAXC = 12, 0.02, 400
labels = sorted(mod.node_idx_map, key=mod.node_idx_map.get)
dA = sn.delta_A
src = sn.edge_source.cpu().numpy(); tgt = sn.edge_target.cpu().numpy()
cells = {}
with torch.no_grad():
    for b, (X_in_, y_out_, cov_, expr_) in enumerate(trainer.train_dataloader):
        ct = np.array([ct_names[int(i)] for i in cov_[:, ct_col]])
        for c in np.unique(ct):
            m = torch.tensor(ct == c)
            cur = cells.setdefault(c, [[], []])
            if sum(len(x) for x in cur[0]) < MAXC: cur[0].append(cov_[m]); cur[1].append(expr_[m])
def pred(cov, ex, lig):
    X = torch.zeros(len(cov), len(ligs)); X[:, 0] = lig
    Y = sn.forward(X_full=mod.input_layer(X), covariates_idx=cov, expr=ex)[0]
    return mod.output_layer(Y).mean(0).numpy()
out = {}
with torch.no_grad():
    for c, (covs, exs) in sorted(cells.items()):
        cov = torch.cat(covs)[:MAXC]; ex = torch.cat(exs)[:MAXC]; ci = ct_map[c]
        base = {l: pred(cov, ex, l) for l in (0.0, 1.0)}
        d = dA[ci].detach().numpy().copy(); order = np.argsort(-np.abs(d))
        pick = [int(e) for e in order[:TOPK]] + [int(e) for e in order[TOPK:] if abs(d[e]) >= CUT]
        rows = []
        for e in pick:
            keep = dA.data[ci, e].item(); dA.data[ci, e] = 0.0
            eff = {l: base[l] - pred(cov, ex, l) for l in (0.0, 1.0)}
            dA.data[ci, e] = keep
            imp = np.where(np.abs(eff[0.0]) >= np.abs(eff[1.0]), eff[0.0], eff[1.0])
            top = np.argsort(-np.abs(imp))[:10]
            rows.append({"source": labels[src[e]], "target": labels[tgt[e]], "dA": float(d[e]),
                         "tfs": [[tf_names[i], float(round(eff[0.0][i], 4)), float(round(eff[1.0][i], 4))] for i in top if abs(imp[i]) >= 0.01]})
        out[c] = {"n_cells": int(len(cov)), "edges": rows}
        print(c, len(cov), [(r["source"] + ">" + r["target"], round(r["dA"], 3), [t[0] for t in r["tfs"][:3]]) for r in rows[:4]], flush=True)
json.dump(out, open(a.out + "_dA_edge_knockout.json", "w"))
