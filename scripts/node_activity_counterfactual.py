"""Explorer input: steady-state node activity per cell type, each training cell run with and without the ligand.

Writes <out>_node_activity.json (nodes, TFs, cell types, mean activity without / with the ligand).
The explorer used --out .../kang_f0_edgeonly_allcells (all training cells).
Usage: CUDA_VISIBLE_DEVICES= python scripts/node_activity_counterfactual.py --config <run yaml> --weights <model.pt> --out <prefix>
"""
import argparse, functools, os, sys, yaml
ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--weights', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--nbatches', type=int, default=1000); ap.add_argument('--variant', default=None)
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

ALL = True  # use every training cell (control and stimulated), each run with ligand input 0 and 1
# Paired counterfactual: take each CONTROL training cell and run it twice, without and with the ligand input.
# Records mean steady-state node activity per cell type, plus edge weights W = A + dA(c).
labels = sorted(mod.node_idx_map, key=mod.node_idx_map.get)
stim_val = None
H0, H1, N = {}, {}, {}
with torch.no_grad():
    for b, (X_in_, y_out_, cov_, expr_) in enumerate(trainer.train_dataloader):
        if b >= a.nbatches: break
        Xn = X_in_.numpy()
        if stim_val is None and (np.abs(Xn).sum(1) > 0).any(): stim_val = float(np.abs(Xn).max())
        ctrl = np.ones(len(Xn), dtype=bool) if ALL else (np.abs(Xn).sum(1) == 0)
        if ctrl.sum() == 0: continue
        X0 = X_in_[ctrl]; cov = cov_[ctrl]; ex = expr_[ctrl]
        X0 = torch.zeros_like(X0); X1 = X0.clone(); X1[:, ligs.index(ligs[0])] = 1.0 if stim_val is None else stim_val
        Y0 = sn.forward(X_full=mod.input_layer(X0), covariates_idx=cov, expr=ex)[0].numpy()
        Y1 = sn.forward(X_full=mod.input_layer(X1), covariates_idx=cov, expr=ex)[0].numpy()
        ct = np.array([ct_names[int(i)] for i in cov[:, ct_col]])
        for c in np.unique(ct):
            m = ct == c
            H0[c] = H0.get(c, 0) + Y0[m].sum(0); H1[c] = H1.get(c, 0) + Y1[m].sum(0); N[c] = N.get(c, 0) + int(m.sum())
        print("batch", b, int(ctrl.sum()), flush=True)
cts = sorted(N)
out = {"ligand": ligs[0], "stim_value": stim_val, "nodes": labels, "tfs": [t for t in tf_names if t in mod.node_idx_map],
       "cell_types": cts, "n_cells": {c: N[c] for c in cts},
       "h_ctrl": {c: np.round(H0[c] / N[c], 5).tolist() for c in cts},
       "h_stim": {c: np.round(H1[c] / N[c], 5).tolist() for c in cts}}
import json; json.dump(out, open(a.out + "_node_activity.json", "w"))
print("stim value", stim_val, "cells", N)
