"""Full predicted TF profile (no ablation) per cell type x ligand, averaged over training cells.

Writes <out>_full_pred_mean.csv.gz and <out>_full_pred_n.csv.
Usage: CUDA_VISIBLE_DEVICES= python scripts/full_profile.py --config <run yaml> --weights <model.pt> --out <prefix> [--nbatches 6]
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
def run(X, cov, ex):
    Y, _, _ = sn.forward(X_full=mod.input_layer(X), covariates_idx=cov, expr=ex)  # full pass: global (VAE) + cell-type bias
    return mod.output_layer(Y)
rows = []
with torch.no_grad():
    for b, (X_in_, y_out_, cov_, expr_) in enumerate(trainer.train_dataloader):
        if b >= a.nbatches: break
        d = run(X_in_, cov_, expr_).numpy()
        Xn = X_in_.numpy(); lig = np.where(np.abs(Xn).sum(1) == 0, 'CTRL', np.array(ligs)[np.abs(Xn).argmax(1)])
        ct = [ct_names[int(i)] for i in cov_[:, ct_col]]
        df = pd.DataFrame(d, columns=tf_names); df.insert(0, 'ligand', lig); df.insert(0, 'cell_type', ct); rows.append(df)
        print('batch', b, d.shape, flush=True)
D = pd.concat(rows)
D.groupby(['cell_type', 'ligand']).mean().to_csv(a.out + '_full_pred_mean.csv.gz')
D.groupby(['cell_type', 'ligand']).size().to_csv(a.out + '_full_pred_n.csv')
