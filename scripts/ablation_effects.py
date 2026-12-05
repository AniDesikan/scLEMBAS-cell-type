"""Run a trained model on training cells with a component switched on vs off and record the effect on
predicted TF activity, per cell type x ligand.
  --switch context : ΔA(c) on vs off (edge-only / ΔA models)
  --switch bias    : cell-type bias b_cat on vs off (stock scLEMBAS)
Usage: CUDA_VISIBLE_DEVICES= python ablation_effects.py --config <run yaml> --weights <model.pt> --switch context --out <prefix> [--nbatches 6]
"""
import argparse, functools, os, sys, yaml
ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--weights', required=True)
ap.add_argument('--switch', choices=['context', 'bias'], required=True); ap.add_argument('--out', required=True)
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
        on = run(X_in_, cov_, expr_)
        if a.switch == 'context':
            with context_disabled(mod): off = run(X_in_, cov_, expr_)
        else:
            sn.use_cat_bias = False; off = run(X_in_, cov_, expr_); sn.use_cat_bias = True
        d = (on - off).numpy()
        Xn = X_in_.numpy(); lig = np.where(np.abs(Xn).sum(1) == 0, 'CTRL', np.array(ligs)[np.abs(Xn).argmax(1)])
        ct = [ct_names[int(i)] for i in cov_[:, ct_col]]
        df = pd.DataFrame(d, columns=tf_names); df.insert(0, 'ligand', lig); df.insert(0, 'cell_type', ct); rows.append(df)
        print('batch', b, d.shape, flush=True)
D = pd.concat(rows)
M = D.groupby(['cell_type', 'ligand']).mean(); N = D.groupby(['cell_type', 'ligand']).size()
M.to_csv(a.out + f'_{a.switch}_mean_effect.csv.gz'); N.to_csv(a.out + f'_{a.switch}_n.csv')
summ = []
for (c, l), v in M.iterrows():
    summ.append(dict(cell_type=c, ligand=l, n=int(N[(c, l)]), effect_norm=float(np.linalg.norm(v)), max_abs=float(np.abs(v).max())))
S = pd.DataFrame(summ)
# response change: treated effect minus same cell type's CTRL effect
rc = []
for c in M.index.get_level_values(0).unique():
    if (c, 'CTRL') not in M.index: continue
    base = M.loc[(c, 'CTRL')]
    for l in M.loc[c].index:
        if l == 'CTRL': continue
        rc.append(dict(cell_type=c, ligand=l, baseline_norm=float(np.linalg.norm(base)), response_change_norm=float(np.linalg.norm(M.loc[(c, l)] - base))))
S.to_csv(a.out + f'_{a.switch}_summary.csv', index=False); pd.DataFrame(rc).to_csv(a.out + f'_{a.switch}_baseline_vs_response.csv', index=False)
print(S.round(3).to_string(index=False)); print(pd.DataFrame(rc).round(3).to_string(index=False))
