import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))  # set SCL_ROOT to your work directory
"""Empirical check of the permuted-label baseline (fold 0):
(1) training curves actual vs random; (2) EMD actual, random (as published), random (TF labels restored)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(1, '../../.'); sys.path.insert(1, '../../../.')
from Kang_utils import all_data
from notebook_utils import load_test_tfadata
from scLEMBAS import io
from scLEMBAS.metrics import distances
tf_adata = all_data[1]
D = SCL_ROOT + '/kang_runs/data/processed'; R = SCL_ROOT + '/kang_runs/results'
fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
TAG = sys.argv[2] if len(sys.argv) > 2 else "_fold0"

# (1) training curves
st = {m: pd.read_csv(f'{R}/Kang_fold{fold}_{m}_train_stats.csv', index_col=0) for m in ['actual', 'random']}
cols = [c for c in st['actual'].columns if any(k in c for k in ['loss_prediction', 'pearson', 'loss_tot', 'total_loss'])]
ep = {m: s.groupby('epoch')[cols].mean() for m, s in st.items()}
curve = pd.concat({m: e for m, e in ep.items()}, axis=1)
curve.to_csv(f'{R}/Kang_fold{fold}_train_curves_actual_vs_random.csv')
summ = {}
for c in cols:
    a, r = ep['actual'][c], ep['random'][c]
    summ[c] = dict(final_actual=float(a.iloc[-1]), final_random=float(r.iloc[-1]),
                   corr_over_epochs=float(np.corrcoef(a, r)[0, 1]),
                   mean_abs_rel_diff=float((abs(a - r) / (abs(a) + 1e-12)).mean()))
for t in ['test']:
    ts = {m: pd.read_csv(f'{R}/Kang_fold{fold}_{m}_{t}_stats.csv', index_col=0) for m in ['actual', 'random'] if os.path.exists(f'{R}/Kang_fold{fold}_{m}_{t}_stats.csv')}
    if len(ts) == 2:
        for c in [c for c in ts['actual'].columns if c not in ('epoch', 'batch')]:
            a = ts['actual'].groupby('epoch')[c].mean(); r = ts['random'].groupby('epoch')[c].mean()
            summ['test_' + c] = dict(final_actual=float(a.iloc[-1]), final_random=float(r.iloc[-1]))

# (2) EMDs
act = io.read_pickled_object(f'{D}/Kang_scLEMBAS_model_predictions{TAG}.pickle')
rnd = io.read_pickled_object(f'{D}/Kang_scLEMBAS_rand_predictions{TAG}.pickle')
emd = lambda a, p: float(distances.get_EMD_loss(a, p, groupby_col='condition')['Mean EMD Loss'])
ta, pa = load_test_tfadata(fold, 'Kang', act, tf_adata)
tr, pr = load_test_tfadata(fold, 'Kang', rnd, tf_adata)
trainer = io.read_pickled_object(f'{D}/Kang_fold{fold}trainer_random.pickle')
true_order = list(trainer.mod.y_out.columns)          # model output order (permuted)
assert list(pr.var_names) == sorted(true_order)       # predict.py:380 labelling
X = pr.to_df()
X.columns = true_order                                # undo relabelling: column j is really true_order[j]
pr_restored = pr.copy(); pr_restored.X = X[list(pr.var_names)].values
res = dict(emd_actual=emd(ta, pa), emd_random_published=emd(tr, pr), emd_random_labels_restored=emd(tr, pr_restored),
           n_tf_moved=int(sum(a != b for a, b in zip(true_order, sorted(true_order)))), training=summ)
json.dump(res, open(f'{R}/Kang_fold{fold}_random_baseline_check.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
