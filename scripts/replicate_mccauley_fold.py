"""Stage 1 replication: train scLEMBAS on one McCauley fold and score it as the authors did.

Loads the authors' McCauley_utils.initialize_mod_and_trainer verbatim from a pinned scLEMBAS
checkout, overriding only the data path and (optionally) the epoch budget. The adversarial
start epoch is scaled with the epoch budget so its share of training stays at 1/3, as published.
Scoring follows notebooks/McCauley_2024/06_assess_predictions/06A_get_predictions_and_losses.ipynb
(remove_type='none', feature-space EMD per held-out condition).
"""
import argparse, json, os, re, sys, time, types, subprocess

p = argparse.ArgumentParser()
p.add_argument('--sclembas', required=True, help='path to pinned scLEMBAS checkout')
p.add_argument('--data', required=True, help='dir containing processed/McCauley_* files')
p.add_argument('--out', required=True)
p.add_argument('--fold', type=int, default=0)
p.add_argument('--mod_type', choices=['actual', 'random'], default='actual')
p.add_argument('--epochs', type=int, default=600)
p.add_argument('--seed', type=int, default=888)
p.add_argument('--threads', type=int, default=4)
a = p.parse_args()

import torch
torch.set_num_threads(a.threads)
nb = os.path.join(a.sclembas, 'notebooks')
sys.path.insert(0, a.sclembas)
sys.path.insert(0, nb)

import notebook_utils
notebook_utils.data_path = a.data

src = open(os.path.join(nb, 'McCauley_2024', 'McCauley_utils.py')).read()
src = src.replace("data_path = '/home/hmbaghda/orcd/pool/scLEMBAS/analysis'", f"data_path = {a.data!r}")
src = src.replace("    max_epochs = 600\n    n_adversarial_start = 200\n",
                  f"    max_epochs = {a.epochs}\n    n_adversarial_start = {a.epochs // 3}\n")
assert f'max_epochs = {a.epochs}' in src
mcu = types.ModuleType('McCauley_utils'); mcu.__file__ = os.path.join(nb, 'McCauley_2024', 'McCauley_utils.py')
sys.modules['McCauley_utils'] = mcu
exec(compile(src, mcu.__file__, 'exec'), mcu.__dict__)

from scLEMBAS import io
from scLEMBAS.predict import get_prediction
from scLEMBAS.metrics import distances

os.makedirs(a.out, exist_ok=True)
tag = f'fold{a.fold}_{a.mod_type}_e{a.epochs}_s{a.seed}'
commit = subprocess.run(['git', '-C', a.sclembas, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()

t0 = time.time()
mod, trainer = mcu.initialize_mod_and_trainer(fold=a.fold, adversarial_penalty=True,
                                              randomize=(a.mod_type == 'random'), seed=a.seed)
mod = trainer.train_model(verbose=True)
train_s = time.time() - t0
torch.save(mod.state_dict(), os.path.join(a.out, f'model_{tag}.pt'))
io.write_pickled_object(trainer, os.path.join(a.out, f'trainer_{tag}.pickle'))

split = notebook_utils.get_split(a.fold, 'McCauley')
tf_adata = mcu.tf_adata
pred = get_prediction(mod=mod, train_cells=split['train_barcodes'], test_cells=split['test_barcodes'],
                      tf_adata=tf_adata, cat_col='cell_type', pert_col='ligand', ctrl_pert='CTRL',
                      counterfactual='perturbation', cat_counterfactual_map=None, remove_type='none',
                      return_bias=False, max_cells=int(5e3), return_full=False, stim_label_map=None)
pred.write_h5ad(os.path.join(a.out, f'pred_{tag}.h5ad'))
emd = distances.get_EMD_loss(tf_adata, pred)
res = {'tag': tag, 'fold': a.fold, 'mod_type': a.mod_type, 'epochs': a.epochs, 'seed': a.seed,
       'sclembas_commit': commit, 'train_seconds': train_s,
       'mean_emd_feature_space': float(emd['Mean EMD Loss']),
       'per_condition_emd': {k: float(v) for k, v in emd.items() if k != 'Mean EMD Loss'},
       'test_conds': split['test_conds']}
json.dump(res, open(os.path.join(a.out, f'result_{tag}.json'), 'w'), indent=1, default=str)
print(json.dumps({k: res[k] for k in ['tag', 'train_seconds', 'mean_emd_feature_space']}))
