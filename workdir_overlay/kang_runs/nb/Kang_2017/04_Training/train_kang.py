import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))  # set SCL_ROOT to your work directory
# Mirrors the single-cell model loop of 04B_train_models.ipynb for one (fold, mod_type).
import os, sys, time, argparse
import torch
sys.path.insert(1, '../.')
from scLEMBAS import io
import scLEMBAS.utilities as utils
from Kang_utils import initialize_mod_and_trainer, data_path, author

p = argparse.ArgumentParser()
p.add_argument('--fold', type=int, required=True)
p.add_argument('--mod_type', choices=['actual', 'random', 'noadv'], required=True)
a = p.parse_args()

seed = 888
mod_types = {'actual': [True, False], 'random': [True, True], 'noadv': [False, False]}
fn_base = os.path.join(data_path, 'processed', '{}_fold{}'.format(author, a.fold))
if os.path.isfile(fn_base + 'trainer_{}.pickle'.format(a.mod_type)):
    sys.exit('exists: ' + fn_base + 'trainer_{}.pickle'.format(a.mod_type))

t = time.time()
mod, trainer = initialize_mod_and_trainer(fold=a.fold, adversarial_penalty=mod_types[a.mod_type][0],
                                          randomize=mod_types[a.mod_type][1], seed=seed)
mod = trainer.train_model(verbose=False)
io.write_pickled_object(trainer, fn_base + 'trainer_{}.pickle'.format(a.mod_type))
torch.save(mod.state_dict(), fn_base + 'model_{}.pt'.format(a.mod_type))
trainer.stats['train'].to_csv(SCL_ROOT + '/kang_runs/results/Kang_fold{}_{}_train_stats.csv'.format(a.fold, a.mod_type))
if isinstance(trainer.stats.get('test'), object) and hasattr(trainer.stats.get('test'), 'to_csv'):
    trainer.stats['test'].to_csv(SCL_ROOT + '/kang_runs/results/Kang_fold{}_{}_test_stats.csv'.format(a.fold, a.mod_type))
print('DONE fold {} {} in {:.1f} min'.format(a.fold, a.mod_type, (time.time() - t) / 60), flush=True)
