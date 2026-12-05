import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))  # set SCL_ROOT to your work directory
"""Parse step 01: TF activity with the exact McCauley 01 call; writes interim/Parse_tf_activity_all.h5ad
(the pre-latent-analysis object that McCauley 03/04 read). The latent-separation diagnostics of
McCauley 01 are not run; 04 runs them on the final object."""
import os, sys, numpy as np
sys.path.insert(1, SCL_ROOT + '/scLEMBAS')
from scLEMBAS import preprocess as pp, io

data_path = SCL_ROOT + '/data_parse'; author = 'Parse'
adata = io.read_tfad(os.path.join(data_path, 'processed', author + '_normalized_counts.h5ad'))
n_batches = int(np.ceil(adata.n_obs / 25000))
batch_size = int(np.round(adata.n_obs / n_batches))
kwargs = {'args': {'wsum': {'times': int(1), 'batch_size': batch_size},
                   'ulm': {'batch_size': batch_size}, 'mlm': {'batch_size': batch_size}},
          'methods': ['wsum', 'ulm', 'mlm'],
          'cns_metds': ['wsum_estimate', 'ulm_estimate', 'mlm_estimate']}
adata = pp.get_tf_activity(adata=adata, organism='human', grn='collectri', verbose=True, consensus=True,
                           hvg=True, static=True, use_raw=False, min_n=5, filter_pvals=False,
                           pval_thresh=0.05, **kwargs)
tf_adata = pp.tf_to_adata(adata, estimate_key='consensus_estimate')
if list(tf_adata.var_names) != sorted(tf_adata.var_names):
    tf_adata = tf_adata[:, sorted(tf_adata.var_names)].copy()
io.write_tfad(tf_adata, os.path.join(data_path, 'interim', author + '_tf_activity_all.h5ad'))
print('01 DONE', tf_adata.shape)
