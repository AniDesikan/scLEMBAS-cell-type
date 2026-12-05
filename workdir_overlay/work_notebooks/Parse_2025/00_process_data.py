import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))  # set SCL_ROOT to your work directory
"""Parse 10M PBMC cytokines, step 00 (mirrors McCauley 00).

Selection: 13 cytokines that overlap our ligand sets + PBS (-> CTRL); drop HSPC, ILC, Plasmablast;
cap 500 cells per cell_type x condition (seed 888), so ~100k cells. Then McCauley 00:
HGNC protein-coding genes, filter_genes(min_counts=6), filter_genes(min_cells=3), drop conditions
< 30 cells, CPM + log1p (counts layer kept), 5000 HVGs (seurat), cell-cycle phase.
Output: data_parse/processed/Parse_normalized_counts.h5ad
"""
import os, zipfile, numpy as np, pandas as pd, scanpy as sc, anndata as ad

seed = 888
data_path = SCL_ROOT + '/data_parse'
author = 'Parse'
raw = SCL_ROOT + '/data/raw/parse/20260203_Parse_10M_PBMC_cytokines.h5ad'
CAP = 500
cat_col, pert_col = 'cell_type', 'ligand'
pert_map = {  # Parse label -> OmniPath-style symbol (McCauley naming where shared)
    'PBS': 'CTRL', 'IFN-beta': 'IFNB1', 'IFN-gamma': 'IFNG', 'TNF-alpha': 'TNFA', 'IL-13': 'IL13',
    'IFN-alpha1': 'IFNA1', 'LAP-TGF-beta1': 'TGFB1', 'OSM': 'OSM', 'IL-17A': 'IL17A', 'EGF': 'EGF',
    'FGF-beta': 'FGF2', 'HGF': 'HGF', 'IGF-1': 'IGF1', 'Leptin': 'LEP'}
drop_types = ['HSPC', 'ILC', 'Plasmablast']

full = ad.read_h5ad(raw, backed='r')
obs = full.obs
keep = obs.cytokine.isin(pert_map.keys()) & ~obs.cell_type.isin(drop_types)
print('selected before cap:', int(keep.sum()), flush=True)
sub = obs.loc[keep, ['cell_type', 'cytokine']].copy()
sub['pos'] = np.where(keep.values)[0]
rng = np.random.default_rng(seed)
pos = []
for _, g in sub.groupby(['cell_type', 'cytokine'], observed=True):
    p = g.pos.values
    pos.append(rng.choice(p, CAP, replace=False) if len(p) > CAP else p)
pos = np.sort(np.concatenate(pos))
print('after cap:', len(pos), flush=True)
adata = full[pos].to_memory()
full.file.close()

adata.obs[pert_col] = adata.obs['cytokine'].astype(str).map(pert_map)
adata.obs[cat_col] = adata.obs['cell_type'].astype(str)
adata.obs['assigned_donor'] = adata.obs['donor'].astype(str)   # name used by McCauley 04 covariates
for c in [cat_col, pert_col, 'assigned_donor']:
    adata.obs[c] = adata.obs[c].astype('category')
print('QC summary: gene_count min', adata.obs.gene_count.min(), 'pct_MT max', adata.obs.pct_counts_MT.max(), flush=True)

with zipfile.ZipFile(os.path.join(data_path, 'raw', '586bd911ae0aff85f06ca09a2c7cc22b-cell_cycle_vignette_files.zip')) as z:
    cell_cycle_genes = zipfile.Path(z, 'regev_lab_cell_cycle_genes.txt').read_text().splitlines()
hgnc = set(pd.read_csv(os.path.join(data_path, 'raw', 'HGNC_db.txt'), sep='\t', low_memory=False).symbol)
adata = adata[:, [v in hgnc for v in adata.var_names]].copy()
sc.pp.filter_genes(adata, min_counts=6)
sc.pp.filter_genes(adata, min_cells=3)

adata.obs['condition'] = adata.obs[cat_col].astype(str) + '^' + adata.obs[pert_col].astype(str)
low = adata.obs['condition'].value_counts()[lambda x: x < 30].index
print(len(low), 'of', adata.obs['condition'].nunique(), 'conditions have < 30 cells and are dropped:', list(low))
adata = adata[~adata.obs['condition'].isin(low)].copy()
print(pd.crosstab(adata.obs[cat_col], adata.obs[pert_col]).to_string(), flush=True)

adata.layers['counts'] = adata.X.copy()
sc.pp.normalize_total(adata, target_sum=1e6)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=5000, batch_key=None, flavor='seurat')
s_genes = [x for x in cell_cycle_genes[:43] if x in adata.var_names]
g2m_genes = [x for x in cell_cycle_genes[43:] if x in adata.var_names]
sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)
adata.write_h5ad(os.path.join(data_path, 'processed', author + '_normalized_counts.h5ad'))
print('00 DONE', adata.shape)
