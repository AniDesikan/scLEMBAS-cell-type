"""Analysis 1: does edge-only ΔA reproduce what the stock cell-type bias (b_cat) does?
For each cell type c and node n: stock bias offset b_cat(c,n) - mean_c b_cat(.,n)  vs  edge-only incoming ΔA sum  Σ_s ΔA(c)[n<-s].
Usage: python bias_vs_deltaA.py <stock model.pt> <edge-only run dir> <sn_ppis.csv> <cat_key> <out prefix>"""
import sys, numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
stock_pt, eo_dir, ppis, cat_key, out = sys.argv[1:6]
sd = torch.load(stock_pt, map_location='cpu', weights_only=False)
sd = sd if isinstance(sd, dict) else sd.state_dict()
W = sd['signaling_network.weights'].numpy()
bkey = [k for k in sd if k.startswith('signaling_network.cat_embeddings.') and k.endswith('.weight')][0]
B = sd[bkey].numpy()                       # (C, V)
e = pd.read_csv(f'{eo_dir}/delta_A_edges.csv.gz')
net = pd.read_csv(ppis, index_col=0)
nodes = sorted(set(net.source_genesymbol) | set(net.target_genesymbol))
assert len(nodes) == W.shape[0], (len(nodes), W.shape)
idx = {n: i for i, n in enumerate(nodes)}
cts = sorted(e.cell_type.unique())
# check node order: stock W at (target, source) should be nonzero where edges exist
first = e[e.cell_type == cts[0]]
nz = np.mean([W[idx[t], idx[s]] != 0 for s, t in zip(first.source.head(2000), first.target.head(2000))])
print('node-order check: fraction of edge positions nonzero in stock W =', round(nz, 3))
Bc = B - B.mean(0, keepdims=True)          # cell-type-specific part of the bias
rows = []; tops = []
for ci, c in enumerate(cts):
    d = e[e.cell_type == c].groupby('target').delta_A.sum()
    inn = np.zeros(len(nodes)); inn[[idx[t] for t in d.index]] = d.values
    m = inn != 0
    r, p = spearmanr(Bc[ci, m], inn[m])
    top_b = set(np.argsort(-np.abs(Bc[ci]))[:50]); top_d = set(np.argsort(-np.abs(inn))[:50])
    rows.append(dict(cell_type=c, spearman_r=round(r, 3), p=p, n_nodes=int(m.sum()), top50_overlap=len(top_b & top_d),
                     sign_agree_top50=round(np.mean(np.sign(Bc[ci, list(top_d)]) == np.sign(inn[list(top_d)])), 2)))
    for n in np.argsort(-np.abs(inn))[:8]:
        tops.append(dict(cell_type=c, node=nodes[n], dA_in=round(inn[n], 4), bias_offset=round(Bc[ci, n], 4)))
res = pd.DataFrame(rows); print(res.to_string(index=False))
res.to_csv(f'{out}_bias_vs_deltaA.csv', index=False); pd.DataFrame(tops).to_csv(f'{out}_top_nodes.csv', index=False)
print(pd.DataFrame(tops).groupby('cell_type').head(4).to_string(index=False))
