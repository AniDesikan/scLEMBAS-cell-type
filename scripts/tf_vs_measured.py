import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))
import anndata as ad, pandas as pd, numpy as np
from scipy.stats import pearsonr
a = ad.read_h5ad(SCL_ROOT + "/kang_runs/data/processed/Kang_tf_activity.h5ad")
cat = [c for c in a.obs.columns if "annot" in c or c == "cell_type"][0]
pert = [c for c in a.obs.columns if c in ("stim", "condition", "ligand", "perturbation")][0]
print(cat, pert, a.obs[pert].unique().tolist())
X = pd.DataFrame(a.X.toarray() if hasattr(a.X, "toarray") else a.X, index=a.obs_names, columns=a.var_names)
E = pd.read_csv("kang_f0_edgeonly_context_mean_effect.csv.gz", index_col=[0, 1])
B = pd.read_csv("kang_f0_stock_bias_mean_effect.csv.gz", index_col=[0, 1])
labs = {str(v) for v in a.obs[pert].unique()}
stim = [l for l in labs if l != "CTRL"][0]
sgn = lambda v: "+" if v > 0 else "-"
rows = []
for lm, ld in [("CTRL", "CTRL"), ("IFNB1", stim)]:
    sub = X[a.obs[pert].astype(str) == ld]
    m = sub.groupby(a.obs.loc[sub.index, cat].astype(str).values).mean()
    e = E.xs(lm, level=1); b = B.xs(lm, level=1)
    cts = [c for c in e.index if c in m.index and c in b.index]
    mc = m.loc[cts] - m.loc[cts].mean()
    ec = e.loc[cts, mc.columns] - e.loc[cts, mc.columns].mean()
    bc = b.loc[cts, mc.columns] - b.loc[cts, mc.columns].mean()
    for c in cts:
        tops = ec.loc[c].abs().nlargest(5).index
        rows.append(dict(cond=lm, cell_type=c,
            r_edgeonly_vs_data=round(pearsonr(ec.loc[c], mc.loc[c])[0], 2),
            r_bias_vs_data=round(pearsonr(bc.loc[c], mc.loc[c])[0], 2),
            top5_sign_match=int(sum(np.sign(ec.loc[c, t]) == np.sign(mc.loc[c, t]) for t in tops)),
            data_top5=",".join(t + sgn(mc.loc[c, t]) for t in mc.loc[c].abs().nlargest(5).index),
            edgeonly_top5=",".join(t + sgn(ec.loc[c, t]) for t in tops)))
R = pd.DataFrame(rows); pd.set_option("display.width", 250); print(R.to_string(index=False))
R.to_csv("kang_f0_deltaA_TF_vs_measured.csv", index=False)
