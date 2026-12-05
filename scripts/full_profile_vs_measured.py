"""Correlate each model's full predicted cell-type-centered TF profile with the measured one (Kang fold 0)."""
import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))
import anndata as ad, pandas as pd, numpy as np
from scipy.stats import pearsonr
a = ad.read_h5ad(SCL_ROOT + "/kang_runs/data/processed/Kang_tf_activity.h5ad")
cat = [c for c in a.obs.columns if "annot" in c or c == "cell_type"][0]
pert = [c for c in a.obs.columns if c in ("stim", "condition", "ligand", "perturbation")][0]
X = pd.DataFrame(a.X.toarray() if hasattr(a.X, "toarray") else a.X, index=a.obs_names, columns=a.var_names)
labs = {str(v) for v in a.obs[pert].unique()}; stim = [l for l in labs if l != "CTRL"][0]
models = {m: pd.read_csv(f"kang_f0_{m}_full_pred_mean.csv.gz", index_col=[0, 1]) for m in ("stock", "edgeonly", "nocontext")}
ns = pd.read_csv("kang_f0_stock_full_pred_n.csv", index_col=[0, 1]).iloc[:, 0]
rows = []
for lm, ld in [("CTRL", "CTRL"), ("IFNB1", stim)]:
    sub = X[a.obs[pert].astype(str) == ld]
    meas = sub.groupby(a.obs.loc[sub.index, cat].astype(str).values).mean()
    P = {m: v.xs(lm, level=1) for m, v in models.items()}
    cts = [c for c in meas.index if all(c in p.index for p in P.values())]
    mc = meas.loc[cts] - meas.loc[cts].mean()
    for c in cts:
        r = dict(cond=lm, cell_type=c, n=int(ns[(c, lm)]))
        for m, p in P.items():
            pc = p.loc[cts, mc.columns] - p.loc[cts, mc.columns].mean()
            r["r_full_" + m] = round(pearsonr(pc.loc[c], mc.loc[c])[0], 2)
        rows.append(r)
R = pd.DataFrame(rows); print(R.to_string(index=False))
print(R.groupby("cond")[[c for c in R if c.startswith("r_")]].mean().round(2))
R.to_csv("kang_f0_full_profile_vs_measured.csv", index=False)
