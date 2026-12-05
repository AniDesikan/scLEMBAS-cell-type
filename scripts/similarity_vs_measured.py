"""Cell-type x cell-type cosine similarity in TF space (cell-type-centered), per model, vs the measured one (Kang fold 0)."""
import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))
import anndata as ad, pandas as pd, numpy as np, json
from scipy.stats import pearsonr, spearmanr
a = ad.read_h5ad(SCL_ROOT + "/kang_runs/data/processed/Kang_tf_activity.h5ad")
cat = [c for c in a.obs.columns if "annot" in c or c == "cell_type"][0]
pert = [c for c in a.obs.columns if c in ("stim", "condition", "ligand", "perturbation")][0]
X = pd.DataFrame(a.X.toarray() if hasattr(a.X, "toarray") else a.X, index=a.obs_names, columns=a.var_names)
stim = [l for l in {str(v) for v in a.obs[pert].unique()} if l != "CTRL"][0]
src = {"Stock bias effect": "kang_f0_stock_bias_mean_effect.csv.gz",
       "Edge-only ΔA effect": "kang_f0_edgeonly_context_mean_effect.csv.gz",
       "Stock, full prediction": "kang_f0_stock_full_pred_mean.csv.gz",
       "Edge-only, full prediction": "kang_f0_edgeonly_full_pred_mean.csv.gz",
       "No bias, no ΔA, full prediction": "kang_f0_nocontext_full_pred_mean.csv.gz"}
M = {k: pd.read_csv(v, index_col=[0, 1]) for k, v in src.items()}
def cosm(df):
    c = df - df.mean(); n = c.div(np.linalg.norm(c, axis=1), axis=0); return n @ n.T
out = {}; rows = []
for lm, ld in [("CTRL", "CTRL"), ("IFNB1", stim)]:
    sub = X[a.obs[pert].astype(str) == ld]
    meas = sub.groupby(a.obs.loc[sub.index, cat].astype(str).values).mean()
    P = {k: v.xs(lm, level=1) for k, v in M.items()}
    cts = [c for c in meas.index if all(c in p.index for p in P.values())]
    tfs = list(meas.columns)
    Sm = cosm(meas.loc[cts]); iu = np.triu_indices(len(cts), 1)
    out[lm] = {"cell_types": cts, "Measured": Sm.round(3).values.tolist()}
    for k, p in P.items():
        S = cosm(p.loc[cts, tfs]); out[lm][k] = S.round(3).values.tolist()
        rows.append(dict(cond=lm, model=k, n_types=len(cts), pearson=round(pearsonr(S.values[iu], Sm.values[iu])[0], 2),
                         spearman=round(spearmanr(S.values[iu], Sm.values[iu])[0], 2)))
R = pd.DataFrame(rows); print(R.to_string(index=False)); out["summary"] = rows
for lm in ("CTRL", "IFNB1"): print(lm, out[lm]["cell_types"])
json.dump(out, open("kang_f0_similarity_vs_measured.json", "w"))
