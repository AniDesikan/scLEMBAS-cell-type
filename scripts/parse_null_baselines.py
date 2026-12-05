"""No-training null baselines on Parse held-out conditions (fold 0). Uses no model and tunes nothing.
Actual = the held-out condition's cells. 'Prediction' = cells from somewhere else:
  predict_control      same cell type's CTRL (PBS) cells
  shuffled_ligand      same cell type, a random other non-control TRAIN condition (3 draws)
  shuffled_both        a random non-control TRAIN condition of any cell type (3 draws)
  noise_floor          the condition's own cells split in two random halves (approximate floor)
EMD = scLEMBAS get_EMD_loss (same code as the model evaluation).
"""
import os as _os; SCL_ROOT = _os.environ.get('SCL_ROOT', _os.path.expanduser('~/sclembas_rep'))
import sys, json, numpy as np, pandas as pd, anndata as ad
sys.path.insert(1, SCL_ROOT + "/scLEMBAS")
from scLEMBAS.metrics import distances
import torch; DEV = torch.device('cpu'); distances.utils.clear_memory = lambda: None  # upstream helper calls torch.cuda; CPU run
rng = np.random.default_rng(888)
a = ad.read_h5ad(SCL_ROOT + "/data_parse/processed/Parse_consensus_tf_activity.h5ad")
a.obs["condition"] = a.obs["condition"].astype(str)
split = json.load(open(SCL_ROOT + "/data_parse/processed/Parse_5foldCV_splits.json"))["0"]
test_c = [c for c in split["test_conds"] if not c.endswith("^CTRL")]
train_c = [c for c in split["train_conds"] if not c.endswith("^CTRL")]
idx = a.obs.groupby("condition").indices
ct = lambda c: c.split("^")[0]
def make(rows):
    ix = np.concatenate([r[1] for r in rows]); lab = np.concatenate([[r[0]] * len(r[1]) for r in rows])
    b = a[ix].copy(); b.obs = pd.DataFrame({"condition": lab}, index=b.obs_names); return b
def draw(c, mode):
    if mode == "predict_control": return idx[ct(c) + "^CTRL"]
    if mode == "shuffled_ligand": pool = [t for t in train_c if ct(t) == ct(c)]
    else: pool = train_c
    return idx[pool[rng.integers(len(pool))]]
res = {}
for mode, reps in [("predict_control", 1), ("shuffled_ligand", 3), ("shuffled_both", 3)]:
    for r in range(reps):
        pred = make([(c, draw(c, mode)) for c in test_c])
        e = distances.get_EMD_loss(a, pred, device=DEV); res[f"{mode}_{r}"] = {k: float(v) for k, v in e.items()}
        print(mode, r, round(np.mean([v for k, v in e.items() if k != "Mean EMD Loss"]), 2), flush=True)
rows = []
for c in test_c:
    ix = idx[c].copy(); rng.shuffle(ix); h = len(ix) // 2
    rows.append((c, ix[:h], ix[h:]))
A = make([(c, x) for c, x, _ in rows]); B = make([(c, y) for c, _, y in rows])
a2 = a[np.concatenate([x for _, x, _ in rows])].copy(); a2.obs = A.obs
e = distances.get_EMD_loss(a2, B, device=DEV); res["noise_floor_0"] = {k: float(v) for k, v in e.items()}
print("noise_floor", round(np.mean([v for k, v in e.items() if k != "Mean EMD Loss"]), 2))
D = pd.DataFrame(res).drop(index="Mean EMD Loss", errors="ignore"); D.index.name = "condition"
D["cell_type"] = [ct(c) for c in D.index]; D["ligand"] = [c.split("^")[1] for c in D.index]
D["n_cells"] = [len(idx[c]) for c in D.index]
D.to_csv(SCL_ROOT + "/edge_results/analysis/parse_f0_null_baselines.csv")
S = {}
for m in ["predict_control", "shuffled_ligand", "shuffled_both", "noise_floor"]:
    cols = [c for c in D.columns if c.startswith(m)]; S[m] = D[cols].mean(axis=1)
S = pd.DataFrame(S); print("\nMean EMD over", len(S), "held-out conditions"); print(S.mean().round(2).to_string())
S["ligand"] = D["ligand"]; print("\nBy ligand"); print(S.groupby("ligand").mean().round(1).to_string())
