"""
Summarize the Kang edge-model runs: held-out EMD per variant, and what ΔA(c) looks like.

    python scripts/analyze_kang_edge.py --results ~/sclembas_rep/edge_results --out results/kang_summary

Writes (all CSV):
  emd_per_condition_all.csv   every run × held-out condition × mode (full / context_off)
  emd_per_fold.csv            mean held-out EMD per run
  emd_paired_vs_scLEMBAS.csv  per-condition paired differences vs the existing scLEMBAS model,
                              with Wilcoxon signed-rank p and paired Cohen's d
  deltaA_per_celltype.csv     per run × cell type: L1, fraction of edges with |ΔA| above
                              thresholds, |ΔA|/|A| summaries, IFN-pathway share
  deltaA_top_edges.csv        top 25 edges by |ΔA| per run × cell type
  deltaA_celltype_cosine.csv  cosine similarity of ΔA vectors between cell types, per run
  deltaA_topk_jaccard.csv     Jaccard index of each cell type's top-100 edges between folds

Sparsity: Adam with an L1 penalty does not give exact zeros, so "nonzero" is reported at
absolute thresholds (1e-3, 1e-2) and relative to the shared weight (|ΔA| > 0.1·|A|).
"""

import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

# Interferon signaling core (receptor -> JAK/STAT -> ISGF3 / IRFs). Used only to ask whether
# ΔA concentrates on the one pathway Kang perturbs. Defined before looking at ΔA.
IFN_GENES = {'IFNB1', 'IFNAR1', 'IFNAR2', 'JAK1', 'TYK2', 'STAT1', 'STAT2', 'STAT3', 'IRF9',
             'IRF1', 'IRF3', 'IRF7', 'SOCS1', 'SOCS3', 'PTPN6', 'PTPN11', 'USP18', 'ISG15'}


def paired_stats(diff):
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if diff.size < 2:
        return np.nan, np.nan
    d = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else np.nan
    try:
        p = stats.wilcoxon(diff).pvalue
    except ValueError:
        p = np.nan
    return p, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    res = os.path.expanduser(args.results)
    os.makedirs(args.out, exist_ok=True)

    # ---------------- EMD ----------------
    files = sorted(glob.glob(os.path.join(res, '*', 'emd_per_condition.csv')))
    emd = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    emd.to_csv(os.path.join(args.out, 'emd_per_condition_all.csv'), index=False)
    cond = emd[emd.condition != 'Mean EMD Loss']
    per_run = (cond.groupby(['run_name', 'fold', 'variant', 'lambda_L1', 'seed', 'mode'])['emd']
               .mean().reset_index())
    per_run.to_csv(os.path.join(args.out, 'emd_per_fold.csv'), index=False)

    base = cond[(cond.variant == 'eval_existing') & (cond['mode'] == 'full')][['fold', 'condition', 'emd']]
    base = base.rename(columns={'emd': 'emd_scLEMBAS'})
    paired = cond.merge(base, on=['fold', 'condition'])
    paired['diff'] = paired['emd'] - paired['emd_scLEMBAS']
    rows = []
    for (variant, lam, seed, mode), g in paired.groupby(['variant', 'lambda_L1', 'seed', 'mode']):
        if variant == 'eval_existing':
            continue
        for scope, gg in (('all_folds', g), ('folds_1to4', g[g.fold > 0]), ('fold_0', g[g.fold == 0])):
            if gg.empty:
                continue
            p, d = paired_stats(gg['diff'])
            rows.append({'variant': variant, 'lambda_L1': lam, 'seed': seed, 'mode': mode, 'scope': scope,
                         'n_conditions': len(gg), 'folds': ','.join(map(str, sorted(gg.fold.unique()))),
                         'mean_emd': gg['emd'].mean(), 'mean_emd_scLEMBAS': gg['emd_scLEMBAS'].mean(),
                         'mean_diff': gg['diff'].mean(), 'n_better': int((gg['diff'] < 0).sum()),
                         'wilcoxon_p': p, 'cohens_d_paired': d})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, 'emd_paired_vs_scLEMBAS.csv'), index=False)

    # ---------------- ΔA ----------------
    dfiles = sorted(glob.glob(os.path.join(res, '*', 'delta_A_edges.csv.gz')))
    ct_rows, top_rows, cos_rows, tops = [], [], [], {}
    for f in dfiles:
        run = os.path.basename(os.path.dirname(f))
        cfg = json.load(open(os.path.join(os.path.dirname(f), 'run_info.json')))['config']
        df = pd.read_csv(f)
        df['edge'] = df['source'] + '->' + df['target']
        df['abs_d'] = df['delta_A'].abs()
        df['ifn'] = df['source'].isin(IFN_GENES) | df['target'].isin(IFN_GENES)
        for ct, g in df.groupby('cell_type'):
            absA = g['A'].abs()
            tot = g['abs_d'].sum()
            ct_rows.append({'run_name': run, 'variant': cfg['variant'], 'fold': cfg['fold'],
                            'lambda_L1': cfg.get('lambda_L1'), 'cell_type': ct, 'n_edges': len(g),
                            'L1': tot, 'max_abs': g['abs_d'].max(),
                            'frac_gt_1e-3': (g['abs_d'] > 1e-3).mean(),
                            'frac_gt_1e-2': (g['abs_d'] > 1e-2).mean(),
                            'frac_gt_10pct_of_A': (g['abs_d'] > 0.1 * absA).mean(),
                            'median_rel_abs': (g['abs_d'] / absA.replace(0, np.nan)).median(),
                            'n_sign_flips': int(((np.sign(g['A']) != np.sign(g['A_plus_delta_A']))
                                                 & (g['A'] != 0)).sum()),
                            'ifn_share_of_L1': g.loc[g['ifn'], 'abs_d'].sum() / tot if tot > 0 else np.nan,
                            'ifn_share_of_edges': g['ifn'].mean()})
            top = g.nlargest(25, 'abs_d')
            top_rows.append(top.assign(run_name=run, fold=cfg['fold'], variant=cfg['variant'])
                            [['run_name', 'variant', 'fold', 'cell_type', 'edge', 'A', 'delta_A',
                              'A_plus_delta_A', 'ifn']])
            tops[(cfg['variant'], cfg.get('lambda_L1'), cfg['fold'], ct)] = set(g.nlargest(100, 'abs_d')['edge'])
        piv = df.pivot(index='edge', columns='cell_type', values='delta_A')
        norms = np.linalg.norm(piv.values, axis=0)
        cos = (piv.values.T @ piv.values) / np.outer(norms, norms).clip(min=1e-12)
        for i, j in itertools.combinations(range(piv.shape[1]), 2):
            cos_rows.append({'run_name': run, 'variant': cfg['variant'], 'fold': cfg['fold'],
                             'cell_type_1': piv.columns[i], 'cell_type_2': piv.columns[j], 'cosine': cos[i, j]})
    if ct_rows:
        pd.DataFrame(ct_rows).to_csv(os.path.join(args.out, 'deltaA_per_celltype.csv'), index=False)
        pd.concat(top_rows).to_csv(os.path.join(args.out, 'deltaA_top_edges.csv'), index=False)
        pd.DataFrame(cos_rows).to_csv(os.path.join(args.out, 'deltaA_celltype_cosine.csv'), index=False)
        jac = []
        keys = sorted(tops)
        for (v1, l1, f1, c1), (v2, l2, f2, c2) in itertools.combinations(keys, 2):
            if v1 == v2 and l1 == l2 and c1 == c2 and f1 != f2:
                a, b = tops[(v1, l1, f1, c1)], tops[(v2, l2, f2, c2)]
                jac.append({'variant': v1, 'lambda_L1': l1, 'cell_type': c1, 'fold_1': f1, 'fold_2': f2,
                            'jaccard_top100': len(a & b) / len(a | b)})
        pd.DataFrame(jac).to_csv(os.path.join(args.out, 'deltaA_topk_jaccard.csv'), index=False)
    print('wrote summary to', args.out)


if __name__ == '__main__':
    main()
