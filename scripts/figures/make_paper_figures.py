"""Regenerate the paper's result figures from the saved run outputs in paper_results/.

No GPU, model weights or raw data are needed: every number comes from
  paper_results/runs_summary.csv            mean held-out EMD per run (from each run's run_info.json)
  paper_results/deltaA/*.csv.gz, *.json     learned ΔA(c) per edge and cell type

Figures written to --out (default paper_results/figures):
  fig_lambda_combined.png   Fig. 2  λ sweep on fold 0 (a, b) and per-fold EMD at the selected λ (c, d)
  fig_deltaA_magnitude.pdf  Fig. 1  max |ΔA(c)| per cell type, Kang fold 0, with and without b_cat(c)
  fig_deltaA_cosine.pdf     Fig. 3  cosine similarity of ΔA(c) between cell types, Kang fold 0
  fig_parse_deltaA.png      Fig. 5  max |ΔA(c)| per cell type, Parse fold 0, edge-only
Fig. 4 is a screenshot of the HTML explorer (scripts/explorer/build_tf_edge_explorer.py).

The figures reproduce the content of the paper figures; styling may differ slightly from the
versions in the paper, which were drawn interactively.

Usage: python scripts/figures/make_paper_figures.py [--results paper_results] [--out paper_results/figures]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deltaA_stats import deltaA_stats

EDGE, STOCK, NOBIAS, BIAS = '#2a78d6', '#ec6533', '#7f7f7f', '#ec6533'
KANG_ORDER = ['CD14 Mono', 'CD16 Mono', 'DC', 'B', 'B Activated', 'CD4 Memory T', 'CD4 Naive T', 'CD8 T', 'T activated', 'NK']
KANG_SHORT = {'B Activated': 'B act', 'CD4 Memory T': 'CD4 Mem', 'CD4 Naive T': 'CD4 Naive', 'T activated': 'T act'}
LINEAGE = {'CD14 Mono': 'myeloid', 'CD16 Mono': 'myeloid', 'DC': 'myeloid', 'B': 'B', 'B Activated': 'B',
           'CD4 Memory T': 'T/NK', 'CD4 Naive T': 'T/NK', 'CD8 T': 'T/NK', 'T activated': 'T/NK', 'NK': 'T/NK'}
LIN_COL = {'myeloid': '#c0392b', 'B': '#7d3c98', 'T/NK': '#1e8449'}
L1_FLOOR = 0.015  # residual |ΔA| left by Adam + L1 (not a proximal method); see README


def fig_lambda(runs, out):
    def emd(name):
        r = runs.loc[runs.run_name == name, 'mean_test_emd']
        if r.empty:
            raise KeyError(name)
        return float(r.iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2), gridspec_kw={'hspace': 0.55, 'wspace': 0.18})
    sweeps = [
        ('McCauley, fold 0 (4 cell types)', 'mccauley_m5_f0_edgeonly_lam{}_s{}', ['1e-1', '3e-2', '1e-2', '1e-3', '1e-4', '1e-5', '1e-6'],
         ['1e-1', '1e-2', '1e-3', '1e-4'], 'mccauley_m5_f0_scLEMBAS_s888', 'mccauley_m5_f0_nocontext_s888'),
        ('Kang, fold 0 (10 cell types)', 'kang_f0_edgeonly_lam{}_s{}', ['1e+0', '1e-1', '1e-2', '1e-3', '1e-4'],
         [], 'kang_f0_scLEMBAS_s888_existing', 'kang_f0_nocontext_s888'),
    ]
    for ax, (title, pat, lams, lams777, stock, nobias), letter in zip(axes[0], sweeps, 'ab'):
        x = [float(l) for l in lams]; y = [emd(pat.format(l, 888)) for l in lams]
        ax.plot(x, y, '-o', color=EDGE, lw=2, ms=5, label='Edge-only (seed 888)')
        if lams777:
            ax.plot([float(l) for l in lams777], [emd(pat.format(l, 777)) for l in lams777], 'o', mfc='white',
                    mec=EDGE, mew=2, ms=8, label='Edge-only (seed 777)')
        for name, col, lab in [(stock, STOCK, 'Stock scLEMBAS'), (nobias, NOBIAS, 'No bias')]:
            v = emd(name); ax.axhline(v, ls='--', color=col, lw=1.6)
            ax.annotate(f'{lab} {v:.2f}', (1.0, v), xycoords=('axes fraction', 'data'), ha='right', va='bottom',
                        color=col, fontsize=10)
        i = int(np.argmin(y)); ax.annotate(f'best {y[i]:.2f}', (x[i], y[i]), textcoords='offset points',
                                           xytext=(0, 9), ha='center', color=EDGE, fontsize=10)
        ax.set_xscale('log'); ax.invert_xaxis()
        ax.set_xlabel('λ (stronger penalty to the left)'); ax.set_ylabel('Held-out EMD (lower is better)')
        ax.set_title(title, loc='left', fontweight='bold'); ax.legend(frameon=False, fontsize=9)
        ax.text(-0.1, 1.04, letter, transform=ax.transAxes, fontsize=20, fontweight='bold')
        ax.grid(axis='y', color='#e5e5e5'); ax.spines[['top', 'right']].set_visible(False)

    folds = [('McCauley', 'mccauley_m5_f{}_edgeonly_lam1e-4_s888', 'mccauley_m5_f{}_scLEMBAS_s888', '1e-4'),
             ('Kang', 'kang_f{}_edgeonly_lam1e-1_s888', 'kang_f{}_scLEMBAS_s888_existing', '0.1')]
    for ax, (ds, epat, spat, lam), letter in zip(axes[1], folds, 'cd'):
        e = np.array([emd(epat.format(f)) for f in range(5)]); s = np.array([emd(spat.format(f)) for f in range(5)])
        yy = np.arange(5)[::-1]
        for yi, ei, si in zip(yy, e, s):
            ax.plot([ei, si], [yi, yi], color='#c8c8c0', lw=4, zorder=1)
            d = ei - si
            ax.annotate(f'{d:+.2f}', (max(ei, si), yi), textcoords='offset points', xytext=(8, 0), va='center',
                        color=EDGE if d < 0 else '#444444', fontsize=10)
        ax.scatter(e, yy, color=EDGE, s=70, zorder=3, label=f'Edge-only (λ={lam})')
        ax.scatter(s, yy, color=STOCK, s=70, zorder=3, label='Stock scLEMBAS')
        lo, hi = min(e.min(), s.min()), max(e.max(), s.max()); ax.set_xlim(lo - 1.5, hi + 2.5)
        ax.set_yticks(yy, [f'Fold {f}' for f in range(5)])
        ax.set_title(f'{ds} (best λ = {lam})\nmean: edge-only {e.mean():.2f}, stock {s.mean():.2f}', loc='left', fontweight='bold')
        ax.set_xlabel('Held-out EMD (lower is better); label = edge-only minus stock')
        ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=2)
        ax.text(-0.1, 1.04, letter, transform=ax.transAxes, fontsize=20, fontweight='bold')
        ax.grid(axis='x', color='#e5e5e5'); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(os.path.join(out, 'fig_lambda_combined.png'), dpi=200, bbox_inches='tight'); plt.close(fig)


def kang_deltaA(results):
    """ΔA + b_cat (summary json) and edge-only (recomputed from the per-edge table), Kang fold 0."""
    bias = json.load(open(os.path.join(results, 'deltaA', 'kang_f0_deltaA_lam1e-1_summary.json')))
    edge = deltaA_stats(os.path.join(results, 'deltaA', 'kang_f0_edgeonly_delta_A_edges.csv.gz'))
    bias_cos = pd.DataFrame(bias['cosine'], index=bias['cell_types'], columns=bias['cell_types'])
    return pd.Series(bias['max_abs_dA']), bias_cos, edge['max_abs_dA'], edge['cosine']


def fig_magnitude(results, out):
    bmax, _, emax, _ = kang_deltaA(results)
    x = np.arange(len(KANG_ORDER)); w = 0.4
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.bar(x - w / 2, bmax[KANG_ORDER], w, color=BIAS, label=r'$\Delta A$ + $b_{\mathrm{cat}}$')
    ax.bar(x + w / 2, emax[KANG_ORDER], w, color=EDGE, label=r'Edge-only ($\Delta A$, no $b_{\mathrm{cat}}$)')
    ax.axhline(L1_FLOOR, ls='--', color='#333333', lw=0.8)
    ax.set_xticks(x, KANG_ORDER, rotation=45, ha='right', fontsize=6.5)
    ax.set_ylabel(r'max $|\Delta A(c)|$', fontsize=7); ax.tick_params(axis='y', labelsize=6.5)
    ax.legend(frameon=False, fontsize=6.5); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(os.path.join(out, 'fig_deltaA_magnitude.pdf'), bbox_inches='tight'); plt.close(fig)


def fig_cosine(results, out):
    _, bcos, _, ecos = kang_deltaA(results)
    labels = [KANG_SHORT.get(c, c) for c in KANG_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={'wspace': 0.35})
    for ax, (title, C) in zip(axes, [(r'$\Delta A$ + bias', bcos), ('Edge-only', ecos)]):
        M = C.loc[KANG_ORDER, KANG_ORDER].values
        shown = M.copy(); np.fill_diagonal(shown, np.nan)
        ax.imshow(shown, cmap='Blues', vmin=0, vmax=1)
        for i in range(len(M)):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color='#2a5caa'))
            for j in range(len(M)):
                if i != j:
                    ax.text(j, i, f'{M[i, j]:.2f}'.lstrip('0').replace('-.', '-.'), ha='center', va='center', fontsize=5.5)
        ax.set_xticks(range(len(labels)), labels, rotation=60, ha='left', fontsize=6); ax.xaxis.tick_top()
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        for k, c in enumerate(KANG_ORDER):
            col = LIN_COL[LINEAGE[c]]
            ax.add_patch(plt.Rectangle((-0.75, k - 0.5), 0.2, 1, color=col, clip_on=False))
            ax.add_patch(plt.Rectangle((k - 0.5, -0.75), 1, 0.2, color=col, clip_on=False))
        ax.set_title(title, fontweight='bold', fontsize=9, pad=42)
        ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    fig.savefig(os.path.join(out, 'fig_deltaA_cosine.pdf'), bbox_inches='tight'); plt.close(fig)


def fig_parse(results, out):
    st = deltaA_stats(os.path.join(results, 'deltaA', 'parse_f0_edgeonly_delta_A_edges.csv.gz'))['max_abs_dA']
    order = ['CD14 Mono', 'CD16 Mono', 'cDC', 'pDC', 'B Naive', 'B Intermediate/Memory', 'CD4 Naive', 'CD4 Memory', 'Treg',
             'CD8 Naive', 'CD8 Memory', 'MAIT', 'NKT', 'NK', 'NK CD56bright']
    order = [c for c in order if c in st.index] + [c for c in st.index if c not in order]
    kang_edge_max = kang_deltaA(results)[2].max()
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.bar(range(len(order)), st[order], color='#c87533', width=0.65)
    ax.axhline(kang_edge_max, ls=':', color='#c87533', lw=1.5)
    ax.text(len(order) - 0.6, kang_edge_max - 0.004, f'Kang edge-only max: {kang_edge_max:.2f}', ha='right', va='top', color='#c87533')
    ax.axhline(L1_FLOOR, ls='--', color='#2a5caa', lw=1.5)
    ax.text(len(order) - 0.6, L1_FLOOR + 0.003, f'Kang ΔA + bias ≈ {L1_FLOOR} (L1 floor)', ha='right', va='bottom', color='#2a5caa')
    ax.set_xticks(range(len(order)), [o.replace('B Intermediate/Memory', 'B Int/Mem') for o in order], rotation=45, ha='right')
    ax.set_title('Parse edge-only: largest |ΔA| per cell type', loc='left', fontweight='bold')
    ax.grid(axis='y', color='#e5e5e5'); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False)
    fig.savefig(os.path.join(out, 'fig_parse_deltaA.png'), dpi=200, bbox_inches='tight'); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='paper_results')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, 'figures'); os.makedirs(out, exist_ok=True)
    runs = pd.read_csv(os.path.join(a.results, 'runs_summary.csv'))
    fig_lambda(runs, out); fig_magnitude(a.results, out); fig_cosine(a.results, out); fig_parse(a.results, out)
    print('figures written to', out)


if __name__ == '__main__':
    main()
