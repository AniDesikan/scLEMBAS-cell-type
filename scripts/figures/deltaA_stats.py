"""Per-cell-type summaries of a learned ΔA(c) table (delta_A_edges.csv.gz written by the run scripts).

  max_abs_dA[c]   max over edges of |ΔA(c)|
  L1[c]           sum over edges of |ΔA(c)|
  n_above_0.01[c] number of edges with |ΔA(c)| > 0.01
  cosine          cosine similarity between the ΔA(c) vectors of every pair of cell types

Usage: python scripts/figures/deltaA_stats.py <delta_A_edges.csv.gz>
"""
import sys

import numpy as np
import pandas as pd


def deltaA_stats(path):
    d = pd.read_csv(path)
    P = d.pivot_table(index=['source', 'target'], columns='cell_type', values='delta_A').fillna(0.0)
    X = P.values
    n = np.linalg.norm(X, axis=0)
    cos = pd.DataFrame(X.T @ X / np.outer(n, n), index=P.columns, columns=P.columns)
    return {'max_abs_dA': P.abs().max(), 'L1': P.abs().sum(), 'n_above_0.01': (P.abs() > 0.01).sum(), 'cosine': cos}


if __name__ == '__main__':
    s = deltaA_stats(sys.argv[1])
    print(pd.DataFrame({k: s[k] for k in ('max_abs_dA', 'L1', 'n_above_0.01')}).round(4).to_string())
    print('\ncosine similarity\n', s['cosine'].round(3).to_string())
