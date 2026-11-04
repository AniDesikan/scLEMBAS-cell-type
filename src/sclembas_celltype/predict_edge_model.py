"""
Prediction for the edge model.

Why this exists: upstream `scLEMBAS.predict.run_prediction` (32d362b) re-implements the
steady-state iteration with the shared A only, so it would silently drop ΔA(c). (With its
default `check_forward=True` it raises instead, because its result no longer matches the
model's own forward pass.)

`get_prediction_edge` keeps upstream's input construction (`setup_prediction`, unchanged) and
replaces only the forward pass: it calls the model itself. For a model without ΔA this gives
the same numbers as upstream `get_prediction(..., remove_type='none')`, because upstream's
`check_forward` asserts that its own loop equals the model's forward pass.
"""

from contextlib import contextmanager
from typing import Literal

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from scLEMBAS.predict import setup_prediction
from scLEMBAS import utilities as utils


@contextmanager
def context_disabled(mod):
    """Temporarily run the model without its cell-type edge adjustment (A only).

    Evaluation-time ablation: it shows how much a trained model relies on ΔA(c). It is not the
    same as a model trained without ΔA, which could compensate through b_cat.
    """
    sn = mod.signaling_network
    old = getattr(sn, '_context_disabled', False)
    sn._context_disabled = True
    try:
        yield mod
    finally:
        sn._context_disabled = old


def get_prediction_edge(mod, train_cells, test_cells, tf_adata,
                        cat_col: str, pert_col: str, ctrl_pert: str,
                        counterfactual: Literal['perturbation', 'category', None] = 'perturbation',
                        cat_counterfactual_map: dict = None,
                        predict_from_pert: str = None,
                        max_cells: int = 5000):
    """Counterfactual prediction through the model's own forward pass.

    Arguments are those of upstream `scLEMBAS.predict.get_prediction`; `remove_type` is not
    supported (use `context_disabled` for the ΔA ablation). Returns an AnnData of predicted TF
    activity with one row per source cell, `obs` as built by upstream `setup_prediction`.
    """
    expr, X_in, covariates_idx, obs = setup_prediction(
        mod=mod, train_cells=train_cells, test_cells=test_cells, tf_adata=tf_adata,
        cat_col=cat_col, pert_col=pert_col, ctrl_pert=ctrl_pert,
        counterfactual=counterfactual, cat_counterfactual_map=cat_counterfactual_map,
        predict_from_pert=predict_from_pert)

    mod.eval()
    preds = []
    with torch.inference_mode():
        for start in range(0, expr.shape[0], max_cells):
            sl = slice(start, start + max_cells)
            y_hat, _, _ = mod(X_in[sl], covariates_idx[sl], expr[sl])
            preds.append(y_hat.detach().cpu().numpy())
            utils.clear_memory()
    y = pd.DataFrame(np.concatenate(preds, axis=0))
    # same column labelling as upstream run_prediction (predict.py:380 at 32d362b)
    y.columns = sorted(mod.y_out.columns)
    obs = obs.copy()
    obs.index = obs.index.astype(str)
    y.index = obs.index
    return sc.AnnData(X=y, obs=obs)
