"""CPU tests for the node-gain control, the context-off ablation and the ΔA-aware prediction."""

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import torch

from scLEMBAS.predict import get_prediction
from sclembas_celltype import SignalingModelDeltaA, get_prediction_edge, context_disabled
from test_edge_model_smoke import (BIONET_PARAMS, SEED, batch_tensors, build, make_synthetic_data,
                                   make_trainer, run_forward)


@pytest.fixture(autouse=True)
def _no_cuda_cleanup(monkeypatch):
    # upstream utils.clear_memory calls torch.cuda.ipc_collect, which raises without a GPU
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(torch.cuda, 'ipc_collect', lambda: None)


def build_node_gain(lam=1e-3):
    net, X_in, y_out, expr, obs = make_synthetic_data()
    mod = SignalingModelDeltaA(net=net, X_in=X_in, y_out=y_out, expr=expr, covariates=obs.copy(),
                               categorical_covariate_keys=['cell_type'], projection_amplitude_in=10,
                               bionet_params=dict(BIONET_PARAMS), seed=SEED, cell_type_key='cell_type',
                               delta_A_lambda_L1=lam, context_type='node_gain')
    return mod, obs


def test_node_gain_zero_matches_upstream_and_param_count():
    up, obs = build(delta=False)
    ng, _ = build_node_gain()
    sn = ng.signaling_network
    assert sn.delta_A is None and sn.node_gain is not None
    extra = sum(p.numel() for p in ng.parameters()) - sum(p.numel() for p in up.parameters())
    assert extra == sn.n_cell_types * sn.n_network_nodes
    X, cov, expr = batch_tensors(up, obs)
    torch.testing.assert_close(run_forward(ng, X, cov, expr)[0], run_forward(up, X, cov, expr)[0],
                               rtol=0, atol=1e-6)


def test_node_gain_is_row_scaling():
    ng, obs = build_node_gain()
    sn = ng.signaling_network
    with torch.no_grad():
        sn.node_gain.normal_(0, 0.3)
    cts = torch.arange(sn.n_cell_types)
    W = sn.effective_weights(cts)                                  # (C, V, V)
    expected = (1 + sn.node_gain).unsqueeze(2) * sn.weights.unsqueeze(0)  # diag(1+γ_c) A
    torch.testing.assert_close(W, expected, rtol=1e-6, atol=1e-7)
    # L1 acts on γ
    losses = sn.L1_reg(bias_global=torch.tensor(0.0))
    torch.testing.assert_close(losses['delta_A_L1_loss'], 1e-3 * sn.node_gain.abs().sum())


def test_context_disabled_equals_shared_A():
    mod, obs = build()
    up, _ = build(delta=False)
    with torch.no_grad():
        mod.signaling_network.delta_A.normal_(0, 0.05)
    X, cov, expr = batch_tensors(mod, obs)
    with context_disabled(mod):
        Y_off = run_forward(mod, X, cov, expr)[0]
    Y_on = run_forward(mod, X, cov, expr)[0]
    torch.testing.assert_close(Y_off, run_forward(up, X, cov, expr)[0], rtol=0, atol=1e-6)
    assert not torch.allclose(Y_on, Y_off)
    assert mod.signaling_network._context_disabled is False


def _tf_adata(mod, obs):
    ad = sc.AnnData(X=mod.y_out.loc[obs.index].values.astype(np.float32), obs=obs.copy())
    ad.var_names = list(mod.y_out.columns)
    ad.obs['ligand'] = pd.Categorical(ad.obs['ligand'])
    ad.obs['condition'] = ad.obs['cell_type'].astype(str) + '^' + ad.obs['ligand'].astype(str)
    return ad


def test_prediction_helper_matches_upstream_without_delta():
    # For a model without ΔA, the helper must reproduce upstream get_prediction exactly.
    up, obs = build(delta=True, use_delta_A=False)
    ad = _tf_adata(up, obs)
    test = ad.obs_names[(ad.obs.condition == 'club^LIG1').values].tolist()
    train = [c for c in ad.obs_names if c not in test]
    kw = dict(train_cells=train, test_cells=test, tf_adata=ad, cat_col='cell_type', pert_col='ligand',
              ctrl_pert='CTRL', counterfactual='perturbation')
    torch.manual_seed(0)
    ref = get_prediction(mod=up, **kw)
    torch.manual_seed(0)
    ours = get_prediction_edge(mod=up, **kw)
    np.testing.assert_allclose(ours.X, ref.X, rtol=1e-5, atol=1e-6)
    assert list(ours.var_names) == list(ref.var_names)
    assert (ours.obs['condition'].values == ref.obs['condition'].values).all()


def test_node_gain_training_runs():
    mod, obs = build_node_gain(lam=1e-4)
    mod.input_layer.weights.requires_grad = False
    mod.signaling_network.prescale_weights(target_radius=0.9)
    trainer = make_trainer(mod, obs)
    trainer.train_model(verbose=False)
    sn = trainer.mod.signaling_network
    assert torch.count_nonzero(sn.node_gain) > 0 and torch.isfinite(sn.node_gain).all()
