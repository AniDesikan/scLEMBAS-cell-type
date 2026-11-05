"""
CPU smoke tests for the ΔA(c) edge model on a small synthetic dataset.

These tests check correctness of the implementation, not biology:

  1. With ΔA = 0 the edge model is numerically identical to upstream scLEMBAS.
  2. The edge-list (gather / scatter) computation of (A + ΔA(c)) · h equals the dense one.
  3. The sign penalty is applied to A + ΔA(c).
  4. The L1 penalty equals λ · Σ_c ||ΔA(c)||_1.
  5. The ablation switches add or remove exactly the expected parameters.
  6. The upstream training loop runs end to end with the edge model (both training phases),
     ΔA moves away from zero, and the topology mask still holds.

Run from the repository root with the pinned upstream on the path, e.g.
    PYTHONPATH=/path/to/scLEMBAS:src pytest -q tests/test_edge_model_smoke.py
"""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scLEMBAS.model.scl import SignalingModel
from sclembas_celltype import SignalingModelDeltaA, TrainSCDeltaA

SEED = 888
CELL_TYPES = ['basal', 'club', 'goblet']
LIGANDS = ['LIG1', 'LIG2']
TFS = ['TF1', 'TF2', 'TF3', 'TF4']
N_GENES = 12
N_INTERMEDIATE = 10
CELLS_PER_CONDITION = 12


# --------------------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------------------
def make_synthetic_data(seed: int = SEED):
    """A small random signaling network and single-cell dataset in upstream's input format."""
    rng = np.random.default_rng(seed)
    intermediates = [f'P{i}' for i in range(N_INTERMEDIATE)]

    # Edges: each ligand -> 3 intermediates; random intermediate -> intermediate edges
    # (cycles allowed); each TF receives 2 edges from intermediates.
    edges = set()
    for lig in LIGANDS:
        for p in rng.choice(intermediates, 3, replace=False):
            edges.add((lig, p))
    for _ in range(18):
        a, b = rng.choice(intermediates, 2, replace=False)
        edges.add((a, b))
    for tf in TFS:
        for p in rng.choice(intermediates, 2, replace=False):
            edges.add((p, tf))
    edges = sorted(edges)

    # Upstream requires mode_of_action values to be exactly {-1, 0.1, 1}
    # (inhibiting, unknown, stimulating); guarantee all three occur.
    moa = rng.choice([1, 1, 1, -1, 0.1], len(edges)).astype(float)
    moa[0], moa[1], moa[2] = 1, -1, 0.1
    net = pd.DataFrame(edges, columns=['source', 'target'])
    net['mode_of_action'] = moa

    # Cells: every cell type x (control + each ligand)
    rows = []
    for ct in CELL_TYPES:
        for lig in ['CTRL'] + LIGANDS:
            for _ in range(CELLS_PER_CONDITION):
                rows.append((ct, lig))
    obs = pd.DataFrame(rows, columns=['cell_type', 'ligand'])
    obs.index = [f'cell{i}' for i in range(len(obs))]
    obs['cell_type'] = pd.Categorical(obs['cell_type'], categories=CELL_TYPES)

    X_in = pd.get_dummies(obs['ligand']).astype(int).drop(columns='CTRL')
    y_out = pd.DataFrame(rng.normal(0, 0.3, (len(obs), len(TFS))), index=obs.index, columns=TFS)
    expr = pd.DataFrame(rng.normal(0, 1, (len(obs), N_GENES)), index=obs.index,
                        columns=[f'G{i}' for i in range(N_GENES)])
    return net, X_in, y_out, expr, obs


BIONET_PARAMS = {'target_steps': 100, 'max_steps': 120, 'exp_factor': 50, 'tolerance': 1e-5, 'leak': 1e-2,
                 'cat_max_norm': 100,
                 'vae_batch_momentum': 0.01, 'vae_layer_norm': False, 'vae_dropout_rate': 0.0,
                 'vae_activation_fn': nn.LeakyReLU, 'vae_n_hidden_nodes': [16], 'vae_var_min': 1e-4}


def build(delta=True, use_delta_A=True, use_cat_bias=True, lam=1e-3):
    net, X_in, y_out, expr, obs = make_synthetic_data()
    common = dict(net=net, X_in=X_in, y_out=y_out, expr=expr, covariates=obs.copy(),
                  categorical_covariate_keys=['cell_type'], projection_amplitude_in=10,
                  bionet_params=dict(BIONET_PARAMS), seed=SEED)
    if not delta:
        return SignalingModel(**common), obs
    return SignalingModelDeltaA(**common, cell_type_key='cell_type', delta_A_lambda_L1=lam,
                                use_delta_A=use_delta_A, use_cat_bias=use_cat_bias), obs


def batch_tensors(mod, obs):
    X = mod.df_to_tensor(mod.X_in)
    cov = mod.signaling_network.covariates_to_tensor(obs.index)
    expr = mod.df_to_tensor(mod.expr)
    return X, cov, expr


def run_forward(mod, X, cov, expr):
    mod.eval()
    torch.manual_seed(0)  # the encoder samples b_global; fix the draw so two models are comparable
    with torch.no_grad():
        return mod(X, cov, expr)


# --------------------------------------------------------------------------------------
# 1. ΔA = 0 reproduces upstream exactly
# --------------------------------------------------------------------------------------
def test_zero_delta_matches_upstream():
    up, obs = build(delta=False)
    ours, _ = build(delta=True)

    # identical upstream parameters (the only extra parameter is ΔA)
    up_params = dict(up.named_parameters())
    our_params = dict(ours.named_parameters())
    assert set(our_params) - set(up_params) == {'signaling_network.delta_A'}
    for name, p in up_params.items():
        assert torch.equal(p, our_params[name]), name
    assert torch.count_nonzero(ours.signaling_network.delta_A) == 0

    X, cov, expr = batch_tensors(up, obs)
    Y_up, Yfull_up, _ = run_forward(up, X, cov, expr)
    Y_ours, Yfull_ours, _ = run_forward(ours, X, cov, expr)
    torch.testing.assert_close(Y_ours, Y_up, rtol=0, atol=1e-6)
    torch.testing.assert_close(Yfull_ours, Yfull_up, rtol=0, atol=1e-6)

    # regularizers also reduce to upstream
    sn_up, sn_ours = up.signaling_network, ours.signaling_network
    torch.testing.assert_close(sn_ours.sign_regularization(100.0), sn_up.sign_regularization(100.0))
    assert sn_ours.count_sign_mismatch() == sn_up.count_sign_mismatch()
    loss_up, sr_up = sn_up.get_SS_loss(Yfull_up, spectral_loss_factor=1e-5, track_spectral_radius=True)
    loss_ours, sr_ours = sn_ours.get_SS_loss(Yfull_ours, spectral_loss_factor=1e-5, track_spectral_radius=True)
    assert sr_ours == pytest.approx(sr_up, rel=1e-5)
    torch.testing.assert_close(loss_ours, loss_up)


# --------------------------------------------------------------------------------------
# 2. Edge-list computation equals the dense matrix computation
# --------------------------------------------------------------------------------------
def test_gather_scatter_matches_dense():
    mod, obs = build()
    sn = mod.signaling_network
    with torch.no_grad():
        sn.delta_A.normal_(0, 0.05)

    X, cov, expr = batch_tensors(mod, obs)
    _, Y_full, (bias_global, _, _) = run_forward(mod, X, cov, expr)

    # Recompute equation (2) with one explicit dense V x V matrix per cell, reusing the
    # same b_global draw.
    with torch.no_grad():
        X_full = mod.input_layer(X)
        X_bias = X_full.T + bias_global.T + sn._categorical_bias(X_full, cov)  # (V, B)
        W = sn.effective_weights(cov[:, sn.cell_type_col])                    # (B, V, V)
        h = torch.zeros_like(X_bias)
        for t in range(sn.bionet_params['max_steps']):
            h_old = h
            Ah = torch.einsum('bij,jb->ib', W, h)                            # (A + ΔA(c_b)) h_b
            h = sn.activation(Ah + X_bias, sn.bionet_params['leak'])
            if (t % 10 == 0) and (t > 20) and torch.max(torch.abs(h - h_old)) < sn.bionet_params['tolerance']:
                break
    torch.testing.assert_close(Y_full, h.T, rtol=1e-5, atol=1e-6)

    # the dense matrix is nonzero only on prior edges, i.e. ΔA created no edges
    off_edge = sn.mask.unsqueeze(0).expand_as(W)
    assert torch.all(W[off_edge] == 0)

    # and cell types really get different outputs
    assert not torch.allclose(W[0], W[-1])


# --------------------------------------------------------------------------------------
# 3. Sign penalty acts on A + ΔA(c)
# --------------------------------------------------------------------------------------
def test_sign_penalty_on_sum():
    mod, _ = build()
    sn = mod.signaling_network
    lam = 2.0
    stim = torch.nonzero(sn.edge_MOA_signed == 1)[0].item()   # one stimulating edge
    A_e = sn.edge_values_A()[stim].item()                     # positive at init
    assert A_e > 0
    base = sn.sign_regularization(lam).item()                 # penalty from other edges (0 at init)

    with torch.no_grad():
        # cell type 1: A + ΔA < 0 on a stimulating edge -> penalized by |A + ΔA|
        sn.delta_A[1, stim] = -(A_e + 0.3)
        # cell type 2: ΔA alone is negative but A + ΔA stays positive -> NOT penalized
        sn.delta_A[2, stim] = -0.5 * A_e
    expected = base + lam * 0.3 / sn.n_cell_types              # mean over cell types
    assert sn.sign_regularization(lam).item() == pytest.approx(expected, rel=1e-5)
    mismatch = sn.get_sign_mistmatch_edges()
    assert mismatch[1, stim] == 1 and mismatch[0, stim] == 0 and mismatch[2, stim] == 0


# --------------------------------------------------------------------------------------
# 4. L1 penalty
# --------------------------------------------------------------------------------------
def test_delta_A_L1():
    lam = 0.01
    mod, _ = build(lam=lam)
    sn = mod.signaling_network
    with torch.no_grad():
        sn.delta_A.normal_()
    losses = sn.L1_reg(bias_global=torch.tensor(0.0))
    assert list(losses)[-1] == 'delta_A_L1_loss'
    expected = lam * sum(sn.delta_A[c].abs().sum() for c in range(sn.n_cell_types))
    torch.testing.assert_close(losses['delta_A_L1_loss'], expected)


# --------------------------------------------------------------------------------------
# 5. Ablation switches and parameter count
# --------------------------------------------------------------------------------------
def test_ablation_parameter_counts():
    edge, _ = build(use_delta_A=True)
    plain, _ = build(use_delta_A=False)
    n = lambda m: sum(p.numel() for p in m.parameters())
    sn = edge.signaling_network
    assert n(edge) - n(plain) == sn.n_cell_types * sn.n_edges
    assert plain.signaling_network.delta_A is None

    # "edge only": b_cat is not used, so its value cannot change the output
    edge_only, obs = build(use_cat_bias=False)
    X, cov, expr = batch_tensors(edge_only, obs)
    Y1, _, _ = run_forward(edge_only, X, cov, expr)
    with torch.no_grad():
        for emb in edge_only.signaling_network.cat_embeddings.values():
            emb.weight.add_(1.0)
    Y2, _, _ = run_forward(edge_only, X, cov, expr)
    torch.testing.assert_close(Y1, Y2)


# --------------------------------------------------------------------------------------
# 6. End-to-end training with the upstream loop
# --------------------------------------------------------------------------------------
def make_trainer(mod, obs, max_epochs=4, n_adversarial_start=2):
    disc = {'batch_momentum': None, 'layer_norm': False, 'spectral_norm': True, 'dropout_rate': 0.1,
            'activation_fn': nn.LeakyReLU, 'n_hidden_nodes': [8], 'optimizer': torch.optim.Adam,
            'discriminator_lambda_L2': 0, 'discriminator_penalty_weight': [0.1] * (max_epochs - n_adversarial_start),
            'bionet_activation': False, 'smooth_labels': True, 'epsilon_smooth': 0.1,
            'maximum_learning_rate': 1e-3, 'minimum_learning_rate': 1e-4, 'lr_restart_epoch': 1,
            'n_optimizer_resets': 0, 'lr_decay': 0.9, 'lr_restart_factor': 1, 'warmup_epochs': 0}
    hyper = {'max_epochs': max_epochs, 'maximum_learning_rate': 2e-3, 'minimum_learning_rate': 2e-4,
             'lr_restart_epoch': max_epochs, 'n_optimizer_resets': 0, 'lr_decay': 0.9, 'lr_restart_factor': 1,
             'warmup_epochs': 0, 'train_batch_size': 36, 'test_batch_size': 36, 'validation_batch_size': np.nan,
             'drop_last_batch': True,
             # McCauley regularization settings (McCauley_utils.py at 32d362b)
             'input_lambda_L2': 0, 'bn_weights_lambda_L2': 1e-7, 'bn_weights_lambda_L1': 0, 'moa_lambda_L1': 1e2,
             'uniform_lambda_L2': 0, 'uniform_min': -1, 'uniform_max': 1, 'adj_scaling_KL': 0,
             'adj_prior_mu': 0, 'adj_prior_sigma': 0.2, 'output_weights_lambda_L2': 1e-7,
             'output_bias_lambda_L2': 1e-7, 'spectral_loss_factor': 0, 'global_bias_lambda_L2': 0,
             'global_bias_lambda_L1': 0, 'cat_bias_lambda_L2': 5e-4, 'cat_bias_lambda_L1': 0,
             'n_probes_spectral': 5, 'power_steps_spectral': 5, 'subset_n_spectral': 5,
             'track_spectral_radius': True, 'network_noise_scale': 0.01, 'min_network_noise': 0.0025,
             'gradient_noise_scale': 1e-9, 'include_gradient_noise_vae': True,
             'include_gradient_noise_embedding': True, 'constant_gradient_noise': True,
             'prediction_loss_fn_scaler': 100}
    vae = {'prior_mu': 0, 'prior_sigma': 1, 'scaling_KL': 5e-3, 'lambda_l2': 1e-7, 'optimizer': torch.optim.Adam,
           'maximum_learning_rate': 5e-4, 'minimum_learning_rate': 5e-5, 'lr_restart_epoch': 1,
           'n_optimizer_resets': 0, 'lr_decay': 0.9, 'lr_restart_factor': 1, 'warmup_epochs': 0}
    contrastive = {'methods': [], 'lambda_scalers': []}
    cat_pert = {'regularization_scaler': 100, 'method': 'orthogonality', 'per_label': False,
                'include_adjacency': False, 'temperature': 0.1}
    return TrainSCDeltaA(mod=mod, prediction_optimizer=torch.optim.Adam,
                         prediction_loss_fn=torch.nn.MSELoss(reduction='mean'), per_condition_loss=True,
                         n_adversarial_start=n_adversarial_start, n_cat_discriminator_train=2,
                         n_pert_discriminator_train=2, gradient_ascent=True,
                         cat_discriminator_params=dict(disc), pert_discriminator_params=dict(disc),
                         vae_params=vae, hyper_params=hyper, contrastive_loss_params=contrastive,
                         cat_pert_params=cat_pert,
                         train_split={'train': list(obs.index), 'test': None, 'validation': None},
                         train_seed=SEED, n_track_test=None, n_track_validation=None,
                         n_eval_cells=np.nan, n_eval_bootstrap=np.nan)


def test_training_runs(monkeypatch):
    # Upstream contrastive_loss.py:384-385 (32d362b) calls torch.cuda.empty_cache() and
    # torch.cuda.ipc_collect() unconditionally; ipc_collect raises on a machine without an
    # NVIDIA driver. Make both no-ops for this CPU-only test. Not needed on the Spark.
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(torch.cuda, 'ipc_collect', lambda: None)

    mod, obs = build(lam=1e-4)
    mod.input_layer.weights.requires_grad = False          # as in the McCauley notebooks
    mod.signaling_network.prescale_weights(target_radius=0.9)
    trainer = make_trainer(mod, obs)

    # the trainer kept our class and optimizes ΔA
    sn = trainer.mod.signaling_network
    assert type(sn).__name__ == 'BioNetSCDeltaA'
    optimized = {id(p) for group in trainer.prediction_optimizer.param_groups for p in group['params']}
    assert id(sn.delta_A) in optimized

    out = trainer.train_model(verbose=False)
    sn = trainer.mod.signaling_network

    # ΔA learned something, nothing diverged, and A is still zero off the prior edges
    assert torch.count_nonzero(sn.delta_A) > 0
    assert torch.isfinite(sn.delta_A).all() and torch.isfinite(sn.weights).all()
    assert torch.all(sn.weights[sn.mask] == 0)

    # The logged statistics include the ΔA penalty column. Upstream builds this table with
    # columns=_stats_cols (which fails if a row has the wrong length) and then checks that the
    # logged loss components add up to the logged total loss (train.py:2246 at 32d362b), so
    # reaching this point already shows the new column is aligned with its values.
    stats = trainer.stats['train']
    assert 'sn_param_reg_delta_A_L1_loss' in stats.columns
    assert (stats['sn_param_reg_delta_A_L1_loss'].iloc[-1] > 0)


@pytest.mark.parametrize('use_delta_A', [True, False])
def test_training_runs_without_cat_bias(monkeypatch, use_delta_A):
    """'edge only' (ΔA, no b_cat) and 'no context' (neither) train with the upstream loop,
    and b_cat stays out of the output."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
        monkeypatch.setattr(torch.cuda, 'ipc_collect', lambda: None)
    mod, obs = build(lam=1e-4, use_delta_A=use_delta_A, use_cat_bias=False)
    mod.input_layer.weights.requires_grad = False
    mod.signaling_network.prescale_weights(target_radius=0.9)
    trainer = make_trainer(mod, obs)
    trainer.train_model(verbose=False)
    sn = trainer.mod.signaling_network
    assert torch.isfinite(sn.weights).all()
    if use_delta_A:
        assert torch.count_nonzero(sn.delta_A) > 0
    X, cov, expr = batch_tensors(trainer.mod, obs)
    trainer.mod.eval()
    Y1, _, _ = run_forward(trainer.mod, X, cov, expr)
    with torch.no_grad():
        for emb in sn.cat_embeddings.values():
            emb.weight.add_(1.0)
    Y2, _, _ = run_forward(trainer.mod, X, cov, expr)
    torch.testing.assert_close(Y1, Y2)
