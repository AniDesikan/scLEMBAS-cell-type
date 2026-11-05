"""
Train and evaluate one Kang model (one fold, one variant, one seed) from a YAML config.

Every hyperparameter comes from the authors' own `initialize_mod_and_trainer` in
notebooks/Kang_2017/Kang_utils.py (scLEMBAS 32d362b). This script swaps in the edge-model
classes and changes nothing else:

    Kang_utils.SignalingModel -> SignalingModelDeltaA (with cell_type_key, λ, variant)
    Kang_utils.TrainSC        -> TrainSCDeltaA

Variants (config key `variant`):
    scLEMBAS       use_delta_A=False: identical to upstream (control for code changes / seed)
    delta_A        free per-edge cell-type adjustment ΔA(c)        (proposed model)
    node_gain      per-node gain on incoming signal, ΔA(c) = diag(γ_c)·A  (node-level control)
    edge_only      ΔA(c) with b_cat(c) removed: ΔA is the only explicit cell-type channel
    no_context     shared A only, no b_cat(c) and no ΔA (reference for edge_only)
    eval_existing  no training: load an already trained upstream trainer pickle and score it
                   with the same prediction and EMD code (per-condition baseline numbers)

Outputs in <out_dir>/<run_name>/: config.yaml, run_info.json, emd_per_condition.csv,
train_stats.csv, model.pt, trainer.pickle and, for ΔA / node gain, delta_A_edges.csv.gz.

Usage (on the Spark):
    python scripts/kang_edge_run.py --config configs/kang/<run>.yaml
"""

import argparse
import functools
import json
import os
import subprocess
import sys
import time

import yaml


def git_hash(path):
    try:
        return subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--epochs', type=int, default=None,
                    help='override max_epochs (smoke/timing runs only; results are not valid)')
    ap.add_argument('--probe_grad', action='store_true',
                    help='only report |dL_pred/dΔA| on a few training batches, then exit')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for k in ('sclembas_path', 'kang_notebook_dir', 'out_dir', 'existing_trainer'):
        if cfg.get(k):
            cfg[k] = os.path.expanduser(cfg[k])
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(repo, 'src'))
    sys.path.insert(1, cfg['sclembas_path'])
    kang_dir = cfg['kang_notebook_dir']            # working copy of notebooks/Kang_2017
    sys.path.insert(1, kang_dir)
    sys.path.insert(1, os.path.dirname(kang_dir))  # notebook_utils.py

    import numpy as np
    import pandas as pd
    import torch
    from scLEMBAS import io
    from scLEMBAS.metrics import distances
    import Kang_utils                               # loads the Kang data at import
    from notebook_utils import get_split
    from sclembas_celltype import SignalingModelDeltaA, TrainSCDeltaA, get_prediction_edge, context_disabled

    fold, seed, variant = int(cfg['fold']), int(cfg['seed']), cfg['variant']
    lam = float(cfg.get('lambda_L1', 0.0))
    run_name = cfg['run_name']
    out = os.path.join(cfg['out_dir'], run_name)
    os.makedirs(out, exist_ok=True)
    if os.path.isfile(os.path.join(out, 'run_info.json')) and not args.probe_grad and args.epochs is None:
        print('already done:', out)
        return
    yaml.safe_dump(cfg, open(os.path.join(out, 'config.yaml'), 'w'))

    cat_col, pert_col = Kang_utils.cat_col, Kang_utils.pert_col
    tf_adata = Kang_utils.tf_adata
    split = get_split(fold=fold, author='Kang')
    t0 = time.time()

    if variant == 'eval_existing':
        trainer = io.read_pickled_object(cfg['existing_trainer'])
        mod = trainer.mod
        train_seconds = None
    else:
        Kang_utils.SignalingModel = functools.partial(
            SignalingModelDeltaA, cell_type_key=cat_col, delta_A_lambda_L1=lam,
            use_delta_A=(variant not in ('scLEMBAS', 'no_context')),
            use_cat_bias=(variant not in ('edge_only', 'no_context')),
            context_type=('node_gain' if variant == 'node_gain' else 'delta_A'))
        Kang_utils.TrainSC = TrainSCDeltaA
        mod, trainer = Kang_utils.initialize_mod_and_trainer(
            fold=fold, adversarial_penalty=True, randomize=False, seed=seed)
        if args.epochs is not None:
            trainer.hyper_params['max_epochs'] = args.epochs
        # efficiency option only; identical results (tests/test_dense_impl.py)
        if hasattr(mod.signaling_network, 'steady_state_impl'):
            mod.signaling_network.steady_state_impl = cfg.get('steady_state_impl', 'edge_list')

        if args.probe_grad:
            probe_gradients(mod, trainer, out)
            return

        mod = trainer.train_model(verbose=False)
        train_seconds = time.time() - t0
        torch.save(mod.state_dict(), os.path.join(out, 'model.pt'))
        io.write_pickled_object(trainer, os.path.join(out, 'trainer.pickle'))
        try:
            trainer.stats['train'].to_csv(os.path.join(out, 'train_stats.csv'))
        except Exception as e:  # logging only
            print('could not save train stats:', e)

    # ---------------- evaluation: held-out conditions, feature-space EMD ----------------
    # Upstream training and prediction disagree on the ligand name (replication issue 2):
    # the input node is IFNB1, the condition label is STIM. Relabel the column only.
    if 'IFNB1' in mod.X_in.columns:
        mod.X_in = mod.X_in.rename(columns={'IFNB1': 'STIM'})

    sn = mod.signaling_network
    modes = ['full']
    if getattr(sn, 'has_context', False):
        modes.append('context_off')
    rows = []
    for mode in modes:
        torch.manual_seed(seed)
        kwargs = dict(mod=mod, train_cells=split['train_barcodes'], test_cells=split['test_barcodes'],
                      tf_adata=tf_adata, cat_col=cat_col, pert_col=pert_col, ctrl_pert='CTRL',
                      counterfactual='perturbation', max_cells=5000)
        if mode == 'full':
            pred = get_prediction_edge(**kwargs)
        else:
            with context_disabled(mod):
                pred = get_prediction_edge(**kwargs)
        emd = distances.get_EMD_loss(tf_adata, pred)
        for cond, v in emd.items():
            rows.append({'run_name': run_name, 'fold': fold, 'variant': variant, 'lambda_L1': lam,
                         'seed': seed, 'mode': mode, 'condition': cond, 'emd': float(v)})
        if mode == 'full':
            pred.write_h5ad(os.path.join(out, 'predictions_test.h5ad'))
    pd.DataFrame(rows).to_csv(os.path.join(out, 'emd_per_condition.csv'), index=False)

    # ---------------- ΔA table ----------------
    if getattr(sn, 'has_context', False):
        labels = sorted(mod.node_idx_map, key=mod.node_idx_map.get)
        df = sn.delta_A_dataframe(labels)
        df.to_csv(os.path.join(out, 'delta_A_edges.csv.gz'), index=False)
        if sn.node_gain is not None:
            ct = sorted(sn.cat_mapper[sn.cell_type_key], key=sn.cat_mapper[sn.cell_type_key].get)
            pd.DataFrame(sn.node_gain.detach().cpu().numpy(), index=ct, columns=labels).to_csv(
                os.path.join(out, 'node_gain.csv.gz'))

    info = {'run_name': run_name, 'config': cfg, 'train_seconds': train_seconds,
            'total_seconds': time.time() - t0,
            'sclembas_commit': git_hash(cfg['sclembas_path']), 'repo_commit': git_hash(repo),
            'mean_test_emd': {m: float(np.mean([r['emd'] for r in rows
                                                if r['mode'] == m and r['condition'] != 'Mean EMD Loss']))
                              for m in modes},
            'epochs_override': args.epochs,
            'device': str(mod.device), 'torch': torch.__version__}
    json.dump(info, open(os.path.join(out, 'run_info.json' if args.epochs is None else 'smoke_info.json'), 'w'),
              indent=2)
    print(json.dumps(info['mean_test_emd']))


def probe_gradients(mod, trainer, out):
    """Typical size of the prediction-loss gradient on ΔA (training batches only).

    Used to put λ on a sensible scale without looking at any test condition: with an L1
    subgradient of λ, an entry can only move away from zero where |dL_pred/dΔA| exceeds λ.
    """
    import json
    import numpy as np
    import torch
    sn = mod.signaling_network
    p = sn.context_parameter()
    mags, A_mags = [], []
    mod.train()
    for b, (X_in_, y_out_, cov_, expr_) in enumerate(trainer.train_dataloader):
        if b >= 3:
            break
        X_in_, y_out_, cov_, expr_ = [t.to(mod.device) for t in (X_in_, y_out_, cov_, expr_)]
        mod.zero_grad()
        X_full = mod.input_layer(X_in_)
        Y_full, _, _ = sn.forward_no_bg(X_full=X_full, covariates_idx=cov_, expr=expr_)
        Y_hat = mod.output_layer(Y_full)
        loss = trainer.compute_loss(y_out_, Y_hat, X_in_, cov_) * trainer.hyper_params['prediction_loss_fn_scaler']
        loss.backward()
        g = p.grad.detach().abs()
        mags.append(g[g > 0].cpu().numpy())
        gA = sn.weights.grad.detach().abs()[sn.edge_target, sn.edge_source]
        A_mags.append(gA[gA > 0].cpu().numpy())
    mags, A_mags = np.concatenate(mags), np.concatenate(A_mags)
    q = [0.5, 0.9, 0.99, 0.999]
    res = {'n_nonzero_grad_entries': int(mags.size),
           'dL_dcontext_quantiles': dict(zip(map(str, q), np.quantile(mags, q).tolist())),
           'dL_dA_quantiles': dict(zip(map(str, q), np.quantile(A_mags, q).tolist()))}
    json.dump(res, open(os.path.join(out, 'grad_probe.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
