"""Write one YAML config per Kang run (CLAUDE.md: one config per experiment).

    python scripts/make_kang_configs.py --lambdas 1e-4 1e-3 1e-2 --main_lambda 1e-3

Run plan (fold indices 0-4 are the published splits; fold 0 is the λ-selection fold):
  * fold 0: ΔA at every λ in --lambdas, node gain at --main_lambda
  * folds 1-4: ΔA and node gain at --main_lambda
  * folds 0-4: score the existing upstream scLEMBAS models (eval_existing)
  * folds 0-4: scLEMBAS retrained through this code with seed 889 (seed-to-seed noise)
  * fold 0: edge only (ΔA at --main_lambda, no b_cat) and no context (no ΔA, no b_cat)
"""
import argparse
import os

import yaml

BASE = {
    'dataset': 'Kang',
    'sclembas_path': '~/sclembas_rep/scLEMBAS',
    'kang_notebook_dir': '~/sclembas_rep/work_notebooks/Kang_2017',
    'out_dir': '~/sclembas_rep/edge_results',
    'notes': 'All other hyperparameters: Kang_utils.initialize_mod_and_trainer at scLEMBAS 32d362b',
}


def lam_tag(lam):
    return f'{lam:.0e}'.replace('-0', '-')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lambdas', type=float, nargs='+', required=True)
    ap.add_argument('--main_lambda', type=float, required=True)
    ap.add_argument('--node_gain_lambda', type=float, default=None,
                    help='λ for node gain (default: --main_lambda)')
    ap.add_argument('--existing_trainer_pattern',
                    default='~/sclembas_rep/data/processed/Kang_fold{fold}trainer_actual.pickle')
    ap.add_argument('--outdir', default='configs/kang')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    ng_lam = args.main_lambda if args.node_gain_lambda is None else args.node_gain_lambda

    runs = []
    for fold in range(5):
        runs.append(dict(variant='eval_existing', fold=fold, seed=888, lambda_L1=0.0,
                         existing_trainer=args.existing_trainer_pattern.format(fold=fold),
                         run_name=f'kang_f{fold}_scLEMBAS_s888_existing', priority=0))
    for lam in args.lambdas:
        runs.append(dict(variant='delta_A', fold=0, seed=888, lambda_L1=lam,
                         run_name=f'kang_f0_deltaA_lam{lam_tag(lam)}_s888',
                         priority=1 if lam == args.main_lambda else 2))
    runs.append(dict(variant='node_gain', fold=0, seed=888, lambda_L1=ng_lam,
                     run_name=f'kang_f0_nodegain_lam{lam_tag(ng_lam)}_s888', priority=1))
    runs.append(dict(variant='edge_only', fold=0, seed=888, lambda_L1=args.main_lambda,
                     run_name=f'kang_f0_edgeonly_lam{lam_tag(args.main_lambda)}_s888', priority=1))
    runs.append(dict(variant='no_context', fold=0, seed=888, lambda_L1=0.0,
                     run_name='kang_f0_nocontext_s888', priority=1))
    for fold in range(1, 5):
        for variant, tag, lam in (('delta_A', 'deltaA', args.main_lambda), ('node_gain', 'nodegain', ng_lam)):
            runs.append(dict(variant=variant, fold=fold, seed=888, lambda_L1=lam,
                             run_name=f'kang_f{fold}_{tag}_lam{lam_tag(lam)}_s888', priority=3))
    for fold in range(5):
        runs.append(dict(variant='scLEMBAS', fold=fold, seed=889, lambda_L1=0.0,
                         run_name=f'kang_f{fold}_scLEMBAS_s889', priority=4))

    for r in runs:
        cfg = {**BASE, **r}
        with open(os.path.join(args.outdir, r['run_name'] + '.yaml'), 'w') as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    # queue file: training runs ordered by priority (eval_existing runs are cheap, run first)
    with open(os.path.join(args.outdir, 'queue.txt'), 'w') as f:
        for r in sorted(runs, key=lambda r: r['priority']):
            f.write(os.path.join(args.outdir, r['run_name'] + '.yaml') + '\n')
    print(f'wrote {len(runs)} configs to {args.outdir}')


if __name__ == '__main__':
    main()
