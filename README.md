# scLEMBAS-cell-type

Do cell types differ in how strongly signaling proteins act on each other (edges), or only in
how active those proteins are (nodes)? This project adds sparse, cell-type-specific edge
adjustments ΔA(c) to scLEMBAS and tests whether they improve prediction of held-out
cell type × ligand conditions. See `CLAUDE.md` for the full design and plan.

## Upstream pin

scLEMBAS, https://github.com/hmbaghdassarian/scLEMBAS, commit
`32d362bdba28d2ca68f4d88571e00a09e585cde4`. The upstream package is used as-is; nothing in it
is edited.

```bash
git clone https://github.com/hmbaghdassarian/scLEMBAS.git
cd scLEMBAS && git checkout 32d362b && pip install -e . && cd ..
pip install -e .   # this repository
```

## Model

The only change to scLEMBAS is in the steady-state update:

```
upstream:  h_t = σ( A · h_{t-1}           + x + b_global + b_cat(c) )
this repo: h_t = σ( (A + ΔA(c)) · h_{t-1} + x + b_global + b_cat(c) )
```

| File | Contents |
|---|---|
| `src/sclembas_celltype/edge_model.py` | `BioNetSCDeltaA` (subclass of upstream `BioNetSC`) and `SignalingModelDeltaA` (subclass of `SignalingModel`) |
| `src/sclembas_celltype/train_edge_model.py` | `TrainSCDeltaA`, upstream `TrainSC` with a relaxed type check and one extra log column |
| `src/sclembas_celltype/predict_edge_model.py` | `get_prediction_edge` (prediction through the model's own forward pass, so ΔA is used) and `context_disabled` (evaluation-time ΔA knockout) |
| `tests/test_edge_model_smoke.py` | CPU tests on synthetic data, including exact equivalence to upstream when ΔA = 0 |
| `tests/test_node_gain_and_predict.py` | node-gain control, context-off ablation, and equality of `get_prediction_edge` with upstream `get_prediction` for a model without ΔA |
| `scripts/kang_edge_run.py` | train + score one Kang run from a YAML config, reusing the authors' `Kang_utils.initialize_mod_and_trainer` unchanged |
| `scripts/make_kang_configs.py`, `scripts/run_queue.sh` | write one config per run and run a queue N at a time |
| `scripts/analyze_kang_edge.py` | held-out EMD per variant, paired tests vs scLEMBAS, and ΔA summaries per cell type |

`context_type='node_gain'` gives the node-level control σ((1 + γ_c) ⊙ (A·h) + …), i.e.
ΔA(c) = diag(γ_c)·A: every incoming edge of a node is scaled by one cell-type factor
(C × V parameters instead of C × E). It replaces the "larger b_cat" control in CLAUDE.md,
which adds no representational capacity because b_cat(c) is already a free vector per cell type.

Use `SignalingModelDeltaA` and `TrainSCDeltaA` wherever the upstream notebooks use
`SignalingModel` and `TrainSC`, with three extra model arguments: `cell_type_key`,
`delta_A_lambda_L1` (λ) and the ablation switches `use_delta_A` / `use_cat_bias`.

## Tests

```bash
PYTHONPATH=/path/to/scLEMBAS:src pytest -q tests/
```

## Known limitations of this first version

- **Prediction.** Upstream `scLEMBAS.predict.run_prediction` re-implements the RNN with the
  shared `A` only instead of calling the model. With its default `check_forward=True` it
  raises an assertion once ΔA ≠ 0 (good: it fails loudly). Do not set `check_forward=False`
  for the edge model, and do not use its `remove_type` options other than `'none'`; both
  would silently drop ΔA. A ΔA-aware prediction helper is still to be written.
- **Exact zeros.** The L1 penalty is optimized with Adam (as upstream does for `A`), which
  drives ΔA entries toward zero but does not set them exactly to zero. The sparsity metric
  therefore needs a threshold (or a proximal step, which would be a separate experiment).
- **Stability.** The McCauley configuration sets `spectral_loss_factor = 0`, so nothing
  except the L1 penalty bounds the spectral radius of A + ΔA(c). The logged
  `spectral_radius` uses each cell's own A + ΔA(c); watch it, and the logged `rnn_iter_t`.
- **Shuffled-label ΔA control** is not implemented yet. ΔA must be indexed by a shuffled
  label while b_cat, the discriminators and the per-condition loss keep the true label, and
  upstream passes a single cell-type index to all of them, so this needs a change to the
  trainer's data path.
