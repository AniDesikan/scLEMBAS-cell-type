# Cell-type-specific edge corrections for scLEMBAS

Code, configurations and result tables for the class project *Context-specific edge weights in
scLEMBAS*. The project asks whether cell types differ in how strongly signaling proteins act on each
other (edges) or only in how active those proteins are (nodes). It adds a sparse, cell-type-specific
correction ΔA(c) to the interaction matrix of scLEMBAS (Baghdassarian et al., bioRxiv 2026,
doi 10.64898/2026.07.20.739670) and compares it with the unmodified model on held-out
cell type × ligand conditions.

```
scLEMBAS:   h_t = σ( A·h_{t-1}           + x + b_global + b_cat(c) )
ΔA + bias:  h_t = σ( (A + ΔA(c))·h_{t-1} + x + b_global + b_cat(c) )
edge-only:  h_t = σ( (A + ΔA(c))·h_{t-1} + x + b_global )            loss += λ Σ_c ‖ΔA(c)‖₁
```

ΔA(c) is masked to the edges of the prior network, initialized at zero, and stored as a
(cell types × edges) tensor. Everything else (encoder, adversarial training, output layer,
hyperparameters) is the upstream code.

## Contents

| Path | Contents |
|---|---|
| `src/sclembas_celltype/` | The model: `SignalingModelDeltaA` and `BioNetSCDeltaA` (subclasses of upstream `SignalingModel` / `BioNetSC`), `TrainSCDeltaA`, and ΔA-aware prediction (`get_prediction_edge`, `context_disabled`). Upstream scLEMBAS is imported, never edited. |
| `tests/` | CPU tests on synthetic data, including exact equality with upstream when ΔA = 0 and equality of the dense and edge-list steady-state solvers. |
| `scripts/kang_edge_run.py`, `mccauley_edge_run.py`, `parse_edge_run.py` | Train and score one run from a YAML config. Each calls the authors' `initialize_mod_and_trainer` unchanged and swaps in the edge-model classes. |
| `scripts/run_queue.sh` | Run a list of configs, N at a time. |
| `configs/paper/` | One YAML per run reported in the paper (and the other runs made during the project), rebuilt from each run's recorded configuration. `configs/paper/queues/` groups them by experiment. |
| `workdir_overlay/` | Path-patched copies of the upstream notebook utilities and our preprocessing scripts (McCauley steps 00–05A, Parse steps 00–05A). `scripts/setup_workdir.sh` lays them over the upstream notebooks. |
| `paper_results/` | Outputs needed to redraw every figure without a GPU: `runs_summary.csv` (one row per run), `runs/<run>/` (run record and per-condition EMD), `deltaA/` (learned ΔA tables), `explorer/` (explorer inputs), `kang_replication/` (stock scLEMBAS on Kang). |
| `scripts/figures/` | `make_paper_figures.py` (Figs. 1, 2, 3, 5) and `deltaA_stats.py`. |
| `scripts/explorer/` | Builder and template for the interactive HTML explorer (Fig. 4). |
| `scripts/*.py` (other) | Analyses of trained models (ablations, TF profiles, node activity, single-edge knockouts). |
| `environment/` | Pinned Python packages and the full environment listings of both training machines. |
| `docs/kang_replication_deviations.md` | Fixes needed to run the upstream Kang code. |

## 1. Environment

Upstream scLEMBAS is pinned at commit `32d362bdba28d2ca68f4d88571e00a09e585cde4`.
The runs used Python 3.11 with either PyTorch 2.5.1 + CUDA 12.1 (NVIDIA TITAN Xp) or
PyTorch 2.14.1 + CUDA 13.0 (NVIDIA DGX Spark, GB10). `paper_results/runs_summary.csv` records which
machine trained each run. `environment/requirements.txt` is the `pip freeze` of the TITAN
environment without torch.

```bash
conda create -n sclembas python=3.11 -y && conda activate sclembas
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # or the CPU wheel for tests and figures
pip install -r environment/requirements.txt
SCL_ROOT=~/sclembas_rep bash scripts/setup_workdir.sh      # clones upstream at the pin, builds the work directory, downloads Kang inputs
pip install --no-deps -e ~/sclembas_rep/scLEMBAS
pip install --no-deps -e .
pytest -q tests/                                             # 13 tests, CPU, under a minute
```

## 2. Data

| Dataset | Source | Preprocessing |
|---|---|---|
| Kang et al. 2018 (PBMC, IFN-β; 13,576 cells, 10 cell types) | Processed files of the scLEMBAS authors, Zenodo record 21419937 (`Kang_expr_scored.h5ad`, `Kang_tf_activity.h5ad`, `Kang_sn_ppis.csv`, `Kang_5foldCV_splits.json`), downloaded by `setup_workdir.sh` | None; used as published |
| McCauley et al. 2024 (airway epithelium; CTRL + TGFB1, IFNG, IFNA2, BMP4, IL13; 26,214 cells, 4 cell types) | Raw counts from Zenodo record 10602177 (same as GEO GSE246368) | `workdir_overlay/work_notebooks/McCauley_2024/` steps 00–05A, converted from the upstream notebooks; the OmniPath network is the static 15 Mar 2024 snapshot loaded by `scLEMBAS.parse_network.load_network(static=True)` |
| Parse 10M PBMC cytokine atlas (Oesinghaus et al., bioRxiv 2025.12.12.693897; CC BY-NC 4.0) | `https://parse-wget.s3.us-west-2.amazonaws.com/10m/10M_PBMC_12donor_90cytokines_h5ad_20260203.zip`, unzipped to `$SCL_ROOT/data/raw/parse/` | `workdir_overlay/work_notebooks/Parse_2025/` steps 00–05A: PBS (as control) and 13 cytokines that overlap the Kang and McCauley ligands, 15 cell types (HSPC, ILC and plasmablasts dropped), at most 500 cells per cell type × condition (seed 888), 101,154 cells, then the McCauley pipeline |

McCauley step 00 downloads the raw counts, the HGNC protein-coding gene list (`HGNC_db.txt`) and the
cell-cycle gene file into `$SCL_ROOT/data/raw/`. Parse step 00 expects the same two gene files in
`$SCL_ROOT/data_parse/raw/`; copy them there before running it.

```bash
cd ~/sclembas_rep/work_notebooks/McCauley_2024
for s in 00_process_data 01_TF_Activity 02_subset_perturbations 03_signaling_network 04_Embed_TF_Activity; do python $s.py; done
(cd 05_Training && python 05A_split_data.py)
# Parse: the same in work_notebooks/Parse_2025 (00, 01, 03, 04, 05_Training/05A), CPU only
```

## 3. Training runs

Each config trains one model (600 epochs, adversarial training from epoch 200, upstream
hyperparameters) and writes `run_info.json`, `emd_per_condition.csv`, `train_stats.csv`, `model.pt`
and, for ΔA models, `delta_A_edges.csv.gz` to `~/sclembas_rep/edge_results/<run>/`. Runs whose
`run_info.json` exists are skipped.

| Paper element | Queue (`configs/paper/queues/`) | Runs | Recorded training time per run |
|---|---|---|---|
| Table I: stock scLEMBAS on Kang, 5 folds | train with `kang_runs/nb/Kang_2017/04_Training/train_kang.py --fold F --mod_type actual` (and `random` for the permuted control), then `kang_stock_eval.txt` | 5 (+5) | ~3 h (TITAN) |
| Fig. 1, 3: ΔA + bias and edge-only, Kang fold 0 | `kang_references_fold0.txt`, `kang_lambda_sweep.txt` | 2 + 5 | 4–21 h |
| Fig. 2a: λ sweep, McCauley fold 0 (seeds 888 and 777) | `mccauley_lambda_sweep.txt`, `mccauley_references_fold0.txt` | 13 | ~5.5 h |
| Fig. 2b: λ sweep, Kang fold 0 | `kang_lambda_sweep.txt`, `kang_references_fold0.txt` | 7 | 4–6 h |
| Fig. 2c: McCauley, 5 folds, stock vs edge-only λ = 1e-4 | `mccauley_stock_5fold.txt`, `mccauley_edgeonly_5fold.txt` | 10 | ~5 h |
| Fig. 2d: Kang, 5 folds, stock vs edge-only λ = 0.1 | `kang_stock_eval.txt`, `kang_edgeonly_5fold.txt` | 10 | ~5 h |
| Fig. 5: Parse fold 0, stock vs edge-only λ = 0.1 | `parse_fold0.txt` | 2 | 25–30 h (DGX) |

```bash
bash scripts/run_queue.sh configs/paper/queues/kang_lambda_sweep.txt 2   # 2 runs at a time
```

Times come from the `train_hours` column of `runs_summary.csv` and vary with the machine and with
how many runs shared the GPU (ΔA + bias on Kang took 8–9 h on the TITAN and 21 h on the shared DGX).
On a 12 GB GPU, run one McCauley or Parse model at a time; two Kang runs fit.

## 4. Figures and tables

All figure inputs are in `paper_results/`, so the figures can be redrawn without retraining:

```bash
python scripts/figures/make_paper_figures.py               # -> paper_results/figures/
python scripts/explorer/build_tf_edge_explorer.py --out ifnb_tf_edge_explorer.html
```

| Paper element | Output | Inputs |
|---|---|---|
| Table I | numbers in `paper_results/kang_replication/Kang_EMD_summary_5fold.csv` and `Kang_EMD_per_fold_PCAspace_5fold.csv` | stock models, upstream `05A` and `01Aii` scripts |
| Fig. 1 | `fig_deltaA_magnitude.pdf` | `deltaA/kang_f0_deltaA_lam1e-1_summary.json`, `deltaA/kang_f0_edgeonly_delta_A_edges.csv.gz` |
| Fig. 2 | `fig_lambda_combined.png` | `runs_summary.csv` |
| Fig. 3 | `fig_deltaA_cosine.pdf` | as Fig. 1 |
| Fig. 4 | `ifnb_tf_edge_explorer.html` (the figure is a screenshot) | `explorer/`, `deltaA/kang_f0_edgeonly_delta_A_edges.csv.gz` |
| Fig. 5 | `fig_parse_deltaA.png` | `deltaA/parse_f0_edgeonly_delta_A_edges.csv.gz` |

To recompute the inputs from trained models: the ΔA tables are written by the run scripts;
`scripts/figures/deltaA_stats.py <delta_A_edges.csv.gz>` gives the per-cell-type maxima and cosine
similarities; `scripts/node_activity_counterfactual.py` and `scripts/dA_edge_knockout.py` write the
explorer's node-activity and knockout files from the Kang fold-0 edge-only model.

### Verification of this release

- The five-fold means in Fig. 2c,d recompute from `runs_summary.csv`: McCauley edge-only 62.45 vs
  stock 62.77; Kang edge-only 70.98 vs stock 70.38.
- `deltaA_stats.py` on the Kang edge-only ΔA table reproduces the maxima and cosine similarities used in
  Figs. 1 and 3 exactly, and on the Parse table the maxima in Fig. 5.
- The explorer builder reproduces the explorer HTML used for Fig. 4 byte for byte.
- `pytest tests/` passes (13 tests) with Python 3.11, torch 2.5.1 and `environment/requirements.txt`.

## Notes and known limitations

- **Two machines.** Runs were split between a TITAN Xp and a DGX Spark with different PyTorch and CUDA
  builds (column `hardware` in `runs_summary.csv`). Seed-to-seed differences on McCauley fold 0 at
  λ = 1e-4 were 0.84 EMD (61.02 vs 61.86), so small differences between runs are within noise.
- **λ selection.** λ was chosen on fold 0, which is also one of the five folds in the reported means.
- **Approximate sparsity.** ΔA is trained with Adam and an L1 penalty, not a proximal method, so entries
  shrink toward zero (residuals of about 0.015) but are not exactly zero.
- **`steady_state_impl: dense_per_type`** in some configs is a speed option with identical results
  (`tests/test_dense_impl.py`).
- **Kang stock models** were trained with the upstream code plus the fixes in
  `docs/kang_replication_deviations.md`, then scored by `kang_edge_run.py` (`variant: eval_existing`)
  with the same EMD code as the edge models. EMD is geomloss Sinkhorn (p = 2, blur = 0.05), as upstream.
- **Explorer inputs `kang_f0_edgeonly_tf_readout.json` and `kang_measured_tf_ctrl_vs_stim.json`** were
  exported interactively: the first is the learned per-TF output scale and offset of the Kang fold-0
  edge-only model, the second the measured mean TF activity per cell type in control and IFN-β cells
  (`Kang_tf_activity.h5ad`). The export code was not kept; the files are included as data.
- Model weights and processed data are not in the repository (several GB); they are available on request.
- `CLAUDE.md` is the original project design document; the final experiments differ from it (edge-only
  model as the main variant, Parse in place of the Jiang data).

## License and citation

Upstream scLEMBAS is MIT-licensed (Copyright 2024 Hratch Baghdassarian); `workdir_overlay/` contains
modified copies of its notebook code. The Parse atlas is CC BY-NC 4.0.
