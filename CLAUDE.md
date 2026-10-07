# CLAUDE.md: Context-Specific Edge Weights in scLEMBAS

## Project summary

This is a neural networks class project, a "reproduce one central claim, then stress-test it" study.

**Base model:** scLEMBAS (Baghdassarian et al., bioRxiv, July 2026), a knowledge-constrained recurrent neural network that predicts single-cell transcription factor (TF) activity for held-out combinations of cell type and ligand.

**Research question:** When the same ligand produces different responses in different cell types, does cell type change how strongly signaling proteins act on each other (edges), or only how active those proteins are (nodes)?

**Hypothesis:** Adding sparse, cell-type-specific adjustments to scLEMBAS's edge weights improves prediction of held-out cell type × ligand conditions, with the gain concentrated in conditions whose response is cell-type-specific.

**A null result is a valid outcome.** If the edge adjustments collapse to zero, that supports scLEMBAS's shared-edge assumption. Do not tune anything to force a positive result.

---

## How scLEMBAS works

### Update equation

Signaling activity is iterated to steady state:

```
h_t = σ( A · h_{t-1} + x + b_global + b_cat(c) )
```

| Symbol | Meaning |
|---|---|
| `h_t` | Activity of every signaling protein (node) at iteration t; `h_0 = 0` |
| `A` | Learned interaction-strength matrix. Nonzero only where the prior network has an edge. **Shared by all cell types** |
| `x` | Ligand (perturbation) input, nonzero only at the applied ligand's node |
| `b_global` | Per-cell bias from a Gaussian variational encoder applied to gene expression. Cell-type and ligand information are removed adversarially |
| `b_cat(c)` | Learned embedding vector for cell type c (looked up by label) |
| `σ` | Michaelis–Menten-like activation (MML), saturating |

### Forward pass and output

- Iterate until the maximum change in node state between checkpoints falls below a tolerance.
- The output projection selects the TF nodes and applies a learned linear scaling and bias, giving predicted TF activities.
- **Training target:** TF activities estimated from gene expression with decoupleR (CollecTRI regulons).
- **Training uses no counterfactual:** each cell is predicted under its own cell type and ligand.
- **Test-time counterfactual:** take source cells (usually untreated cells of the held-out cell type), encode them to get `b_global`, set `x` to the held-out ligand and `b_cat` to the held-out cell type, run the network, and compare the predicted distribution with the real held-out cells.

### Where the shared-wiring assumption lives

`A` carries no cell-type index. The only cell-type-dependent term is `b_cat(c)`, which acts on node inputs, not on edges.

---

## The modification (the only architectural change)

```
h_t = σ( (A + ΔA(c)) · h_{t-1} + x + b_global + b_cat(c) )
```

- **`ΔA(c)`:** a learned adjustment for cell type c, **masked to the same edges as A**, so no new edges are created.
- **Sparsity:** add `λ · Σ_c ||ΔA(c)||_1` to the loss.
- **Sign constraint:** apply scLEMBAS's existing sign penalty to the **sum** `A + ΔA(c)`, not to `ΔA(c)` alone.
- **Masking:** re-apply the topology mask to `ΔA` after every optimizer step, as is done for `A`.
- **Initialization:** initialize `ΔA(c)` at zero, so training starts from plain scLEMBAS.
- **Storage:** do not store dense V×V matrices per cell type. Store a parameter tensor of shape `(n_cell_types, n_edges)`, one value per existing edge per cell type, and scatter it into the sparse or masked matrix in the forward pass, reusing scLEMBAS's existing edge indexing.
- **Parameter count:** the extra parameters number `n_cell_types × n_edges`; for McCauley, n_edges = 17,597. The capacity-matched control must add a comparable number of parameters.

**Everything else is identical to scLEMBAS:** encoder, both biases, adversarial training, regularizers, output layer, and hyperparameters. Any difference in results must be attributable to `ΔA`.

**Implement as a subclass or wrapper around the scLEMBAS model.** Do not edit the upstream package in place.

---

## Repository conventions

- Pin the exact scLEMBAS commit used, from github.com/hmbaghdassarian/scLEMBAS, and record it in the README and every results file.
- Use config-driven experiments (one YAML per run): dataset, fold, seed, model variant, λ, and other hyperparameters.
- Log for every run: config, commit hash, seed, train/val/test metrics, and wall-clock time.
- Use fixed seeds and multiple seeds per fold. The paper used ensembles of 10 models per fold for some analyses.
- Suggested layout:

  ```
  configs/       one file per experiment
  src/           model wrapper, data loading, metrics, in-silico knockdown
  scripts/       preprocessing, training, evaluation entry points
  results/       per-run outputs (git-ignored)
  notebooks/     analysis and figures only, no training logic
  docs/          project idea and related-work/plan documents
  ```

---

## Hard rules

1. **Reproduce before modifying.** Stage 1 must approximately recover the published scLEMBAS performance on McCauley before any change.
2. **Tune λ (and any new hyperparameter) on validation folds only**, never on test conditions.
3. **One change per experiment.** Never combine an efficiency change (mixed precision, implicit differentiation, sparse kernels) with a model change. Efficiency changes must be shown not to alter predictive performance beyond seed-to-seed variation.
4. **Identical splits and seeds** across all compared variants.
5. **Always include a capacity-matched control** when reporting a gain from `ΔA`.
6. **Define the cell-type specificity score before looking at model results.**
7. **Do not train on Jiang knockdown cells.** They are held out for verification only.
8. **If adversarial training is unstable,** fall back to the LEMBAS core with a categorical bias and no encoder or adversary. Document the fallback; the node-versus-edge comparison remains valid.

---

## Datasets

### McCauley et al. (2024, *Cell Systems*): primary dataset

- **Source:** GEO GSE246368; Zenodo record 10602177 (the source used by scLEMBAS).
- **Design:** human bronchial epithelial cells at an air–liquid interface. Basal cells regenerate the tissue for **2 weeks** with a ligand present. The full study has 16 ligands plus CHIR99021.
- **Perturbations used by scLEMBAS:** TGFB1, IFNG, IFNA2, BMP4, IL13, plus untreated controls. These are signaling proteins added to the medium, not genetic perturbations.
- **Cell types kept:** basal, club, goblet, and multiciliated, among the main types. PNECs, tuft cells, ionocytes (together under 1% of cells), and unassigned cells were excluded. Verify the exact retained list in the data.
- **Subtypes:** club, goblet, and multiciliated cells have "transitional" or "mature" labels.
- **Preprocessing (follow the scLEMBAS Methods exactly):**
  - Filter cells with fewer than 6 genes and genes detected in fewer than 3 cells.
  - Drop excluded cell types and cell type × perturbation combinations with fewer than 100 cells (7 of 68).
  - Normalize to counts per million, add a pseudocount of 1, log-transform.
  - Keep the top 5,000 highly variable genes (`flavor='seurat'`).

### Kang et al. (2018): optional quick check only

- **Design:** PBMCs, unstimulated or stimulated with 100 U/mL IFN-β.
- **Use:** only to confirm the code runs. It has a single ligand, so `ΔA` for a held-out cell type's interferon edges cannot be learned. **Do not use it for the main comparison.**
- **Preprocessing:** filter cells with fewer than 100 genes and genes in fewer than 3 cells; exclude erythrocytes, plasmacytoid dendritic cells, and megakaryocytes; then normalize and select highly variable genes as above.

### Jiang et al. (Satija lab, 2024–2025): verification dataset

- **Source:** Zenodo records 10520190 and 14035992 (the later record has per-pathway Seurat objects and per-regulator differential expression results). PerturBench (arXiv 2408.10609) includes this dataset as a covariate-transfer task; check which version it uses and match it.
- **Design:** six cell lines (A549, MCF7, HT29, HAP1, BxPC3, K562) × five ligands (IFN-β, IFN-γ, TGF-β, TNF-α, insulin). CRISPRi knockdowns of 44–61 regulators per pathway, three guides per gene, 14 non-targeting guides. Cells were sequenced 24 hours after stimulation.
- **Use:** retrain both models on **non-targeting control cells only** (30 conditions). Held-out knockdown cells test in silico knockdown predictions.
- **Expected pattern from the original paper:** interferon responses are conserved across cell lines (negative control), while TGF-β and insulin responses are cell-line-specific (positive test).

### TF activity estimation (all datasets)

- Use decoupleR with CollecTRI regulons on log-normalized highly variable genes.
- Exclude TFs with fewer than 5 targets in the dataset.
- Use the consensus score across mlm, ulm, and wsum.

### Signaling network

- **Source:** OmniPath physical human protein–protein interactions (scLEMBAS retrieved them on May 24, 2024; initial files at doi 10.5281/zenodo.10823115).
- **Filters:**
  - Drop interactions with a curation effort below 2 or fewer than 1 reference.
  - Drop self-loops.
  - Keep only nodes on paths from perturbation nodes to TF nodes.
- **McCauley network:** 17,597 interactions among 2,504 proteins, retaining 380 of 423 TFs.

---

## Experimental plan

### Stage 1: Reproduce (McCauley)

- Train scLEMBAS with the published preprocessing, network, and 5-fold condition-level splits.
  - Splits withhold cell type × ligand combinations; all control cells stay in training.
  - At least 50% of conditions per ligand and 60% per cell type stay in training.
- Compare against the permuted-label and linear baselines.
- Identify the worst-predicted held-out conditions.

### Stage 2: Modify (McCauley)

- Train the edge model and all ablations on identical splits and seeds.
- Tune λ on validation folds only.

### Stage 3: Robustness analysis (McCauley)

- Compute a specificity score for each held-out condition (see Metrics).
- Plot EMD against specificity for each model, fit a line, and compare slopes. The hypothesis predicts a flatter slope for the edge model.
- Case study: TGF-β1 in basal versus club cells.

### Stage 4: Verification (Jiang)

1. Retrain scLEMBAS and the edge model on non-targeting control cells only. If there are no unstimulated cells, start counterfactuals from the same cell line under another ligand.
2. **In silico knockdown:** scale the knocked-down protein's node activity by a factor in [0, 1] at every iteration. Tie the factor to the measured knockdown strength (Mixscale score or measured target reduction), since CRISPRi knockdown is partial. This is a design choice to validate.
3. **Measured knockdown effect:** TF activity of knockdown cells minus non-targeting controls, in the same cell line under the same ligand.
4. Score each model (see Metrics). Stratify results by pathway: interferon versus TGF-β and insulin.

### Optional extensions (separate experiments only)

- Implicit differentiation at steady state (deep equilibrium models) for memory and speed.
- A low-dimensional global bias, `b_global = U z` with z of dimension 16–64, in place of one entry per node.
- Mixed precision and sparse kernels, with a speed–accuracy curve.

---

## Baselines (same splits and seeds for all)

| Model | Edge weights | Cell type enters through |
|---|---|---|
| NicheNet prior (fixed network) | Fixed from databases | Not at all |
| scLEMBAS (**primary baseline**) | Learned, shared | `b_cat` |
| Edge model (proposed) | Learned + `ΔA(c)` | `b_cat` + `ΔA(c)` |
| Edge only | Learned + `ΔA(c)` | `ΔA(c)` only |
| No context | Learned, shared | Neither |
| Capacity-matched node model | Learned, shared | Larger `b_cat` embedding, ~same extra parameters as `ΔA` |
| Permuted-label model | Trained on shuffled TF activities | As scLEMBAS |
| Pseudobulk linear / training-mean | No network | Not at all |

**NicheNet prior predictor:**

- Take ligand→TF scores from NicheNet's prior network; nichenetr has functions for this, so check its documentation.
- Fit a linear map to observed TF-activity changes on training conditions only.
- Predict one mean change per held-out condition and shift the source cells by it.
- Confirm all five McCauley ligands are in NicheNet's prior network.

---

## Metrics

### Prediction (match scLEMBAS exactly)

- **Earth Mover's Distance (primary):** Wasserstein-1 between predicted and real TF-activity distributions per held-out condition, using `geomloss.SamplesLoss` with default parameters. Average across conditions within each fold. Lower is better.
- **Rank score (Wu et al., PerturBench):**
  - Pseudobulk the predicted and observed conditions.
  - Compute Manhattan distances between all predicted–observed pairs within the test split.
  - Rank each prediction's distance to its correct observed condition among all alternatives.
  - Report 1 − mean rank, so 1 is perfect and 0.5 is chance.
- **Cosine-distance agreement (Viñas Torné et al., Systema):** for each condition, the cosine distance between (control centroid → condition centroid) and (control centroid → mean of all condition centroids). Compute it for real and predicted data and compare (Pearson r, distance to the identity line). Restrict to each fold's test conditions and their controls.

### Robustness

- **Specificity of held-out condition (c, L):** mean cosine distance between cell type c's real response vector to ligand L (mean TF activity of treated minus control) and the other cell types' response vectors to L. Uses real data only to stratify, never to train.

### Rewiring quality (edge model)

- **Sparsity:** fraction of nonzero `ΔA(c)` entries per cell type.
- **Stability:** Jaccard index of the top-k most-adjusted edges across seeds and folds.
- **Permutation test:** pathway rewiring score Σ|ΔA| over the pathway's edges, compared against models trained with shuffled cell-type labels.

### Verification (Jiang)

- **Spearman correlation**, predicted versus measured knockdown effects:
  - within each cell line, across regulators;
  - on between-cell-line differences in each regulator's effect.
- **Sign accuracy:** fraction of regulators with the correct direction. Inhibitors such as USP18 should increase pathway activity when knocked down.
- **Coverage:** report how many knocked-down regulators exist as nodes in the network, per pathway.

### Statistics

- Paired Wilcoxon signed-rank tests across held-out conditions and folds, reported with paired Cohen's d.

---

## Known caveats (state them in reports; do not try to "fix" them silently)

- **Chronic exposure in McCauley.** Two weeks of ligand exposure during regeneration mixes signaling with differentiation, so cell type is partly an outcome of treatment.
- **Single donor for IFN-γ** in McCauley. Flag conclusions that depend on it.
- **Weak perturbation signal.** In McCauley TF activities, perturbation signal is weak relative to cell type, cell cycle, and donor (per scLEMBAS).
- **Fixed TF→gene step.** TF activities come from cell-type-independent CollecTRI regulons, so neither model captures cell-type-specific TF→gene regulation. Gains from `ΔA` indicate context-dependence upstream of the TF estimates, not necessarily in a specific signaling edge.
- **Timescale mismatch.** Jiang (24 h) and McCauley (2 weeks) differ, so do not compare learned edge values across datasets. Compare model types only.
- **Adversarial sensitivity.** scLEMBAS's adversarial training is hyperparameter-sensitive, and information removal is incomplete.
- **L1 for self-pruning.** scLEMBAS found L1 rather than L2 was needed for self-pruning of spurious edges, which supports L1 on `ΔA`.

---

## Environment

- **Hardware:** NVIDIA DGX Spark, with an ARM (aarch64) Grace CPU and 128 GB of unified memory. Some Python wheels may need building from source; prefer NVIDIA's PyTorch containers. The R package `mgcv` (used for GAMM analyses in the paper) may need separate installation.
- **Workload:** the steady-state iteration is limited by memory bandwidth and sequential steps, so throughput gains come mainly from running folds, seeds, and λ values **in parallel**.
- **First task in a fresh environment:** run the scLEMBAS example end to end before writing new code.

---

## Open checks (resolve early)

- [ ] Exact retained McCauley cell-type list and per-condition cell counts.
- [ ] Whether the Jiang data include unstimulated cells.
- [ ] Which Jiang Zenodo version PerturBench uses.
- [ ] OmniPath coverage of the Jiang knocked-down regulators, per pathway.
- [ ] All five McCauley ligands present in NicheNet's prior network.
- [ ] Reproduction of published scLEMBAS EMD on McCauley within seed variation.

---

## Key references

- Baghdassarian et al. (2026). scLEMBAS. bioRxiv, doi 10.64898/2026.07.20.739670. Code: github.com/hmbaghdassarian/scLEMBAS
- Nilsson et al. (2022). LEMBAS. *Nature Communications* 13:3069.
- Nordenstorm et al. (2025). Self-pruning in biologically informed networks. bioRxiv, doi 10.1101/2025.10.24.684155.
- McCauley et al. (2024). A map of signaling responses in the human airway epithelium. *Cell Systems* 15:307–321.
- Jiang et al. (Satija lab). Systematic reconstruction of molecular pathway signatures using scalable single-cell perturbation screens. bioRxiv 2024.01.29.576933.
- Kang et al. (2018). *Nature Biotechnology* 36:89–94.
- Wu et al. (2024). PerturBench. arXiv 2408.10609.
- Viñas Torné et al. (2025). Systema. *Nature Biotechnology*.
- Ahlmann-Eltze, Huber & Anders (2025). *Nature Methods* 22:1657–1661.
- Badia-i-Mompel et al. (2022). decoupleR. *Bioinformatics Advances*.
- Browaeys, Saelens & Saeys (2020). NicheNet. *Nature Methods*.
