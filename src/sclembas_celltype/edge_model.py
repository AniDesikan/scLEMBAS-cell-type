"""
scLEMBAS with cell-type-specific edge adjustments, ΔA(c).

Upstream scLEMBAS (pinned at commit 32d362b) iterates every cell to steady state with

    h_t = σ( A · h_{t-1} + x + b_global + b_cat(c) )                    (1)

where A is ONE interaction matrix shared by all cell types. This module implements the
single architectural change studied in this project:

    h_t = σ( (A + ΔA(c)) · h_{t-1} + x + b_global + b_cat(c) )          (2)

with the following properties (see CLAUDE.md, "The modification"):

  * ΔA(c) is nonzero only on edges of the prior network. It is stored as a tensor of shape
    (n_cell_types, n_edges): entry [c, e] is the adjustment for cell type c on edge e. The
    edge order is the one upstream already uses (`self.edge_list`), so edge e always means
    "target = edge_list[0][e], source = edge_list[1][e]". Because only existing edges have
    a slot, ΔA can never create a new edge; the topology mask holds by construction.
  * ΔA starts at exactly zero, so at initialization (2) reduces to (1).
  * Sparsity: λ · Σ_c ||ΔA(c)||_1 is added to the loss (`L1_reg`).
  * Sign constraint: the upstream sign penalty is applied to A + ΔA(c), not to A alone and
    not to ΔA(c) alone (`sign_regularization`).

Everything else (encoder, b_global, b_cat, adversaries, output layer, regularizers,
hyperparameters) is inherited unchanged from upstream.

Notation used in the comments below
-----------------------------------
  V  number of network nodes (2,504 for McCauley)
  E  number of edges          (17,597 for McCauley)
  C  number of cell types
  B  number of cells in the batch
  h  node state, stored by upstream as a (V, B) matrix: one column per cell.
"""

from collections import OrderedDict
from typing import Dict, List, Optional, Annotated

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from annotated_types import Ge

from scLEMBAS.model.bionetwork import BioNetSC
from scLEMBAS.model.scl import SignalingModel
from scLEMBAS.model.model_utilities import L1_reg
from scLEMBAS.utilities import set_seeds


class BioNetSCDeltaA(BioNetSC):
    """Upstream `BioNetSC` plus a per-cell-type edge adjustment ΔA(c), equation (2).

    Two switches give the ablations listed in CLAUDE.md (Baselines table):

        use_delta_A  use_cat_bias   model
        -----------  ------------   ---------------------------------------------
        True         True           Edge model (proposed)
        True         False          Edge only
        False        True           scLEMBAS (identical to upstream BioNetSC)
        False        False          No context

    A third switch, `context_type`, selects how the cell-type edge adjustment is
    parameterized when `use_delta_A` is True:

        'delta_A'    free per-edge adjustment, ΔA[c, e]           (C × E parameters)
        'node_gain'  per-node gain on incoming signal, γ[c, i]:    (C × V parameters)
                     σ((1 + γ_c) ⊙ (A·h) + ...), i.e. ΔA(c) = diag(γ_c) · A.
                     This is the node-level control: a nested special case of ΔA in
                     which every incoming edge of a node is scaled by the same factor.

    Both are stored so that `delta_edges()` returns the (C, E) edge adjustment, which is
    the only quantity the forward pass, the sign penalty and the spectral-radius estimate use.
    """

    def __init__(self, edge_list: np.array,
                 edge_MOA: np.array,
                 input_node_idx: torch.Tensor,
                 n_network_nodes: int,
                 n_genes: int,
                 covariates: pd.DataFrame,
                 categorical_covariate_keys: List[str],
                 cell_type_key: str,
                 delta_A_lambda_L1: Annotated[float, Ge(0)] = 0.0,
                 use_delta_A: bool = True,
                 use_cat_bias: bool = True,
                 context_type: str = 'delta_A',
                 activation_function: str = 'MML',
                 bionet_params: Optional[Dict[str, float]] = None,
                 _num_self_prune_edges: Optional[int] = None,
                 dtype: torch.dtype = torch.float32,
                 device: str = 'cpu',
                 seed: int = 888):
        """See upstream `BioNetSC` for the shared parameters. New parameters:

        cell_type_key : str
            the column of `covariates` that holds the cell type. Must be one of
            `categorical_covariate_keys`. ΔA is indexed by this covariate only.
        delta_A_lambda_L1 : float
            λ in the sparsity penalty λ · Σ_c ||ΔA(c)||_1. Stored here (not in the trainer's
            hyperparameters) because the upstream training loop calls `L1_reg` with a fixed set
            of keyword arguments and cannot pass a new one.
        use_delta_A : bool
            if False, no ΔA parameter is created and the network uses A only.
        use_cat_bias : bool
            if False, b_cat(c) is left out of the forward pass ("edge only" ablation).
        context_type : {'delta_A', 'node_gain'}
            parameterization of the cell-type edge adjustment (see the class docstring).
            `delta_A_lambda_L1` is the L1 weight on whichever parameter is used.
        """
        # Builds A, b_cat, the encoder and all masks exactly as upstream does. ΔA is created
        # afterwards and draws no random numbers, so every upstream parameter is initialized
        # identically to a plain BioNetSC with the same seed.
        super().__init__(edge_list=edge_list, edge_MOA=edge_MOA, input_node_idx=input_node_idx,
                         n_network_nodes=n_network_nodes, n_genes=n_genes, covariates=covariates,
                         categorical_covariate_keys=categorical_covariate_keys,
                         activation_function=activation_function, bionet_params=bionet_params,
                         _num_self_prune_edges=_num_self_prune_edges,
                         dtype=dtype, device=device, seed=seed)

        if cell_type_key not in categorical_covariate_keys:
            raise ValueError(f'cell_type_key "{cell_type_key}" must be one of categorical_covariate_keys')
        self.cell_type_key = cell_type_key
        # column of `covariates_idx` that holds the cell-type index (same order as upstream uses)
        self.cell_type_col = list(self.covariates.columns).index(cell_type_key)
        self.n_cell_types = len(self.cat_mapper[cell_type_key])

        if context_type not in ('delta_A', 'node_gain'):
            raise ValueError("context_type must be 'delta_A' or 'node_gain'")
        self.context_type = context_type
        self.use_delta_A = use_delta_A
        self.use_cat_bias = use_cat_bias
        self.delta_A_lambda_L1 = delta_A_lambda_L1

        # Edge indices as int64 on the model device, for gather/scatter in the forward pass.
        # `self.edge_list` is upstream's (targets, sources) tuple; it already includes any
        # stochastic self-pruning edges if `_num_self_prune_edges` was set.
        self.edge_target = self.edge_list[0].to(dtype=torch.long, device=self.device)
        self.edge_source = self.edge_list[1].to(dtype=torch.long, device=self.device)
        self.n_edges = self.edge_target.shape[0]

        # Every (target, source) pair must appear once; otherwise one entry of A would be
        # represented by two ΔA slots. Upstream builds the edge list from a sparse matrix,
        # which already merges duplicates, so this is a safety check only.
        edge_codes = self.edge_target * self.n_network_nodes + self.edge_source
        if torch.unique(edge_codes).shape[0] != self.n_edges:
            raise ValueError('edge_list contains duplicate (target, source) pairs')

        # Mode of action of each edge: +1 stimulating, -1 inhibiting, 0 unknown. Read from the
        # upstream (V, V) matrix `weights_MOA` at the edge positions.
        self.edge_MOA_signed = self.weights_MOA[self.edge_target, self.edge_source]

        self.delta_A = None
        self.node_gain = None
        if self.use_delta_A and self.context_type == 'delta_A':
            # ΔA[c, e]: adjustment of edge e in cell type c. Zero init => model starts as (1).
            self.delta_A = nn.Parameter(torch.zeros(self.n_cell_types, self.n_edges,
                                                    dtype=self.dtype, device=self.device))
        elif self.use_delta_A and self.context_type == 'node_gain':
            # γ[c, i]: gain on all signal entering node i in cell type c (gain = 1 + γ).
            # Zero init => model starts as (1).
            self.node_gain = nn.Parameter(torch.zeros(self.n_cell_types, self.n_network_nodes,
                                                      dtype=self.dtype, device=self.device))

        # When True, the forward pass ignores the cell-type edge adjustment (evaluation-time
        # ablation, "context off"). Never set during training.
        self._context_disabled = False

        # How (A + ΔA(c)) · h is computed: 'edge_list' (gather / scatter-add over edges) or
        # 'dense_per_type' (one dense product per cell type in the batch). Same result; the
        # dense version is faster when there are few cell types.
        self.steady_state_impl = 'edge_list'

        # Cell types of the most recent batch passed through `forward` / `forward_no_bg`. Used
        # only by `get_SS_loss`, which upstream calls right after the forward pass with that
        # batch's states but without its covariates.
        self._last_cell_type_idx = None

    # ------------------------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------------------------
    def edge_values_A(self) -> torch.Tensor:
        """A at the edge positions, shape (E,). Entry e is A[target_e, source_e]."""
        return self.weights[self.edge_target, self.edge_source]

    @property
    def has_context(self) -> bool:
        """True if the model has a cell-type edge adjustment (ΔA or node gain)."""
        return (self.delta_A is not None) or (self.node_gain is not None)

    def context_parameter(self) -> Optional[torch.Tensor]:
        """The learned parameter that the L1 penalty acts on: ΔA (C, E) or γ (C, V)."""
        return self.delta_A if self.delta_A is not None else self.node_gain

    def delta_edges(self) -> torch.Tensor:
        """Edge adjustment ΔA(c) at the edge positions, shape (C, E).

        'delta_A':   ΔA[c, e] is the free parameter.
        'node_gain': ΔA[c, e] = γ[c, target_e] · A[target_e, source_e], so the gradient also
                     reaches A, exactly as in σ((1 + γ_c) ⊙ (A·h) + ...).
        """
        if self.delta_A is not None:
            return self.delta_A
        if self.node_gain is not None:
            return self.node_gain[:, self.edge_target] * self.edge_values_A().unsqueeze(0)
        raise ValueError('This model has no cell-type edge adjustment')

    def edge_values_effective(self) -> torch.Tensor:
        """A + ΔA(c) at the edge positions for every cell type, shape (C, E)."""
        A_edges = self.edge_values_A().unsqueeze(0)          # (1, E), broadcast over cell types
        if not self.has_context:
            return A_edges.expand(self.n_cell_types, -1)
        return A_edges + self.delta_edges()                   # (C, E)

    def effective_weights(self, cell_type_idx: torch.Tensor) -> torch.Tensor:
        """Dense A + ΔA(c) for each requested cell type, shape (n, V, V).

        Memory is n · V² floats (about 25 MB per matrix for McCauley), so this is only used for
        a handful of matrices: the spectral-radius estimate, tests, and later analysis. The
        forward pass never builds these matrices.
        """
        n = cell_type_idx.shape[0]
        W = self.weights.unsqueeze(0).repeat(n, 1, 1)        # (n, V, V), a copy of A per entry
        if self.has_context:
            # W[i, target_e, source_e] += ΔA[c_i, e] for every edge e
            W[:, self.edge_target, self.edge_source] = (W[:, self.edge_target, self.edge_source]
                                                        + self.delta_edges()[cell_type_idx])
        return W

    def _cell_type_of(self, covariates_idx: torch.Tensor) -> torch.Tensor:
        """Cell-type index of each cell in the batch, shape (B,)."""
        return covariates_idx[:, self.cell_type_col]

    def _categorical_bias(self, X_full: torch.Tensor, covariates_idx: torch.Tensor) -> torch.Tensor:
        """b_cat(c) for each cell, shape (V, B). Same computation as upstream `BioNetSC.forward`."""
        bias_cats = torch.zeros_like(X_full.T, device=self.device, dtype=self.dtype)
        for cat_group_idx in range(covariates_idx.shape[1]):
            cat_group = self._cat_group_idx[cat_group_idx]
            bias_cats += self.cat_embeddings[cat_group](covariates_idx[:, cat_group_idx]).T
        return bias_cats

    def _global_bias(self, expr: torch.Tensor):
        """b_global from the encoder, with ligand nodes masked. Same as upstream `BioNetSC.forward`."""
        bias_mu, bias_log_sigma_squared, bias_global = self.vae(expr)
        bias_global.data.masked_fill_(mask=self.bias_mask.T.expand(bias_global.shape[0], -1), value=0.0)
        return bias_global, bias_mu, bias_log_sigma_squared

    def _run_to_steady_state(self, X_bias: torch.Tensor, cell_type_idx: Optional[torch.Tensor]):
        """Iterate equation (2) to steady state.

        Parameters
        ----------
        X_bias : torch.Tensor
            x + b_global + b_cat(c), shape (V, B). Constant over iterations.
        cell_type_idx : torch.Tensor or None
            cell type of each cell, shape (B,). If None, or if the model has no ΔA, the
            iteration is exactly upstream equation (1).

        Returns
        -------
        X_new : torch.Tensor
            steady-state node activities h, shape (V, B)
        t : int
            last iteration index (same meaning as upstream's returned `t`)

        How the ΔA(c) · h term is computed
        ----------------------------------
        Each cell may have a different cell type, so each column of h needs a different
        matrix. Building a dense V×V matrix per cell would cost B · V² memory. Instead we use
        the edge list directly. For cell b with cell type c_b, row i of ΔA(c_b) · h_b is

            Σ over edges e with target_e = i  of  ΔA[c_b, e] · h[source_e, b]

        which is computed in two steps:
            message[e, b] = ΔA[c_b, e] · h[source_e, b]                    (gather, E × B)
            out[i, b]     = Σ_{e : target_e = i} message[e, b]             (scatter-add)
        This equals the dense product (A + ΔA(c_b)) · h_b minus A · h_b exactly; the smoke
        test checks this numerically against the dense matrix.
        """
        add_delta = self.has_context and (cell_type_idx is not None) and not self._context_disabled
        if add_delta and getattr(self, 'steady_state_impl', 'edge_list') == 'dense_per_type':
            return self._run_to_steady_state_dense(X_bias, cell_type_idx)
        if add_delta:
            # ΔA value of every edge for every cell's cell type, shape (E, B). Constant over
            # iterations, so it is gathered once here.
            delta_per_cell = self.delta_edges()[cell_type_idx].T

        X_new = torch.zeros_like(X_bias)  # h_0 = 0, as upstream
        for t in range(self.bionet_params['max_steps']):
            X_old = X_new.detach()

            # A · h_{t-1}: shared edges, identical to upstream
            X_input = torch.mm(self.weights, X_new)

            # + ΔA(c) · h_{t-1}: cell-type-specific edge adjustments
            if add_delta:
                message = delta_per_cell * X_new[self.edge_source, :]                   # (E, B)
                X_input = X_input + torch.zeros_like(X_new).index_add(0, self.edge_target, message)

            # + x + b_global + b_cat(c), then the MML activation σ
            X_new = self.activation(X_input + X_bias, self.bionet_params['leak'])

            # stop when the largest change in any node falls below tolerance (upstream rule)
            if (t % 10 == 0) and (t > 20):
                diff = torch.max(torch.abs(X_new - X_old))
                if diff.lt(self.bionet_params['tolerance']):
                    break
        return X_new, t

    def _run_to_steady_state_dense(self, X_bias: torch.Tensor, cell_type_idx: torch.Tensor):
        """Same iteration as `_run_to_steady_state`, computed with one dense matrix per cell type.

        Efficiency change only (CLAUDE.md rule 3): the result equals the edge-list version up
        to floating-point summation order; `tests/test_dense_impl.py` checks outputs and
        gradients. The batch is sorted by cell type once, so each iteration is one dense
        (A + ΔA(c)) · h_c product per cell type present, instead of a gather and a scatter-add
        over all E edges and B cells. The per-step cost is then close to upstream's single
        dense product, whose iteration count grows to max_steps during training.
        """
        order = torch.argsort(cell_type_idx, stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.shape[0], device=order.device)
        types, counts = torch.unique_consecutive(cell_type_idx[order], return_counts=True)
        counts = counts.tolist()

        # one dense matrix per cell type present in the batch: A + ΔA(c), zero off the prior edges
        deltas = self.delta_edges()
        W = []
        for c in types.tolist():
            W_c = self.weights.index_put((self.edge_target, self.edge_source),
                                         deltas[c], accumulate=True)
            W.append(W_c)

        X_bias_sorted = X_bias[:, order]
        X_new = torch.zeros_like(X_bias_sorted)  # h_0 = 0, as upstream
        for t in range(self.bionet_params['max_steps']):
            X_old = X_new.detach()
            blocks = torch.split(X_new, counts, dim=1)
            X_input = torch.cat([torch.mm(W_c, h_c) for W_c, h_c in zip(W, blocks)], dim=1)
            X_new = self.activation(X_input + X_bias_sorted, self.bionet_params['leak'])
            if (t % 10 == 0) and (t > 20):
                diff = torch.max(torch.abs(X_new - X_old))
                if diff.lt(self.bionet_params['tolerance']):
                    break
        return X_new[:, inverse], t

    # ------------------------------------------------------------------------------------
    # Forward passes (same signatures and return values as upstream BioNetSC)
    # ------------------------------------------------------------------------------------
    def forward(self, X_full: torch.Tensor, covariates_idx: torch.Tensor, expr: torch.Tensor):
        """Full model, equation (2): (A + ΔA(c)), x, b_global and b_cat(c).

        Returns the same tuple as upstream: (Y_full, (bias_global, bias_mu, bias_log_sigma_squared), t).
        """
        cell_type_idx = self._cell_type_of(covariates_idx)
        self._last_cell_type_idx = cell_type_idx.detach()

        bias_global, bias_mu, bias_log_sigma_squared = self._global_bias(expr)
        bias_tot = bias_global.T
        if self.use_cat_bias:
            bias_tot = bias_tot + self._categorical_bias(X_full, covariates_idx)
        X_bias = X_full.T + bias_tot  # x + b_global + b_cat(c), shape (V, B)

        X_new, t = self._run_to_steady_state(X_bias, cell_type_idx)
        return X_new.T, (bias_global, bias_mu, bias_log_sigma_squared), t

    def forward_no_bg(self, X_full: torch.Tensor, covariates_idx: torch.Tensor, expr: torch.Tensor):
        """Equation (2) without b_global.

        Upstream trains with this pass before adversarial training starts
        (`n_adversarial_start`, 200 epochs for McCauley) and evaluates with it, so ΔA must be
        included here too; otherwise ΔA would receive no gradient during that phase.
        """
        cell_type_idx = self._cell_type_of(covariates_idx)
        self._last_cell_type_idx = cell_type_idx.detach()

        if self.use_cat_bias:
            X_bias = X_full.T + self._categorical_bias(X_full, covariates_idx)
        else:
            X_bias = X_full.T

        X_new, t = self._run_to_steady_state(X_bias, cell_type_idx)
        return X_new.T, None, t

    # `forward_no_bc` (no categorical bias) and `forward_no_b` (no biases at all) are NOT
    # overridden. They are only used by upstream's optional contrastive losses (unused in the
    # McCauley configuration: `contrastive_loss_params['methods'] = []`). Inheriting them means
    # they use the shared A only, i.e. they remove ALL cell-type context (b_cat and ΔA), which
    # is the natural meaning of "no categorical context" for this model.

    # ------------------------------------------------------------------------------------
    # Regularizers
    # ------------------------------------------------------------------------------------
    def get_sign_mistmatch_edges(self) -> torch.Tensor:
        """Sign mismatches of A + ΔA(c), shape (C, E), 1.0 where the sign disagrees.

        Upstream rule (`BioNetBase.get_sign_mistmatch`), applied per cell type: an edge is a
        mismatch if its mode of action is known (+1 or -1) and sign(A + ΔA(c)) differs from
        it. Edges with unknown mode of action are never penalized.
        (The misspelling "mistmatch" follows upstream's method name.)
        """
        W_eff = self.edge_values_effective()                               # (C, E)
        moa = self.edge_MOA_signed.unsqueeze(0)                            # (1, E)
        mismatch = torch.ne(torch.sign(W_eff), moa) & torch.ne(moa, 0)     # (C, E)
        return mismatch.type(self.dtype)

    def sign_regularization(self, lambda_L1: Annotated[float, Ge(0)] = 0):
        """Sign penalty on A + ΔA(c), averaged over cell types.

        For one cell type the penalty is upstream's:  λ · Σ_e |(A + ΔA(c))_e| · mismatch_{c,e}.
        We take the MEAN over cell types rather than the sum, so that at ΔA = 0 the value and
        its gradient with respect to A equal upstream's exactly (a sum would multiply the
        upstream penalty by C).
        """
        if lambda_L1 == 0:
            return torch.tensor(0.0, device=self.device, dtype=self.dtype)
        W_eff = self.edge_values_effective()                               # (C, E)
        per_cell_type = torch.sum(torch.abs(W_eff * self.get_sign_mistmatch_edges()), dim=1)  # (C,)
        return lambda_L1 * per_cell_type.mean()

    def count_sign_mismatch(self):
        """Mean number of sign mismatches per cell type (upstream counts them for A only).
        Logged by the trainer as `n_moa_violations`; equals upstream's count when ΔA = 0."""
        return torch.sum(self.get_sign_mistmatch_edges(), dim=1).mean().item()

    def L1_reg(self, bias_global,
               weights_lambda_L1: Annotated[float, Ge(0)] = 0,
               global_bias_lambda_L1: Annotated[float, Ge(0)] = 0,
               cat_bias_lambda_L1: Annotated[float, Ge(0)] = 0):
        """Upstream L1 terms plus the sparsity penalty  λ · Σ_c ||ΔA(c)||_1.

        Σ_c ||ΔA(c)||_1 is the sum of |ΔA| over all cell types and edges. The new term is
        appended last so the trainer's logging columns can be extended by one entry
        (see `TrainSCDeltaA._initialize_tracking`).
        """
        losses = super().L1_reg(bias_global=bias_global,
                                weights_lambda_L1=weights_lambda_L1,
                                global_bias_lambda_L1=global_bias_lambda_L1,
                                cat_bias_lambda_L1=cat_bias_lambda_L1)
        # The key keeps the name 'delta_A_L1_loss' for both parameterizations, so the trainer's
        # logging column is the same; for node gain it is λ · Σ |γ|.
        if not self.has_context:
            losses['delta_A_L1_loss'] = torch.tensor(0.0, device=self.device, dtype=self.dtype)
        else:
            losses['delta_A_L1_loss'] = L1_reg(self.delta_A_lambda_L1, self.context_parameter())
        return losses

    # implement_mask: not overridden. ΔA has one slot per existing edge, so there are no
    # off-edge entries to zero; the upstream method still masks A and b_cat after every step.

    # ------------------------------------------------------------------------------------
    # Spectral radius (stability) estimate
    # ------------------------------------------------------------------------------------
    def get_SS_loss(self, Y_full: torch.Tensor, spectral_loss_factor: float,
                    subset_n: int = 5, track_spectral_radius: bool = False, **kwargs):
        """Upstream `BioNetBase.get_SS_loss`, using each sampled cell's own A + ΔA(c).

        Upstream estimates the spectral radius of the local Jacobian σ'(h) ⊙ A for a few
        random cells. Here each cell has its own matrix, so the Jacobian is σ'(h) ⊙ (A + ΔA(c)).
        The cell types come from the batch most recently passed through `forward` or
        `forward_no_bg`, which is the batch whose `Y_full` the trainer passes in.

        For McCauley `spectral_loss_factor = 0`, so this is used for logging only, but the
        logged value is the one that tells us whether ΔA pushes any cell type's network
        toward instability (spectral radius ≥ 1 means the iteration may not converge).
        """
        if spectral_loss_factor == 0 and not track_spectral_radius:
            return torch.tensor(0.0, device=self.device, dtype=self.dtype), -1

        # ---- copied from upstream, except that cell types are passed to _get_SS_deviation ----
        spectral_loss_factor = torch.tensor(spectral_loss_factor, dtype=Y_full.dtype, device=Y_full.device)
        exp_factor = torch.tensor(self.bionet_params['exp_factor'], dtype=Y_full.dtype, device=Y_full.device)

        if self.seed:
            np.random.seed(self.seed + self._ss_seed_counter)
        selected_values = np.random.permutation(Y_full.shape[0])[:subset_n]

        cell_type_sub = None
        if self._last_cell_type_idx is not None:
            if self._last_cell_type_idx.shape[0] != Y_full.shape[0]:
                raise ValueError('get_SS_loss must be called with the states of the last forward pass')
            cell_type_sub = self._last_cell_type_idx[torch.as_tensor(selected_values, device=self.device)]

        SS_deviation, aprox_spectral_radius = self._get_SS_deviation_delta_A(
            Y_full[selected_values, :], cell_type_sub, **kwargs)
        spectral_radius_factor = torch.exp(exp_factor * (aprox_spectral_radius - self.bionet_params['spectral_target']))

        loss = spectral_radius_factor * SS_deviation / torch.sum(SS_deviation.detach())
        loss = spectral_loss_factor * torch.sum(loss)
        aprox_spectral_radius = torch.mean(aprox_spectral_radius).item()

        self._ss_seed_counter += 1
        return loss, aprox_spectral_radius

    def _get_SS_deviation_delta_A(self, Y_full_sub, cell_type_sub, n_probes: int = 5, power_steps: int = 5):
        """Upstream `_get_SS_deviation` (power iteration), with A replaced by A + ΔA(c) per cell.
        The only changed line is the one that builds T."""
        x_prime = self.onestepdelta_activation_factor(Y_full_sub, self.bionet_params['leak'])
        x_prime = x_prime.unsqueeze(2)                                      # (n, V, 1)

        if (not self.has_context) or cell_type_sub is None or self._context_disabled:
            T = x_prime * self.weights                                      # upstream: σ'(h) ⊙ A
        else:
            T = x_prime * self.effective_weights(cell_type_sub)             # σ'(h) ⊙ (A + ΔA(c))

        if self.seed:
            set_seeds(self.seed + self._ss_seed_counter)
        delta = torch.randn((Y_full_sub.shape[0], Y_full_sub.shape[1], n_probes), dtype=Y_full_sub.dtype, device=Y_full_sub.device)
        for i in range(power_steps):
            new = delta / torch.norm(delta, dim=1).unsqueeze(1)
            delta = torch.matmul(T, new)

        new_delta = torch.matmul(T, delta)
        batch_eigen_not_norm = torch.einsum('ijk,ijk->ik', new_delta, delta)
        normalize = torch.einsum('ijk,ijk->ik', delta, delta)
        batch_SR_values, _ = torch.max(torch.abs(batch_eigen_not_norm / normalize), axis=1)

        aprox_spectral_radius = torch.mean(batch_SR_values, axis=0)
        SS_deviation = batch_SR_values
        return SS_deviation, aprox_spectral_radius

    # ------------------------------------------------------------------------------------
    # Analysis helpers (not used in training)
    # ------------------------------------------------------------------------------------
    def delta_A_dataframe(self, node_labels: List[str]) -> pd.DataFrame:
        """ΔA as a long table: one row per (cell type, edge) with source, target, A, ΔA, A + ΔA.

        `node_labels[i]` must be the name of node index i (e.g. sorted `mod.node_idx_map` keys).
        """
        if not self.has_context:
            raise ValueError('This model has no ΔA')
        cell_types = sorted(self.cat_mapper[self.cell_type_key], key=self.cat_mapper[self.cell_type_key].get)
        A_edges = self.edge_values_A().detach().cpu().numpy()
        delta = self.delta_edges().detach().cpu().numpy()   # for node gain: γ[c, target] · A
        src = [node_labels[i] for i in self.edge_source.cpu().numpy()]
        tgt = [node_labels[i] for i in self.edge_target.cpu().numpy()]
        frames = []
        for c_idx, c in enumerate(cell_types):
            frames.append(pd.DataFrame({'cell_type': c, 'source': src, 'target': tgt,
                                        'A': A_edges, 'delta_A': delta[c_idx],
                                        'A_plus_delta_A': A_edges + delta[c_idx]}))
        return pd.concat(frames, ignore_index=True)


class SignalingModelDeltaA(SignalingModel):
    """Upstream `SignalingModel` whose signaling network is a `BioNetSCDeltaA`.

    Construction: the upstream constructor runs unchanged (it builds a plain `BioNetSC`), and
    the signaling network is then rebuilt as a `BioNetSCDeltaA` from the same network and
    arguments. All upstream initializers reseed from `seed`, and nothing built after the
    signaling network draws random numbers, so the rebuilt network has exactly the
    parameters the plain one had, plus ΔA = 0. The smoke test checks this.

    Only single-cell inputs are supported (`expr` and `covariates` are required), because
    that is the only setting this project uses.
    """

    def __init__(self, net: pd.DataFrame, X_in: pd.DataFrame, y_out: pd.DataFrame,
                 expr: pd.DataFrame,
                 covariates: pd.DataFrame,
                 categorical_covariate_keys: List[str],
                 cell_type_key: str,
                 delta_A_lambda_L1: float = 0.0,
                 use_delta_A: bool = True,
                 use_cat_bias: bool = True,
                 context_type: str = 'delta_A',
                 projection_amplitude_in: float = 1, projection_amplitude_out: float = 1,
                 ban_list: List[str] = None, weight_label: str = 'mode_of_action',
                 source_label: str = 'source', target_label: str = 'target',
                 bionet_params: Dict[str, float] = None,
                 activation_function: str = 'MML',
                 dtype: torch.dtype = torch.float32, device: str = 'cpu', seed: int = 888,
                 _num_self_prune_edges: Optional[int] = None,
                 rand_y_features: bool = False,
                 rand_y_samples: bool = False):
        """See upstream `SignalingModel` and `BioNetSCDeltaA` for parameters."""
        if expr is None or covariates is None:
            raise ValueError('SignalingModelDeltaA needs single-cell inputs: expr and covariates')

        super().__init__(net=net, X_in=X_in, y_out=y_out, expr=expr,
                         covariates=covariates, categorical_covariate_keys=categorical_covariate_keys,
                         projection_amplitude_in=projection_amplitude_in,
                         projection_amplitude_out=projection_amplitude_out,
                         ban_list=ban_list, weight_label=weight_label,
                         source_label=source_label, target_label=target_label,
                         bionet_params=bionet_params, activation_function=activation_function,
                         dtype=dtype, device=device, seed=seed,
                         _num_self_prune_edges=_num_self_prune_edges,
                         rand_y_features=rand_y_features, rand_y_samples=rand_y_samples)

        # Re-parse the network to get the original (target, source) edge list and mode of
        # action. Parsing is deterministic and recreates the same `node_idx_map`.
        edge_list, edge_MOA = self.parse_network(net, ban_list, weight_label, source_label, target_label)

        self.signaling_network = BioNetSCDeltaA(
            edge_list=edge_list,
            edge_MOA=edge_MOA,
            input_node_idx=self.input_layer.input_node_idx,
            n_network_nodes=len(self.node_idx_map),
            n_genes=self.expr.shape[1],
            covariates=covariates,
            categorical_covariate_keys=categorical_covariate_keys,
            cell_type_key=cell_type_key,
            delta_A_lambda_L1=delta_A_lambda_L1,
            use_delta_A=use_delta_A,
            use_cat_bias=use_cat_bias,
            context_type=context_type,
            activation_function=activation_function,
            bionet_params=bionet_params,
            _num_self_prune_edges=_num_self_prune_edges,
            dtype=self.dtype, device=self.device, seed=self.seed)
