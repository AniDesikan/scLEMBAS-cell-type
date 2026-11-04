"""The dense-per-cell-type steady-state loop equals the edge-list loop (outputs and gradients)."""

import pytest
import torch

from test_edge_model_smoke import batch_tensors, build
from test_node_gain_and_predict import build_node_gain


@pytest.mark.parametrize('kind', ['delta_A', 'node_gain'])
def test_dense_equals_edge_list(kind):
    mod, obs = build() if kind == 'delta_A' else build_node_gain()
    sn = mod.signaling_network
    with torch.no_grad():
        sn.context_parameter().normal_(0, 0.05)
    X, cov, expr = batch_tensors(mod, obs)
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(1))
    X, cov, expr = X[perm], cov[perm], expr[perm]   # cell types interleaved in the batch

    def run(impl):
        sn.steady_state_impl = impl
        mod.zero_grad()
        mod.eval()
        torch.manual_seed(0)
        y, _, _ = mod(X, cov, expr)
        (y ** 2).sum().backward()
        grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
        return y.detach(), grads

    y_edge, g_edge = run('edge_list')
    y_dense, g_dense = run('dense_per_type')
    torch.testing.assert_close(y_dense, y_edge, rtol=1e-5, atol=1e-6)
    assert set(g_dense) == set(g_edge)
    for n in g_edge:
        torch.testing.assert_close(g_dense[n], g_edge[n], rtol=1e-4, atol=1e-6, msg=n)
    sn.steady_state_impl = 'edge_list'
