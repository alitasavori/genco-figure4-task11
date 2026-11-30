"""Batched L_phys must use I=YV (same residual family as PBL)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, graph_from_matpower_case  # noqa: E402
from piggn_grit_v10.losses import (  # noqa: E402
    power_physics_loss,
    power_physics_pbl,
    power_residuals,
)
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus  # noqa: E402


@pytest.fixture(scope="module")
def case57_graph():
    pytest.importorskip("pypower")
    from pypower.case57 import case57
    from pypower.runpf import runpf

    mpc, ok = runpf(case57())
    assert ok
    return graph_from_matpower_case(mpc)


def _mean_abs_r(r: torch.Tensor) -> float:
    return float(torch.sqrt(r[..., 0].pow(2) + r[..., 1].pow(2)).mean())


def _mean_sq_r(r: torch.Tensor) -> float:
    return float((r[..., 0].pow(2) + r[..., 1].pow(2)).mean())


def test_gt_batched_l_phys_and_pbl_near_zero(case57_graph):
    y = case57_graph.ybus
    gt = case57_graph.target
    gt_b = gt.unsqueeze(0).expand(4, -1, -1).contiguous()

    l2 = float(power_physics_loss(gt, y))
    lb = float(power_physics_loss(gt_b, y))
    pbl_b = float(power_physics_pbl(gt_b, y))
    pbl_eval = float(pbl_per_bus(nodal_power_residual(gt_b, y)).mean())

    assert l2 < 1e-8
    assert lb < 1e-8, f"batched L_phys on GT must be ~0, got {lb}"
    assert pbl_b < 1e-5
    assert pbl_eval < 1e-5
    assert abs(lb - l2) < 1e-8


def test_batched_residuals_match_single_and_metrics(case57_graph):
    y = case57_graph.ybus
    x = case57_graph.x0
    x_b = x.unsqueeze(0).expand(3, -1, -1).contiguous()

    r2 = power_residuals(x, y)
    rb = power_residuals(x_b, y)
    re = nodal_power_residual(x_b, y)

    assert torch.allclose(rb[0], r2, atol=1e-5, rtol=1e-4)
    assert torch.allclose(rb, re, atol=1e-4, rtol=1e-3)


def test_pq_angle_oracle_moves_l_phys_with_pbl(case57_graph):
    """Replacing PQ θ on a non-feasible state must change both PBL and L_phys."""
    y = case57_graph.ybus
    types = case57_graph.types
    x0 = case57_graph.x0
    gt = case57_graph.target
    # Start from x0 (non-feasible); oracle-replace PQ angles with GT.
    state = x0.unsqueeze(0).clone()
    tgt = gt.unsqueeze(0)
    pq = types == TYPE_PQ

    before_r = power_residuals(state, y)
    before_pbl = _mean_abs_r(before_r)
    before_phys = _mean_sq_r(before_r)

    state_ora = state.clone()
    state_ora[:, pq, 3] = tgt[:, pq, 3]
    after_r = power_residuals(state_ora, y)
    after_pbl = _mean_abs_r(after_r)
    after_phys = _mean_sq_r(after_r)

    assert before_pbl > 1e-3
    assert abs(after_pbl - before_pbl) > 1e-4
    assert abs(after_phys - before_phys) > 1e-5, (
        f"L_phys must move with PBL on PQ-angle oracle; "
        f"before={before_phys} after={after_phys} pbl {before_pbl}->{after_pbl}"
    )


def test_oracle_all_unknowns_near_gt_physics(case57_graph):
    """Known slots from x0 + unknown slots from GT ⇒ near-zero residual (oracle decode)."""
    y = case57_graph.ybus
    types = case57_graph.types
    x0 = case57_graph.x0.unsqueeze(0)
    gt = case57_graph.target.unsqueeze(0)
    state = x0.clone()
    pq, pv = types == TYPE_PQ, types == TYPE_PV
    slack = ~(pq | pv)
    if pq.any():
        state[:, pq, 2] = gt[:, pq, 2]
        state[:, pq, 3] = gt[:, pq, 3]
    if pv.any():
        state[:, pv, 1] = gt[:, pv, 1]
        state[:, pv, 3] = gt[:, pv, 3]
    if slack.any():
        state[:, slack, 0] = gt[:, slack, 0]
        state[:, slack, 1] = gt[:, slack, 1]

    l_phys = float(power_physics_loss(state, y))
    pbl = float(power_physics_pbl(state, y))
    assert l_phys < 1e-6, f"oracle-all-unknowns L_phys={l_phys}"
    assert pbl < 1e-4, f"oracle-all-unknowns PBL={pbl}"


def test_autograd_theta_matches_central_fd(case57_graph):
    """∂L_phys/∂θ via autograd vs float64 central FD on a non-feasible state."""
    y = case57_graph.ybus.detach()
    x = case57_graph.x0.detach().clone().unsqueeze(0).requires_grad_(True)
    loss = power_physics_loss(x, y)
    loss.backward()
    g_theta = x.grad[0, :, 3].detach().double()

    x0 = case57_graph.x0.detach().double().unsqueeze(0)
    y64 = y.to(torch.complex128)
    eps = 1e-6
    fd = torch.zeros_like(g_theta)
    for i in range(x0.shape[1]):
        xp = x0.clone()
        xm = x0.clone()
        xp[0, i, 3] += eps
        xm[0, i, 3] -= eps

        def _l(state):
            v = torch.polar(state[0, :, 2], state[0, :, 3])
            i_calc = y64 @ v
            s_calc = v * i_calc.conj()
            s_hat = torch.complex(state[0, :, 0], state[0, :, 1])
            r = s_hat - s_calc
            return (r.real.pow(2) + r.imag.pow(2)).mean()

        fd[i] = (_l(xp) - _l(xm)) / (2 * eps)

    # Relative agreement on buses with non-trivial grad.
    mask = g_theta.abs() > 1e-6
    if mask.any():
        rel = ((g_theta - fd).abs() / g_theta.abs().clamp_min(1e-12))[mask]
        assert float(rel.median()) < 0.05
        assert float(rel.max()) < 0.5
