"""Unit checks for PI-GNN diagnostics helpers (no PFΔ pack required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10 import PiGnnGritV10, graph_from_matpower_case, power_physics_loss  # noqa: E402
from piggn_grit_v10.losses import supervised_loss_components  # noqa: E402
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus  # noqa: E402


def _case57_graph():
    from pypower.case57 import case57
    from pypower.runpf import runpf

    mpc, ok = runpf(case57())
    assert ok
    return graph_from_matpower_case(mpc)


def test_gt_pbl_near_zero_on_matpower_solution():
    g = _case57_graph()
    per = pbl_per_bus(nodal_power_residual(g.target, g.ybus))
    assert float(per.mean()) < 1e-3


def test_microbatch_grad_matches_full_mean():
    """Train-style micro accumulation should match one full-batch mean backward."""
    g = _case57_graph()
    model = PiGnnGritV10()
    params = [p for p in model.parameters() if p.requires_grad]
    x0 = torch.stack([g.x0, g.x0 * 0.98 + 0.02, g.x0 * 1.01 - 0.01, g.x0], dim=0)
    target = torch.stack([g.target] * 4, dim=0)
    scales = {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1}
    lam = 1.0
    bs = 4
    micro = 2

    def loss_on(xb, tb):
        pred = model.forward_batch(
            x0=xb,
            types=g.types,
            edge_attr=g.edge_attr,
            edge_index=g.edge_index,
            spectral_rpe=g.spectral_rpe,
            island_mask=g.island_mask,
            ground_index=g.ground_index,
            num_buses=g.num_buses,
        )
        parts = supervised_loss_components(pred, tb, g.types, scales)
        l_phys = power_physics_loss(pred, g.ybus)
        return parts["sup"] + lam * l_phys

    def flat_grad():
        chunks = []
        for p in params:
            if p.grad is None:
                chunks.append(p.detach().new_zeros(p.numel()))
            else:
                chunks.append(p.grad.detach().reshape(-1))
        return torch.cat(chunks)

    model.zero_grad(set_to_none=True)
    for start in range(0, bs, micro):
        xb = x0[start : start + micro]
        tb = target[start : start + micro]
        (loss_on(xb, tb) * (xb.shape[0] / bs)).backward()
    g_micro = flat_grad()

    model.zero_grad(set_to_none=True)
    loss_on(x0, target).backward()
    g_full = flat_grad()

    rel = (g_micro - g_full).norm() / g_full.norm().clamp_min(1e-12)
    # Mean-reduction over unequal micro chunks has mild float drift; 1e-4 matches diag pass.
    assert float(rel) < 1e-4
