"""Unit checks for PI-GNN diagnostics helpers (no PFΔ pack required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10 import (  # noqa: E402
    PiGnnGritConfig,
    PiGnnGritV10,
    configure_rpe,
    graph_from_matpower_case,
    power_physics_loss,
)
from piggn_grit_v10.diag_physics_grads import (  # noqa: E402
    check_decode_known_slots,
    check_physics_grad_wrt_params,
    check_physics_grad_wrt_state,
    inspect_physics_graph_code,
    known_mask,
    run_physics_gradient_verification,
    unknown_mask,
    variability_diagnostic,
)
from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK  # noqa: E402
from piggn_grit_v10.losses import supervised_loss_components  # noqa: E402
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus  # noqa: E402


def _case57_graph():
    from pypower.case57 import case57
    from pypower.runpf import runpf

    configure_rpe("a2")
    mpc, ok = runpf(case57())
    assert ok
    return graph_from_matpower_case(mpc, rpe_variant="a2")


def _model_a2() -> PiGnnGritV10:
    configure_rpe("a2")
    return PiGnnGritV10(PiGnnGritConfig(rpe_dim=12))


def test_gt_pbl_near_zero_on_matpower_solution():
    g = _case57_graph()
    per = pbl_per_bus(nodal_power_residual(g.target, g.ybus))
    assert float(per.mean()) < 1e-3


def test_microbatch_grad_matches_full_mean():
    """Train-style micro accumulation should match one full-batch mean backward."""
    g = _case57_graph()
    model = _model_a2()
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
    # Diag gate is 5e-3 (non-blocking) for large PFΔ float32 batches; tiny MATPOWER
    # synthetic batch should still be much tighter.
    assert float(rel) < 5e-3


def test_physics_state_grad_matches_fd():
    """A1: autograd dL_phys/dXhat matches central FD on unknowns (MATPOWER case57)."""
    g = _case57_graph()
    # Away from exact solution so grads are well-conditioned.
    state = g.x0.clone()
    report = check_physics_grad_wrt_state(
        state, g.ybus, g.types, eps=1e-3, max_unknown_checks=24, max_known_checks=8
    )
    assert report["unknown_fd_check"]["pass"], report["unknown_fd_check"]
    assert report["known_fd_check"]["pass"], report["known_fd_check"]
    assert report["grad_norm_unknown"] > 0.0


def test_physics_param_grads_flow_and_match_fd():
    """A2: L_phys grads reach enc/dec/layers; FD spot-check on parameters."""
    g = _case57_graph()
    model = _model_a2()
    assert check_decode_known_slots(model, g)["pass"]
    report = check_physics_grad_wrt_params(model, g, eps=1e-4, n_param_fd=4)
    assert report["physics_param_grads_nonzero"]
    assert report["decoder_grads_nonzero"]
    assert report["encoder_grads_nonzero"]
    assert report["layer_grads_nonzero"]
    assert report["param_fd_pass_rate"] >= 0.75, report["param_fd_checks"]
    code = inspect_physics_graph_code()
    assert not code["graph_break_detected"]


def test_physics_gradient_verification_suite():
    g = _case57_graph()
    model = _model_a2()
    report = run_physics_gradient_verification(model, g)
    assert report["overall_pass"], report["verdict"]


def test_unknown_known_masks_partition():
    types = torch.tensor([TYPE_PQ, TYPE_PV, TYPE_SLACK])
    u = unknown_mask(types)
    k = known_mask(types)
    assert bool((u & k).sum() == 0)
    assert bool((u | k).all())


def test_variability_diagnostic_synthetic_collapse():
    """B: gamma near 0 and low corr when predictions are constant across scenarios."""

    class _FakeSplit:
        count = 8

    class _FakeStatic:
        def __init__(self, types, ybus_like_graph):
            g = ybus_like_graph
            self.types = g.types
            self.edge_attr = g.edge_attr
            self.edge_index = g.edge_index
            self.spectral_rpe = g.spectral_rpe
            self.island_mask = g.island_mask
            self.ground_index = g.ground_index
            self.num_buses = g.num_buses
            self.ybus = g.ybus

    class _FakeCache:
        def __init__(self, g):
            self.split = _FakeSplit()
            self._g = g
            self._static = _FakeStatic(g.types, g)

        def iter_same_topo_batches(self, order, batch_size):
            # Varying targets, constant x0 -> model will still vary unless we stub it.
            n = len(order)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                b = len(idx)
                x0 = self._g.x0.unsqueeze(0).expand(b, -1, -1).contiguous()
                # Distinct true unknowns per scenario.
                target = self._g.target.unsqueeze(0).expand(b, -1, -1).contiguous().clone()
                for j, scen in enumerate(idx):
                    scale = 0.8 + 0.05 * float(scen)
                    target[j, :, 0] *= scale
                    target[j, :, 1] *= scale
                    target[j, :, 3] = target[j, :, 3] + 0.01 * float(scen)
                yield self._static, x0, target

    g = _case57_graph()
    cache = _FakeCache(g)

    class _ConstModel(torch.nn.Module):
        def forward_batch(self, **kwargs):
            x0 = kwargs["x0"]
            # Collapse: always emit the same assembled state (first scenario's x0).
            return x0[:1].expand_as(x0).contiguous()

    report = variability_diagnostic(_ConstModel(), cache, eval_batch=4, max_scenarios=8)
    assert not report["skipped"]
    assert report["gamma_all_unknowns"]["median"] < 0.05
    assert report["suspicion_average_solution"] is True
