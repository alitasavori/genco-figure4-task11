"""Validation checks for PI-GNN–GRIT v1.0 (spec §18 + graph corrections)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10 import (  # noqa: E402
    PiGnnGritConfig,
    PiGnnGritV10,
    check_moore_penrose,
    compute_spectral_rpe,
    configure_rpe,
    graph_from_matpower_case,
    pbl_stats,
    power_physics_loss,
    supervised_loss,
    supervised_loss_components,
)
from piggn_grit_v10.graph import (  # noqa: E402
    TYPE_PQ,
    TYPE_PV,
    TYPE_SLACK,
    PowerFlowGraph,
    initialize_physical_state,
)


@pytest.fixture(scope="module")
def case57_graph():
    from pypower.case57 import case57
    from pypower.runpf import runpf

    configure_rpe("a2")
    mpc, ok = runpf(case57())
    assert ok
    g = graph_from_matpower_case(mpc, rpe_variant="a2")
    assert g.spectral_rpe.shape[-1] == 12
    return g


def _model_a2() -> PiGnnGritV10:
    configure_rpe("a2")
    return PiGnnGritV10(PiGnnGritConfig(rpe_dim=12))


def test_forward_shape(case57_graph):
    model = _model_a2()
    out = model(case57_graph)
    assert out.shape == (57, 4)
    assert torch.isfinite(out).all()
    # Near-zero decoder heads => near-identity corrections at construction.
    assert torch.allclose(out, case57_graph.x0, atol=5e-3)


def test_forward_batch_matches_single(case57_graph):
    model = _model_a2()
    model.eval()
    g = case57_graph
    x0 = torch.stack([g.x0, g.x0 * 0.99 + 0.01], dim=0)
    with torch.no_grad():
        batched = model.forward_batch(
            x0=x0,
            types=g.types,
            edge_attr=g.edge_attr,
            edge_index=g.edge_index,
            spectral_rpe=g.spectral_rpe,
            island_mask=g.island_mask,
            ground_index=g.ground_index,
            num_buses=g.num_buses,
        )
        g0 = PowerFlowGraph(
            num_buses=g.num_buses,
            types=g.types,
            x0=x0[0],
            target=g.target,
            edge_index=g.edge_index,
            edge_attr=g.edge_attr,
            ybus=g.ybus,
            spectral_rpe=g.spectral_rpe,
            island_mask=g.island_mask,
            ground_index=g.ground_index,
        )
        single = model(g0)
    assert batched.shape == (2, 57, 4)
    assert torch.allclose(batched[0], single, atol=1e-5, rtol=1e-4)


def test_rpe_moore_penrose(case57_graph):
    y = case57_graph.ybus.cpu().numpy().astype(np.complex128)
    r = compute_spectral_rpe(y, variant="a0")
    assert r.shape[-1] == 6
    z = np.linalg.pinv(y)
    res = check_moore_penrose(y, z)
    assert res["YZY"] < 1e-2
    assert res["ZYZ"] < 1e-2
    assert np.isfinite(r).all()
    r12 = compute_spectral_rpe(y, variant="a2")
    assert r12.shape[-1] == 12
    assert np.isfinite(r12).all()


def test_physics_loss_at_solution(case57_graph):
    l = power_physics_loss(case57_graph.target, case57_graph.ybus)
    assert l.item() < 1e-4


def test_pbl_at_solution(case57_graph):
    stats = pbl_stats(case57_graph.target, case57_graph.ybus)
    assert stats["pbl_mean"] < 1e-3


def test_ground_embedding_fixed(case57_graph):
    model = _model_a2()
    h_g0 = model.enc_ground(case57_graph.x0.new_tensor([0.0, 0.0]))
    h = model.encode_nodes(case57_graph.x0, case57_graph.types)
    h = torch.cat([h, h_g0.unsqueeze(0)], dim=0)
    z = model.enc_edge(case57_graph.edge_attr)
    p = model.enc_pair(case57_graph.spectral_rpe)
    r = case57_graph.spectral_rpe
    for layer in model.layers:
        h_new, p = layer(
            h,
            z,
            case57_graph.edge_index,
            p,
            r,
            case57_graph.types,
            case57_graph.island_mask,
            case57_graph.ground_index,
        )
        assert torch.allclose(h_new[-1], h[-1])
        h = h_new


def test_specified_quantities_preserved(case57_graph):
    model = _model_a2()
    x0 = case57_graph.x0
    out = model(case57_graph)
    types = case57_graph.types
    pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
    assert torch.allclose(out[pq, 0], x0[pq, 0])
    assert torch.allclose(out[pq, 1], x0[pq, 1])
    assert torch.allclose(out[pv, 0], x0[pv, 0])
    assert torch.allclose(out[pv, 2], x0[pv, 2])
    assert torch.allclose(out[slack, 2], x0[slack, 2])
    assert torch.allclose(out[slack, 3], x0[slack, 3])


def test_physics_gradients(case57_graph):
    model = _model_a2()
    out = model(case57_graph)
    loss = supervised_loss(out, case57_graph.target, case57_graph.types) + power_physics_loss(
        out, case57_graph.ybus
    )
    loss.backward()
    assert model.dec_pq.net[0].weight.grad is not None


def test_shunt_edges_bidirectional(case57_graph):
    g = case57_graph.ground_index
    recv, send = case57_graph.edge_index[0].tolist(), case57_graph.edge_index[1].tolist()
    has_g2bus = any(r == g and s < g for r, s in zip(recv, send))
    has_bus2g = any(s == g and r < g for r, s in zip(recv, send))
    assert has_g2bus and has_bus2g


def test_series_edges_exclude_line_charging(case57_graph):
    """Series edge b must match 1/x only, not 1/x + BR_B/2."""
    from pypower.case57 import case57
    from pypower.ext2int import ext2int
    from pypower.idx_brch import BR_R, BR_X, BR_B, F_BUS, T_BUS, BR_STATUS

    branch = ext2int(case57())["branch"]
    g = case57_graph
    for row in branch:
        if int(row[BR_STATUS]) <= 0 or float(row[BR_B]) == 0.0:
            continue
        i, j = int(row[F_BUS]), int(row[T_BUS])
        z = complex(float(row[BR_R]), float(row[BR_X]))
        if abs(z) < 1e-12:
            continue
        y = 1.0 / z
        b_series = float(y.imag)
        recv, send = g.edge_index[0], g.edge_index[1]
        mask = (recv == i) & (send == j)
        if not bool(mask.any()):
            continue
        b_edge = float(g.edge_attr[mask][0, 1])
        assert abs(b_edge - b_series) < 1e-5
        assert abs(b_edge - (b_series + float(row[BR_B]) / 2)) > 1e-4
        break
    else:
        pytest.skip("no in-service branch with BR_B>0 found")


def test_slack_q_uses_initialized_pv_q():
    types = np.array([TYPE_SLACK, TYPE_PV, TYPE_PQ])
    pd = np.array([0.0, 0.0, 0.5])
    qd = np.array([0.0, 0.0, 0.5])
    pg = np.array([0.0, 1.0, 0.0])
    vm = np.ones(3)
    va = np.zeros(3)
    x0 = initialize_physical_state(types, pd, qd, pg, vm, va)
    assert x0[1, 1] == 0.0
    assert x0[2, 1] == -0.5
    assert abs(x0[0, 1] - 0.5) < 1e-9


def test_pq_init_uses_specified_qg():
    """PQ with fixed reactive generation: Q0 = QG_spec − QD (not −QD alone)."""
    types = np.array([TYPE_SLACK, TYPE_PQ])
    pd = np.array([0.0, 0.4])
    qd = np.array([0.0, 0.2])
    pg = np.array([0.0, 0.1])
    qg_spec = np.array([0.0, 0.3])
    vm = np.ones(2)
    va = np.zeros(2)
    x0 = initialize_physical_state(types, pd, qd, pg, vm, va, qg_spec=qg_spec)
    assert abs(x0[1, 0] - (0.1 - 0.4)) < 1e-9
    assert abs(x0[1, 1] - (0.3 - 0.2)) < 1e-9
    # Slack closes initialized injections (not solved targets).
    assert abs(x0[0, 0] + x0[1, 0]) < 1e-9
    assert abs(x0[0, 1] + x0[1, 1]) < 1e-9


def test_pv_init_ignores_qg_spec():
    types = np.array([TYPE_SLACK, TYPE_PV])
    pd = np.zeros(2)
    qd = np.zeros(2)
    pg = np.array([0.0, 1.0])
    qg_spec = np.array([0.0, 0.99])  # would be target leakage if used
    x0 = initialize_physical_state(types, pd, qd, pg, np.ones(2), np.zeros(2), qg_spec=qg_spec)
    assert x0[1, 1] == 0.0


def test_signed_sqrt_stable_near_zero():
    from piggn_grit_v10.layers import signed_sqrt

    x = torch.tensor([-1e-20, 0.0, 1e-20], requires_grad=True)
    y = signed_sqrt(x)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_shunt_from_ybus_matches_row_sum():
    from piggn_grit_v10.graph import shunt_from_ybus_row_sum

    y = np.array([[1 + 2j, -0.5j], [-0.5j, 0.5 + 1j]], dtype=np.complex128)
    g, b = shunt_from_ybus_row_sum(y)
    assert abs(g[0] - 1.0) < 1e-12
    assert abs(b[0] - 1.5) < 1e-12


def test_supervised_components_sum():
    types = torch.tensor([TYPE_PQ, TYPE_PV, TYPE_SLACK])
    x = torch.randn(3, 4)
    parts = supervised_loss_components(x, x + 0.1, types)
    assert torch.allclose(parts["sup"], parts["PQ"] + parts["PV"] + parts["Slack"])