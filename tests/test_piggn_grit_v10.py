"""Validation checks for PI-GNN–GRIT v1.0 (spec §18)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10 import (  # noqa: E402
    PiGnnGritV10,
    compute_spectral_rpe,
    graph_from_matpower_case,
    power_physics_loss,
    supervised_loss,
)
from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK  # noqa: E402


@pytest.fixture(scope="module")
def case57_graph():
    from pypower.case57 import case57
    from pypower.runpf import runpf

    mpc, ok = runpf(case57())
    assert ok
    return graph_from_matpower_case(mpc)


def test_forward_shape(case57_graph):
    model = PiGnnGritV10()
    out = model(case57_graph)
    assert out.shape == (57, 4)
    assert torch.isfinite(out).all()


def test_rpe_moore_penrose(case57_graph):
    y = case57_graph.ybus.cpu().numpy().astype(np.complex128)
    r = compute_spectral_rpe(y)
    assert r.shape == (57, 57, 6)
    z = np.linalg.pinv(y)
    assert np.isfinite(r).all() and np.isfinite(z).all()
    assert abs(z[0, 0]) > 0


def test_physics_loss_at_solution(case57_graph):
    l = power_physics_loss(case57_graph.target, case57_graph.ybus)
    assert l.item() < 1e-4


def test_ground_embedding_fixed(case57_graph):
    model = PiGnnGritV10()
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
    model = PiGnnGritV10()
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
    model = PiGnnGritV10()
    out = model(case57_graph)
    loss = supervised_loss(out, case57_graph.target, case57_graph.types) + power_physics_loss(
        out, case57_graph.ybus
    )
    loss.backward()
    assert model.dec_pq.net[0].weight.grad is not None