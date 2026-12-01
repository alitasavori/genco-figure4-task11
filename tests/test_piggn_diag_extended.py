"""Unit checks for extended PI-GNN diagnostics (mean-corr, direct opt, FP microbatch)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.diag_extended import (  # noqa: E402
    assemble_from_unknowns,
    direct_physics_optimize,
    extract_unknowns,
    microbatch_grad_full_precision,
    per_type_variable_breakdowns,
)
from piggn_grit_v10.diag_physics_grads import unknown_mask  # noqa: E402
from piggn_grit_v10.graph import graph_from_matpower_case  # noqa: E402
from piggn_grit_v10.losses import DEFAULT_SUPERVISED_SCALES  # noqa: E402
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10  # noqa: E402
from piggn_grit_v10.rpe import configure_rpe  # noqa: E402
from piggn_grit_v10.sweep_lambda_physics import DEFAULT_LAMBDAS  # noqa: E402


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


def test_default_lambda_grid_includes_heuristics():
    assert DEFAULT_LAMBDAS == (0.0, 1.0, 3.0, 10.0, 15.0, 30.0)
    assert 15.0 in DEFAULT_LAMBDAS  # equal-grad heuristic
    assert 3.0 in DEFAULT_LAMBDAS  # FO lower-bound neighborhood (~2.84)


def test_assemble_unknowns_roundtrip():
    g = _case57_graph()
    u = extract_unknowns(g.target, g.types)
    rebuilt = assemble_from_unknowns(g.x0, g.types, u)
    um = unknown_mask(g.types)
    assert torch.allclose(rebuilt[um], g.target[um])
    km = ~um
    assert torch.allclose(rebuilt[km], g.x0[km])


def test_direct_physics_opt_improves_from_x0():
    g = _case57_graph()
    report = direct_physics_optimize(g, steps=80, lr=5e-3, init="x0", seed=0)
    assert report["n_unknowns"] > 0
    assert report["after"]["L_phys"] < report["before"]["L_phys"]
    assert len(report["history"]) >= 2


def test_per_type_variable_breakdown_keys():
    g = _case57_graph()

    class _FakeSplit:
        count = 4

    class _FakeStatic:
        def __init__(self, graph):
            self.types = graph.types
            self.edge_attr = graph.edge_attr
            self.edge_index = graph.edge_index
            self.spectral_rpe = graph.spectral_rpe
            self.island_mask = graph.island_mask
            self.ground_index = graph.ground_index
            self.num_buses = graph.num_buses
            self.ybus = graph.ybus

    class _FakeCache:
        def __init__(self, graph):
            self.split = _FakeSplit()
            self._g = graph
            self._static = _FakeStatic(graph)

        def iter_same_topo_batches(self, order, batch_size):
            bs = min(int(batch_size), len(order))
            x0 = torch.stack([self._g.x0] * bs, dim=0)
            tgt = torch.stack([self._g.target] * bs, dim=0)
            # Slight OP diversity so grads are nonzero.
            x0 = x0 + 0.01 * torch.randn_like(x0)
            yield self._static, x0, tgt

    model = _model_a2()
    br = per_type_variable_breakdowns(
        model, _FakeCache(g), scales=dict(DEFAULT_SUPERVISED_SCALES), batch_size=4, seed=0
    )
    for k in ("L_sup", "L_phys", "L_PQ", "L_PV", "L_Slack"):
        assert k in br["grad_norms"]
        assert np.isfinite(br["grad_norms"][k])
    assert "phys_over_sup" in br["grad_norm_ratios"]
    assert "all" in br["pbl_by_bus_type"]


def test_microbatch_full_precision_fp32_passes():
    g = _case57_graph()

    class _FakeSplit:
        count = 4

    class _FakeStatic:
        def __init__(self, graph):
            self.types = graph.types
            self.edge_attr = graph.edge_attr
            self.edge_index = graph.edge_index
            self.spectral_rpe = graph.spectral_rpe
            self.island_mask = graph.island_mask
            self.ground_index = graph.ground_index
            self.num_buses = graph.num_buses
            self.ybus = graph.ybus

    class _FakeCache:
        def __init__(self, graph):
            self.split = _FakeSplit()
            self._g = graph
            self._static = _FakeStatic(graph)

        def iter_same_topo_batches(self, order, batch_size):
            bs = min(int(batch_size), len(order))
            x0 = torch.stack([self._g.x0 + 0.01 * torch.randn_like(self._g.x0) for _ in range(bs)])
            tgt = torch.stack([self._g.target] * bs, dim=0)
            yield self._static, x0, tgt

    model = _model_a2()
    report = microbatch_grad_full_precision(
        model,
        _FakeCache(g),
        lambda_physics=1.0,
        scales=dict(DEFAULT_SUPERVISED_SCALES),
        batch_size=4,
        micro_batch=2,
        dtypes=(torch.float32,),
        seed=0,
    )
    assert report["no_autocast"] is True
    assert report["by_dtype"]["float32"]["pass"]
