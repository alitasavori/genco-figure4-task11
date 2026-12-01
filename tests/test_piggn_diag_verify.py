"""Unit tests for diag_verify / spectral A5 weights / batch isolation / grads."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.diag_verify import (  # noqa: E402
    batch_isolation_check,
    cache_alignment_report,
    grad_consistency_check,
    parse_fraction_from_out_dir,
    verify_rpe_reconstruction,
)
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10  # noqa: E402
from piggn_grit_v10.rpe import configure_rpe, spectral_energy_diagnostics  # noqa: E402


def test_parse_fraction_tags():
    assert parse_fraction_from_out_dir("x_f0p3") == 0.3
    assert parse_fraction_from_out_dir("x_f1") == 1.0
    assert parse_fraction_from_out_dir("untagged") is None


def test_a5_spectral_reports_mhalf_not_only_inv():
    rng = np.random.default_rng(0)
    # Small SPD-like Ybus surrogate.
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    y = a @ a.conj().T + np.eye(8) * 0.5
    e = spectral_energy_diagnostics(y, variant="a5")
    assert e["active_weight"] == "1/sqrt(sigma)"
    assert "energy_frac_dom_mhalf" in e
    assert "mode1_mhalf" in e
    assert np.isfinite(e["mode1_mhalf"])
    # mhalf coeff must be sqrt of inv coeff for the same retained mode.
    assert abs(e["mode1_mhalf"] - np.sqrt(e["mode1_inv"])) < 1e-9


def test_verify_rpe_a4_a5_abs_rel():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    y = a @ a.conj().T + np.eye(6)
    for v in ("a4", "a5"):
        rep = verify_rpe_reconstruction(y, variant=v, rcond=1e-10)
        assert rep["pass_channel_count"]
        err = rep["rpe_vs_stack"]
        assert err["max_abs"] < 1e-4
        assert err["fro_rel"] < 1e-5


@pytest.fixture(scope="module")
def tiny_case_graph():
    pytest.importorskip("pypower")
    from pypower.case57 import case57
    from pypower.runpf import runpf
    from piggn_grit_v10.graph import graph_from_matpower_case

    configure_rpe("a4")
    mpc, ok = runpf(case57())
    assert ok
    return graph_from_matpower_case(mpc, rpe_variant="a4")


def test_batch_isolation_and_grad(tiny_case_graph):
    g = tiny_case_graph
    configure_rpe("a4")
    model = PiGnnGritV10(PiGnnGritConfig(rpe_dim=6))
    model.eval()

    # Minimal fake cache duck-type for isolation / grad.
    class _Split:
        count = 2
        network_index = torch.zeros(2, dtype=torch.long)

    class _Cache:
        split = _Split()

        def batch_tensors(self, idx):
            idx = np.asarray(idx, dtype=np.int64)
            b = int(idx.size)
            x0 = torch.stack([g.x0 * (1.0 - 0.01 * float(i)) for i in idx], dim=0)
            tgt = torch.stack([g.target for _ in idx], dim=0)

            class S:
                types = g.types
                edge_attr = g.edge_attr
                edge_index = g.edge_index
                spectral_rpe = g.spectral_rpe
                island_mask = g.island_mask
                ground_index = g.ground_index
                num_buses = g.num_buses
                ybus = g.ybus

            return S(), x0, tgt

        def graph_at(self, i):
            return g

    cache = _Cache()
    iso = batch_isolation_check(model, cache, i=0, j=1)
    assert iso.get("pass_isolation", False)
    assert iso.get("pass_order", False)

    grads = grad_consistency_check(model, cache, index=0)
    assert grads["pass_finite_grads"]
    assert grads["pass_eval_deterministic"]


def test_cache_alignment_report_same_ybus(tiny_case_graph):
    g = tiny_case_graph

    class _Net:
        ybus = g.ybus

    class _Split:
        count = 3
        networks = [_Net()]

    class _Cache:
        def __init__(self, variant):
            self.split = _Split()
            self.rpe_variant = variant
            self.spectral_rpe_dim = 6

    rep = cache_alignment_report(_Cache("a4"), _Cache("a5"))
    assert rep["pass_same_count"]
    assert rep["pass_same_ybus0"]


def test_eval_batch_pbl_respects_scales(tiny_case_graph):
    from piggn_grit_v10.rpe_ablation import eval_batch_pbl

    g = tiny_case_graph
    configure_rpe("a4")
    model = PiGnnGritV10(PiGnnGritConfig(rpe_dim=6))

    class _Split:
        count = 2
        network_index = torch.zeros(2, dtype=torch.long)

    class _Cache:
        split = _Split()
        rpe_variant = "a4"

        def batch_tensors(self, idx):
            idx = np.asarray(idx, dtype=np.int64)

            class S:
                types = g.types
                edge_attr = g.edge_attr
                edge_index = g.edge_index
                spectral_rpe = g.spectral_rpe
                island_mask = g.island_mask
                ground_index = g.ground_index
                num_buses = g.num_buses
                ybus = g.ybus

            x0 = torch.stack([g.x0 for _ in idx], dim=0)
            tgt = torch.stack([g.target for _ in idx], dim=0)
            return S(), x0, tgt

    cache = _Cache()
    idx = np.asarray([0, 1], dtype=np.int64)
    m1 = eval_batch_pbl(model, cache, idx, scales={"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1})
    m2 = eval_batch_pbl(model, cache, idx, scales={"P": 10.0, "Q": 10.0, "V": 1.0, "theta": 1.0})
    # Larger scales → smaller scaled MSE (same absolute error).
    assert m2["state_mse"] < m1["state_mse"]
