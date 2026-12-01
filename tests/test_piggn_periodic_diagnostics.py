"""Smoke tests for PI-GNN periodic diagnostics + RPE ablation helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.model import PiGnnGritV10  # noqa: E402
from piggn_grit_v10.periodic_diagnostics import (  # noqa: E402
    SCHEMA_TOP_KEYS,
    fixed_subset_indices,
    format_periodic_diagnostics_report,
    is_periodic_diag_epoch,
    run_periodic_diagnostics,
)
from piggn_grit_v10.rpe import (  # noqa: E402
    RPE_DIM,
    RPE_FEATURE_NAMES,
    configure_rpe,
    rpe_channels_for_variant,
)
from piggn_grit_v10.rpe_ablation import (  # noqa: E402
    collect_rpe_channel_ablation,
    collect_rpe_mean_replacement_ablation,
    format_rpe_effectiveness_diagnostics,
    pair_encoder_input_weight_norms,
)


def test_fixed_subset_indices_reproducible():
    a = fixed_subset_indices(1000, 256, seed=0)
    b = fixed_subset_indices(1000, 256, seed=0)
    c = fixed_subset_indices(1000, 256, seed=1)
    assert a.shape == (256,)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert np.all(np.diff(a) >= 0)


def test_periodic_diag_cadence():
    assert is_periodic_diag_epoch(0)
    assert is_periodic_diag_epoch(1)
    assert is_periodic_diag_epoch(3)
    assert is_periodic_diag_epoch(6)
    assert not is_periodic_diag_epoch(2)
    assert not is_periodic_diag_epoch(5)
    assert not is_periodic_diag_epoch(4)


def test_rpe_feature_names_match_dim():
    assert len(RPE_FEATURE_NAMES) == RPE_DIM == 6
    assert rpe_channels_for_variant("a2") == 12
    assert rpe_channels_for_variant("a0") == 6


@pytest.fixture(scope="module")
def tiny_caches(tmp_path_factory):
    """Build two tiny GraphTopologyCache-like adapters from case57 if pypower present."""
    pytest.importorskip("pypower")
    configure_rpe("a2")
    from piggn_grit_v10.graph import graph_from_matpower_case
    from pypower.case57 import case57
    from pypower.runpf import runpf

    mpc, ok = runpf(case57())
    assert ok
    g = graph_from_matpower_case(mpc, rpe_variant="a2")

    # Minimal fake Split / cache for ablation + periodic smoke.
    class _Net:
        def __init__(self, g):
            self.types = g.types.cpu()
            self.ybus = g.ybus.cpu()
            self.branches = []

    class _Split:
        def __init__(self, g, n=8):
            self.name = "toy"
            self.count = n
            self.networks = [_Net(g)]
            self.network_index = torch.zeros(n, dtype=torch.long)
            self.demand_p = torch.zeros(n, g.num_buses)
            self.demand_q = torch.zeros(n, g.num_buses)
            self.supply_p = torch.zeros(n, g.num_buses)
            self.supply_q = torch.zeros(n, g.num_buses)
            self.voltage = g.target[:, 2].unsqueeze(0).expand(n, -1).contiguous()
            self.angle = g.target[:, 3].unsqueeze(0).expand(n, -1).contiguous()
            self.power_p = g.target[:, 0].unsqueeze(0).expand(n, -1).contiguous()
            self.power_q = g.target[:, 1].unsqueeze(0).expand(n, -1).contiguous()
            # Vary OP slightly.
            for i in range(n):
                self.demand_p[i] = g.x0[:, 0].cpu() * (0.95 + 0.01 * i)
                self.demand_q[i] = g.x0[:, 1].cpu() * (0.95 + 0.01 * i)
                self.power_p[i] = g.target[:, 0].cpu()
                self.power_q[i] = g.target[:, 1].cpu()

    from piggn_grit_v10.task11_data import GraphTopologyCache

    split = _Split(g, n=8)
    device = torch.device("cpu")
    cache = GraphTopologyCache(split, device, rpe_norm=None, rpe_variant="a2")
    return cache, cache


def test_rpe_mean_replacement_ablation(tiny_caches):
    cache, _ = tiny_caches
    configure_rpe("a2")
    from piggn_grit_v10.model import PiGnnGritConfig

    model = PiGnnGritV10(PiGnnGritConfig(rpe_dim=12))
    model.eval()
    indices = np.arange(min(4, cache.split.count), dtype=np.int64)
    baseline, rows, joint = collect_rpe_mean_replacement_ablation(
        model, cache, indices, eval_batch=2, lambda_physics=1.0
    )
    assert len(rows) == 12
    assert "pbl_mean" in baseline
    assert "L_phys_mse" in baseline
    assert "channel_std" in rows[0]
    assert "first_linear_rms_contrib" in rows[0]
    assert abs(baseline["total_loss"] - (baseline["state_mse"] + baseline["L_phys_mse"])) < 1e-6
    assert any(r["name"] == "VI_both" for r in joint)
    weights = pair_encoder_input_weight_norms(model, cache=cache)
    text = format_rpe_effectiveness_diagnostics(weights, baseline, rows)
    assert "MEAN-REPLACEMENT" in text
    assert "Z_dom_Re" in text
    assert "L_sup+λL_phys" in text


def test_rpe_zero_ablation_still_available(tiny_caches):
    cache, _ = tiny_caches
    configure_rpe("a2")
    from piggn_grit_v10.model import PiGnnGritConfig

    model = PiGnnGritV10(PiGnnGritConfig(rpe_dim=12))
    model.eval()
    indices = np.arange(min(4, cache.split.count), dtype=np.int64)
    baseline, rows = collect_rpe_channel_ablation(
        model, cache, indices, eval_batch=2, lambda_physics=1.0
    )
    assert len(rows) == 12
    assert "channel_l2" in rows[0]
    assert "pbl_mean" in baseline


def test_periodic_diagnostics_schema(tiny_caches, tmp_path):
    train_cache, val_cache = tiny_caches
    configure_rpe("a2")
    from piggn_grit_v10.model import PiGnnGritConfig

    model = PiGnnGritV10(PiGnnGritConfig(rpe_dim=12))
    scales = {"P": 1.0, "Q": 1.0, "V": 1.0, "theta": 1.0}
    report = run_periodic_diagnostics(
        model=model,
        train_cache=train_cache,
        val_cache=val_cache,
        epoch=0,
        out_dir=tmp_path,
        scales=scales,
        lambda_physics=1.0,
        eval_batch=2,
        subset_n=4,
        subset_seed=0,
    )
    for key in SCHEMA_TOP_KEYS:
        assert key in report, f"missing schema key {key}"
    assert report["weights_unchanged"] is True
    path = tmp_path / "periodic_diagnostics" / "diagnostics_epoch_000.json"
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["epoch"] == 0
    assert (tmp_path / "periodic_diagnostics" / "diagnostics_history.csv").is_file()
    text = format_periodic_diagnostics_report(report)
    for hdr in (
        "(D1) Physical state",
        "(D3) Physical prediction",
        "(D5) Supervised and physics",
        "(D13) Component-wise oracle",
        "end periodic diagnostics epoch 0",
    ):
        assert hdr in text
    assert "oracle PBL" in text
    assert "pred PBL" in text

    # D3: GT-normalized NMSE formula present; not Var(error).
    d3 = (report.get("D3") or {}).get("valid") or {}
    assert "Var(target)" in str(d3.get("nmse_formula", ""))
    assert "NMSE formula" in text

    # D5: module norms partition the same combined grad (no module > global).
    d5 = (report.get("D5") or {}).get("train") or {}
    mods = d5.get("grad_norm_by_module") or {}
    g_from_mods = float(d5.get("grad_norm_global_from_modules") or float("nan"))
    g_comb = float(
        (((d5.get("gradient_diagnostics") or {}).get("grad_norms") or {}).get("combined_full_batch"))
        or float("nan")
    )
    assert mods and np.isfinite(g_from_mods) and np.isfinite(g_comb)
    assert abs(g_from_mods - g_comb) / max(g_comb, 1e-12) < 1e-5
    assert max(float(v) for v in mods.values()) <= g_comb * (1 + 1e-5)
    assert "module formula" in text

    # D7: relative Frobenius present (not only |||H_a||-||H_b|||).
    d7 = (report.get("D7") or {}).get("valid") or {}
    if not d7.get("skipped"):
        row0 = (d7.get("layer_perturbation") or [None])[0]
        assert row0 is not None and "rel_frobenius" in row0 and "cosine" in row0
        assert "rel_frob" in text

    # D13: joint voltage oracles.
    d13 = (report.get("D13") or {}).get("valid") or {}
    for key in ("oracle_all_V", "oracle_all_theta", "oracle_all_V_mag_theta"):
        assert key in d13
    assert "oracle_all_theta" in text
    assert "oracle_all_V_mag_theta" in text
