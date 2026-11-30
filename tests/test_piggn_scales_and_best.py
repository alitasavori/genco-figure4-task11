"""Unit checks: train-data supervised scales + best-val checkpoint selection helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK  # noqa: E402
from piggn_grit_v10.losses import (  # noqa: E402
    DEFAULT_SUPERVISED_SCALES,
    fit_supervised_scales,
    supervised_loss_components,
)


def test_fit_supervised_scales_matches_std():
    types = torch.tensor([TYPE_PQ, TYPE_PQ, TYPE_PV, TYPE_SLACK])
    # M scenarios, N buses, 4 channels
    rng = np.random.default_rng(0)
    tgt = np.zeros((64, 4, 4), dtype=np.float64)
    tgt[:, :, 2] = 1.0 + 0.05 * rng.standard_normal((64, 4))  # V
    tgt[:, :, 3] = 0.2 * rng.standard_normal((64, 4))  # theta
    tgt[:, :, 1] = 0.3 * rng.standard_normal((64, 4))  # Q
    tgt[:, :, 0] = 0.4 * rng.standard_normal((64, 4))  # P
    scales = fit_supervised_scales(tgt, types, min_scale=1e-6)
    pq_v = tgt[:, types.numpy() == TYPE_PQ, 2].ravel()
    assert abs(scales["V"] - float(pq_v.std())) < 1e-6
    assert scales["P"] > 0 and scales["Q"] > 0 and scales["theta"] > 0


def test_fit_supervised_scales_fallback_when_degenerate():
    types = torch.tensor([TYPE_PQ, TYPE_PV, TYPE_SLACK])
    tgt = torch.ones(2, 3, 4)  # zero std everywhere
    scales = fit_supervised_scales(tgt, types, min_scale=1e-3)
    assert scales == DEFAULT_SUPERVISED_SCALES


def test_decoder_zero_init_pred_equals_x0():
    """Untrained model must not scramble the physically motivated x0."""
    from pypower.case57 import case57
    from pypower.runpf import runpf

    from piggn_grit_v10.graph import graph_from_matpower_case
    from piggn_grit_v10.metrics import pbl_stats
    from piggn_grit_v10.model import PiGnnGritV10

    mpc, ok = runpf(case57())
    assert ok
    g = graph_from_matpower_case(mpc)
    model = PiGnnGritV10()
    model.eval()
    with torch.no_grad():
        pred = model(g)
    # Near-zero decoder heads: corrections tiny vs physically motivated x0.
    assert torch.allclose(pred, g.x0, atol=5e-3)
    pbl_p = pbl_stats(pred, g.ybus)["pbl_mean"]
    pbl_x = pbl_stats(g.x0, g.ybus)["pbl_mean"]
    assert abs(pbl_p - pbl_x) / max(pbl_x, 1e-6) < 0.05
    assert pbl_p < 0.75  # must not start near the old ~1.3 random-head floor


def test_hardcoded_tiny_v_scale_inflates_l_sup_vs_data_std():
    """Documents why hardcoded s_V=0.01 can dominate L_phys at lambda=1."""
    types = torch.tensor([TYPE_PQ, TYPE_PQ, TYPE_PV, TYPE_SLACK])
    rng = np.random.default_rng(1)
    # Pool of solved states with V std ~0.04 (larger than hardcoded 0.01).
    pool = torch.zeros(32, 4, 4)
    pool[:, :, 2] = 1.0 + 0.04 * torch.as_tensor(rng.standard_normal((32, 4)))
    pool[:, :, 3] = 0.15 * torch.as_tensor(rng.standard_normal((32, 4)))
    pool[:, :, 1] = 0.25 * torch.as_tensor(rng.standard_normal((32, 4)))
    pool[:, :, 0] = 0.5 * torch.as_tensor(rng.standard_normal((32, 4)))
    fitted = fit_supervised_scales(pool, types)
    assert fitted["V"] > 0.02
    x0 = pool[0].clone()
    x0[:, 2] = 1.04
    x0[:, 3] = 0.0
    tgt = pool[0]
    tiny = supervised_loss_components(x0, tgt, types, {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1})
    data = supervised_loss_components(x0, tgt, types, fitted)
    assert float(tiny["sup"]) > float(data["sup"])
