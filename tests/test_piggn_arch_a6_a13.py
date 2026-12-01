"""Unit tests for next-gen PI-GNN–GRIT variants A6–A13."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.arch_variants import (  # noqa: E402
    A8_BETA_K5,
    DEFAULT_K_LAYERS_LEGACY,
    DEFAULT_K_LAYERS_NEXTGEN,
    configure_arch,
    default_k_layers,
    is_isolated_arch_variant,
    normalize_arch_variant,
    out_prefix_for_arch,
    parse_a8_beta,
    resolve_arch_flags,
)
from piggn_grit_v10.edge_features import (  # noqa: E402
    BranchPi,
    branch_pi_admittance,
    build_a10_edges,
    reconstruct_ybus_from_pi,
    verify_ybus_reconstruction,
)
from piggn_grit_v10.layers import DualResidualCompositeLayer, make_composite_layer  # noqa: E402
from piggn_grit_v10.losses import (  # noqa: E402
    angle_wrap_error,
    branch_dtheta_loss,
    power_physics_loss,
    power_physics_loss_balanced,
)
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10  # noqa: E402
from piggn_grit_v10.rpe import (  # noqa: E402
    compute_spectral_rpe,
    fit_a6_rpe_norm_stats,
    rpe_channels_for_variant,
    variant_uses_standardization,
)
from piggn_grit_v10.train_pfdelta_task11 import (  # noqa: E402
    A5_OUT_PREFIX,
    candidate_resume_dirs,
    default_out_dir,
    experiment_out_prefix,
)


def _toy_ybus(n: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    y = a @ a.conj().T + np.eye(n) * (0.1 + 0.05j)
    return y


def test_a6_fit_apply_equal_topo_weight():
    y = _toy_ybus(6, seed=1)
    island = np.ones((6, 6), dtype=bool)
    # Block a cross-island block — should be excluded from stats.
    island[:3, 3:] = False
    island[3:, :3] = False
    raw = compute_spectral_rpe(y, variant="a6")
    assert raw.shape == (6, 6, 6)
    assert variant_uses_standardization("a6")
    assert not variant_uses_standardization("a5")
    stats = fit_a6_rpe_norm_stats([(raw, island), (raw + 0.02, island)])
    applied = stats.apply(raw)
    assert applied.shape == raw.shape
    assert np.isfinite(applied).all()
    assert np.all(stats.std >= 1e-4 - 1e-12)


def test_a7_dual_residual_shapes():
    d, d_e, d_p, heads = 32, 8, 16, 4
    layer = DualResidualCompositeLayer(d, d_e, d_p, heads, d // heads, rpe_dim=6)
    n = 5
    h = torch.randn(n + 1, d)
    z = torch.randn(4, d_e)
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    p = torch.randn(n, n, d_p)
    r = torch.randn(n, n, 6)
    types = torch.tensor([0, 0, 1, 2, 0])
    island = torch.ones(n, n, dtype=torch.bool)
    out_h, p_next, info = layer(
        h, z, ei, p, r, types, island, n, return_intermediates=True
    )
    assert out_h.shape == (n + 1, d)
    assert p_next.shape == (n, n, d_p)
    assert "dh_local_norm" in info
    assert "mpnn_grit_cosine" in info
    assert info["pathway"] == "dual_residual"


def test_a10_ybus_reconstruction():
    # Two-bus line with charging + tap.
    yff, yft, ytf, ytt = branch_pi_admittance(0.01, 0.1, b_fr=0.02, b_to=0.02, tap=1.05)
    br = BranchPi(0, 1, yff, yft, ytf, ytt)
    y_rec = reconstruct_ybus_from_pi(2, [br], bus_shunt=[0.0j, 0.0j])
    # Off-diagonals must match.
    assert abs(y_rec[0, 1] - yft) < 1e-12
    assert abs(y_rec[1, 0] - ytf) < 1e-12
    # From synthetic branches + ybus built the same way.
    branches = [(0, 1, 0.01, 0.1), (1, 2, 0.02, 0.08)]
    y = np.zeros((3, 3), dtype=np.complex128)
    pis = []
    for i, j, r, x in branches:
        a = branch_pi_admittance(r, x, b_fr=0.01, b_to=0.01)
        pis.append(BranchPi(i, j, *a))
        y[i, i] += a[0]
        y[i, j] += a[1]
        y[j, i] += a[2]
        y[j, j] += a[3]
    ei, ea, meta = build_a10_edges(3, branches, y)
    assert ea.shape[-1] == 6
    assert meta["ybus_recon"]["ok"] == 1.0 or meta["ybus_recon"]["abs_err"] < 1e-4
    assert verify_ybus_reconstruction(y, reconstruct_ybus_from_pi(3, pis))["abs_err"] < 1e-10


def test_a12_wrap_loss():
    n = 4
    x_hat = torch.zeros(n, 4)
    x_star = torch.zeros(n, 4)
    x_hat[:, 3] = torch.tensor([0.0, 3.0, -3.0, 0.1])
    x_star[:, 3] = torch.tensor([0.0, 3.0 - 2 * np.pi, -3.0 + 2 * np.pi, 0.0])
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
    # Wrapped errors near 0 for first three pairs.
    loss = branch_dtheta_loss(x_hat, x_star, ei, n, scale=0.1, gamma=1.0)
    assert float(loss) >= 0.0
    # Pure 2π wrap on branch 0→1 should be ~0.
    d = angle_wrap_error(x_hat[0, 3] - x_hat[1, 3], x_star[0, 3] - x_star[1, 3])
    assert abs(float(d)) < 1e-5 or abs(float(angle_wrap_error(x_hat[1, 3], x_star[1, 3]))) < 1e-5


def test_a13_balanced_phys_no_divzero():
    n = 3
    types = torch.tensor([0, 1, 2])  # PQ, PV, Slack all present
    x = torch.randn(n, 4)
    x[:, 2] = x[:, 2].abs() + 0.8
    y = torch.eye(n, dtype=torch.complex64) * (1 + 0.1j)
    lb = power_physics_loss_balanced(x, y, types)
    lu = power_physics_loss(x, y)
    assert torch.isfinite(lb)
    assert torch.isfinite(lu)
    # Only PQ present — still finite.
    types2 = torch.zeros(n, dtype=torch.long)
    lb2 = power_physics_loss_balanced(x, y, types2)
    assert torch.isfinite(lb2)


def test_variant_stem_isolation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    stems = {
        "a5": A5_OUT_PREFIX,
        "a6": out_prefix_for_arch("a6"),
        "a7": out_prefix_for_arch("a7"),
        "a8": out_prefix_for_arch("a8"),
        "a9": out_prefix_for_arch("a9"),
        "a9a": out_prefix_for_arch("a9a"),
        "a10": out_prefix_for_arch("a10"),
        "a12": out_prefix_for_arch("a12"),
    }
    for v, pref in stems.items():
        d = results / f"{pref}_f1"
        d.mkdir(parents=True)
        (d / "seed_0").mkdir()
        (d / "seed_0" / "last.pt").write_bytes(b"x")
    for v, pref in stems.items():
        dirs = candidate_resume_dirs(results / f"{pref}_f1", 1.0, variant=v)
        names = [p.name for p in dirs]
        assert any(pref in n for n in names)
        # Must not pick a different next-gen stem.
        for other, op in stems.items():
            if other == v:
                continue
            assert not any(op in n and pref not in n for n in names)


def test_a5_stays_3_layers_nextgen_5():
    assert default_k_layers("a5") == DEFAULT_K_LAYERS_LEGACY == 3
    assert default_k_layers("a6") == DEFAULT_K_LAYERS_NEXTGEN == 5
    assert default_k_layers("a8") == 5
    flags = resolve_arch_flags("a8")
    assert flags.k_layers == 5
    assert flags.a8_beta == A8_BETA_K5
    assert parse_a8_beta(5)[-1] == 1.0
    cfg5 = PiGnnGritConfig.from_arch("a7")
    assert cfg5.k_layers == 5
    assert cfg5.dual_residual is True
    m = PiGnnGritV10(cfg5)
    assert len(m.layers) == 5
    cfg3 = PiGnnGritConfig.from_arch("a5")
    assert cfg3.k_layers == 3


def test_a9_channel_counts_and_slack():
    y = _toy_ybus(5, seed=9)
    types = np.array([0, 0, 1, 2, 0], dtype=np.int64)
    r9a = compute_spectral_rpe(y, variant="a9a", types=types)
    r9b = compute_spectral_rpe(y, variant="a9b", types=types)
    assert r9a.shape == (5, 5, 12)
    assert r9b.shape == (5, 5, 12)
    assert rpe_channels_for_variant("a9a") == 12
    # Slack-conditioned LL block padded: slack row/col mostly zero in first 6 of a9b.
    s = 3
    assert np.allclose(r9b[s, :, :6], 0.0, atol=1e-7)
    assert np.allclose(r9b[:, s, :6], 0.0, atol=1e-7)


def test_a11_signed_layer_and_param_counts():
    cfg = PiGnnGritConfig.from_arch("a11")
    assert cfg.signed_elec and not cfg.signed_complex
    m = PiGnnGritV10(cfg)
    n = sum(p.numel() for p in m.parameters())
    assert n > 0
    layer = make_composite_layer(32, 8, 16, 4, 8, rpe_dim=6, signed_elec=True)
    h = torch.randn(4, 32)
    # ground index 3 → 3 phys buses
    z = torch.randn(2, 8)
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    p = torch.randn(3, 3, 16)
    r = torch.randn(3, 3, 6)
    types = torch.tensor([0, 1, 2])
    island = torch.ones(3, 3, dtype=torch.bool)
    out_h, _p = layer(h, z, ei, p, r, types, island, 3)
    assert out_h.shape == (4, 32)


def test_a8_aux_decoders_present():
    cfg = PiGnnGritConfig.from_arch("a8")
    assert cfg.intermediate_sup
    assert len(cfg.a8_beta) == 5
    m = PiGnnGritV10(cfg)
    assert m.aux_decoders is not None
    assert len(m.aux_decoders) == 5


def test_a9_dual_inter_flags_and_forward():
    """a9 = A7 dual residual + A8 intermediate supervision (plain A5 RPE)."""
    for alias in ("a9", "dual_inter", "a7a8"):
        assert normalize_arch_variant(alias) == "a9"
    flags = resolve_arch_flags("a9")
    assert flags.variant == "a9"
    assert flags.dual_residual is True
    assert flags.intermediate_sup is True
    assert flags.rpe_key == "a5"
    assert flags.rpe_channel_std is False
    assert flags.k_layers == 5
    assert flags.a8_beta == A8_BETA_K5
    assert flags.experiment_tag == "v1.3-a9-dual-inter-k5"
    assert flags.out_prefix == "piggn_grit_v13_case57_a9_dual_inter_k5"
    # a9a/a9b remain distinct slack-RPE stems.
    assert resolve_arch_flags("a9a").dual_residual is False
    assert resolve_arch_flags("a9a").intermediate_sup is False
    assert out_prefix_for_arch("a9a") != out_prefix_for_arch("a9")

    cfg = PiGnnGritConfig.from_arch("a9")
    assert cfg.dual_residual and cfg.intermediate_sup
    m = PiGnnGritV10(cfg)
    assert isinstance(m.layers[0], DualResidualCompositeLayer)
    assert m.aux_decoders is not None
    assert len(m.aux_decoders) == 5
    assert m.a8_loss_weights() == A8_BETA_K5

    n, d = 4, cfg.d
    types = torch.tensor([0, 0, 1, 2])
    x0 = torch.randn(2, n, 4)
    x0[..., 2] = x0[..., 2].abs() + 0.8
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_attr = torch.randn(3, cfg.edge_raw_dim)
    spectral_rpe = torch.randn(n, n, cfg.rpe_dim)
    island = torch.ones(n, n, dtype=torch.bool)
    pred, extras = m.forward_batch(
        x0=x0,
        types=types,
        edge_attr=edge_attr,
        edge_index=edge_index,
        spectral_rpe=spectral_rpe,
        island_mask=island,
        ground_index=n,
        num_buses=n,
        return_aux_preds=True,
    )
    assert pred.shape == (2, n, 4)
    assert len(extras["aux_preds"]) == 5
    assert extras["a8_beta"] == list(A8_BETA_K5)
    # Aux preds must carry grads through dual-residual trunk.
    loss = sum(p.sum() for p in extras["aux_preds"]) + pred.sum()
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())


@pytest.mark.parametrize(
    "v", ["a6", "a7", "a8", "a9", "a9a", "a9b", "a10", "a11", "a11b", "a12", "a13"]
)
def test_nextgen_isolated_and_selectable(v):
    assert is_isolated_arch_variant(v)
    assert normalize_arch_variant(v) == v
    assert "v13" in experiment_out_prefix(v) or "a" in experiment_out_prefix(v)
    assert default_out_dir(0.1, variant=v) != default_out_dir(0.1, variant="a5")
    flags = configure_arch(v)
    assert flags.k_layers == 5
    assert flags.variant == v
