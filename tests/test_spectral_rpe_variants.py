"""Unit tests for A0–A3 spectral RPE variants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.rpe import (  # noqa: E402
    RPE_DIM,
    RpeNormStats,
    compute_spectral_rpe,
    configure_rpe,
    fit_rpe_norm_stats,
    fractional_spectral_matrices,
    rpe_channels_for_variant,
    spectral_energy_diagnostics,
    spectral_split_matrices,
)


def _toy_ybus(n: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Complex SPD-ish admittance with a soft nullspace mode.
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    y = a @ a.conj().T
    y = y + np.eye(n) * (0.05 + 0.02j)
    # Make nearly singular (one small eigenvalue) without dropping to exact zero.
    u, s, vh = np.linalg.svd(y)
    s[-1] *= 1e-4
    return (u * s) @ vh


def test_a0_matches_legacy_pinv_six():
    try:
        configure_rpe("a0")
        y = _toy_ybus(6, seed=1)
        got = compute_spectral_rpe(y, variant="a0")
        z = np.linalg.pinv(y, rcond=1e-12)
        rii = z.conj().T @ z
        rvv = z @ z.conj().T
        ref = np.stack(
            [z.real, z.imag, rii.real, rii.imag, rvv.real, rvv.imag],
            axis=-1,
        ).astype(np.float32)
        assert got.shape == (6, 6, 6)
        assert np.allclose(got, ref, atol=1e-5, rtol=1e-5)
        assert rpe_channels_for_variant("a0") == RPE_DIM == 6
    finally:
        configure_rpe("a2")


def test_a2_twelve_channels_and_reconstruction():
    y = _toy_ybus(8, seed=2)
    parts = spectral_split_matrices(y, rcond=1e-12)
    assert parts["Z_dom"].shape == y.shape
    err_z = np.max(np.abs(parts["Z_dom"] + parts["Z_rem"] - parts["Z"]))
    err_rii = np.max(np.abs(parts["RII_dom"] + parts["RII_rem"] - parts["RII"]))
    err_rvv = np.max(np.abs(parts["RVV_dom"] + parts["RVV_rem"] - parts["RVV"]))
    assert err_z < 1e-6
    assert err_rii < 1e-6
    assert err_rvv < 1e-6
    # Full Z matches pinv (retained modes).
    z_pinv = np.linalg.pinv(y, rcond=1e-12)
    assert np.allclose(parts["Z"], z_pinv, atol=1e-6, rtol=1e-5)

    r = compute_spectral_rpe(y, variant="a2")
    assert r.shape == (8, 8, 12)
    assert rpe_channels_for_variant("a2") == 12
    diag = spectral_energy_diagnostics(y)
    assert diag["n_modes"] >= 1
    assert diag["n_dom"] >= 1
    assert diag["recon_err_Z"] < 1e-6


def test_a3_alpha_path():
    y = _toy_ybus(5, seed=3)
    for alpha in (0.25, 0.5, 1.0):
        parts = fractional_spectral_matrices(y, alpha=alpha)
        r = compute_spectral_rpe(y, variant="a3", alpha=alpha)
        assert r.shape[-1] == 6
        # α=1 should match A0 / pinv Z stack (within tol).
        if abs(alpha - 1.0) < 1e-12:
            a0 = compute_spectral_rpe(y, variant="a0")
            assert np.allclose(r, a0, atol=1e-5, rtol=1e-5)
        assert np.isfinite(parts["Z"]).all()


def test_standardization_fit_apply():
    y = _toy_ybus(4, seed=4)
    raw_list = [compute_spectral_rpe(y, variant="a2") for _ in range(3)]
    # Perturb second sample slightly so std > 0.
    raw_list[1] = raw_list[1] + 0.01
    stats = fit_rpe_norm_stats(raw_list)
    assert isinstance(stats, RpeNormStats)
    assert stats.n_channels == 12
    applied = stats.apply(raw_list[0])
    assert applied.shape == raw_list[0].shape
    # Channel means of applied training pool ≈ 0.
    flat = np.concatenate([stats.apply(r).reshape(-1, 12) for r in raw_list], axis=0)
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-5)


def test_configure_rpe_default_a2():
    v, a, c = configure_rpe("a2", 0.5)
    assert v == "a2"
    assert c == 12
    assert abs(a - 0.5) < 1e-12


@pytest.mark.parametrize("variant,channels", [("a0", 6), ("a1", 6), ("a2", 12), ("a3", 6)])
def test_variant_channel_counts(variant, channels):
    y = _toy_ybus(4, seed=5)
    r = compute_spectral_rpe(y, variant=variant, alpha=0.25)
    assert r.shape[-1] == channels == rpe_channels_for_variant(variant)
