"""Unit tests for A0–A4 spectral RPE variants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.rpe import (  # noqa: E402
    DEFAULT_RPE_VARIANT,
    RPE_DIM,
    RpeNormStats,
    compute_spectral_rpe,
    configure_rpe,
    fit_rpe_norm_stats,
    fractional_spectral_matrices,
    normalize_rpe_variant,
    rpe_channels_for_variant,
    sigma_mhalf_matrices,
    spectral_energy_diagnostics,
    spectral_split_matrices,
    sqrt_gram_matrices,
    variant_uses_standardization,
)
from piggn_grit_v10.train_pfdelta_task11 import (  # noqa: E402
    A4_OUT_PREFIX,
    A5_OUT_PREFIX,
    V10_OUT_PREFIX,
    candidate_resume_dirs,
    default_out_dir,
    experiment_out_prefix,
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
        configure_rpe(DEFAULT_RPE_VARIANT)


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


def test_a4_sqrt_gram_reconstruction_and_energy():
    y = _toy_ybus(7, seed=6)
    parts = sqrt_gram_matrices(y, rcond=1e-12)
    z, rii, rvv = parts["Z"], parts["RII"], parts["RVV"]
    # (R^II)^2 ≈ Z^H Z ; (R^VV)^2 ≈ Z Z^H
    assert np.allclose(rii @ rii, z.conj().T @ z, atol=1e-6, rtol=1e-5)
    assert np.allclose(rvv @ rvv, z @ z.conj().T, atol=1e-6, rtol=1e-5)
    # Z matches pinv on retained modes.
    z_pinv = np.linalg.pinv(y, rcond=1e-12)
    assert np.allclose(z, z_pinv, atol=1e-6, rtol=1e-5)
    # Frobenius energy of |Σ†| matches across VI / II / VV.
    e_z = float(np.linalg.norm(z, "fro") ** 2)
    e_ii = float(np.linalg.norm(rii, "fro") ** 2)
    e_vv = float(np.linalg.norm(rvv, "fro") ** 2)
    assert abs(e_z - e_ii) / max(e_z, 1e-30) < 1e-6
    assert abs(e_z - e_vv) / max(e_z, 1e-30) < 1e-6
    s = parts["s"]
    e_spec = float(np.sum((1.0 / s) ** 2))
    assert abs(e_z - e_spec) / max(e_spec, 1e-30) < 1e-6

    r = compute_spectral_rpe(y, variant="a4")
    assert r.shape == (7, 7, 6)
    assert rpe_channels_for_variant("a4") == 6
    # Alias resolves to a4.
    assert normalize_rpe_variant("sqrt_gram") == "a4"
    assert np.allclose(r, compute_spectral_rpe(y, variant="sqrt_gram"), atol=0.0)
    assert not variant_uses_standardization("a4")


def test_a5_sigma_mhalf_equal_family_and_energy():
    y = _toy_ybus(7, seed=7)
    parts = sigma_mhalf_matrices(y, rcond=1e-12)
    z, rii, rvv = parts["Z"], parts["RII"], parts["RVV"]
    s = parts["s"]
    half = np.power(1.0 / s, 0.5)
    # Spectra of |(Σ†)^{1/2}| match across VI/II/VV Frobenius energy.
    e_z = float(np.linalg.norm(z, "fro") ** 2)
    e_ii = float(np.linalg.norm(rii, "fro") ** 2)
    e_vv = float(np.linalg.norm(rvv, "fro") ** 2)
    e_spec = float(np.sum(half**2))
    assert abs(e_z - e_ii) / max(e_z, 1e-30) < 1e-6
    assert abs(e_z - e_vv) / max(e_z, 1e-30) < 1e-6
    assert abs(e_z - e_spec) / max(e_spec, 1e-30) < 1e-6
    # Distinct from A4 (Σ^{-1}) and from A3 α=0.5 (II/VV use (Σ†)^1).
    a4 = compute_spectral_rpe(y, variant="a4")
    a5 = compute_spectral_rpe(y, variant="a5")
    a3 = compute_spectral_rpe(y, variant="a3", alpha=0.5)
    assert a5.shape == (7, 7, 6)
    assert not np.allclose(a5, a4, atol=1e-4)
    assert not np.allclose(a5, a3, atol=1e-4)
    assert normalize_rpe_variant("sigma_mhalf") == "a5"
    assert normalize_rpe_variant("v1.2-sigma-sqrt") == "a5"
    assert not variant_uses_standardization("a5")
    # A5 VI matches A3 α=0.5 VI block (first two channels = Re/Im of V (Σ†)^{1/2} U^H).
    assert np.allclose(a5[..., :2], a3[..., :2], atol=1e-5, rtol=1e-5)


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


def test_default_variant_is_a4_sqrt_gram():
    assert DEFAULT_RPE_VARIANT == "a4"
    v, a, c = configure_rpe(None, 0.5)
    assert v == "a4"
    assert c == 6
    assert abs(a - 0.5) < 1e-12
    assert experiment_out_prefix("a4") == A4_OUT_PREFIX
    assert experiment_out_prefix("a5") == A5_OUT_PREFIX
    assert experiment_out_prefix("a2") == V10_OUT_PREFIX
    assert "rpe_sqrtgram" in str(default_out_dir(1.0, variant="a4"))
    assert "sigma_mhalf" in str(default_out_dir(1.0, variant="a5"))
    assert "pfdelta" in str(default_out_dir(1.0, variant="a2"))
    assert default_out_dir(0.1) != default_out_dir(0.1, variant="a2")
    assert default_out_dir(0.1, variant="a4") != default_out_dir(0.1, variant="a5")


def test_a4_resume_dirs_exclude_legacy_pfdelta(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    legacy = results / "piggn_grit_v10_case57_pfdelta"
    a2 = results / "piggn_grit_v10_case57_pfdelta_f1"
    a4 = results / f"{A4_OUT_PREFIX}_f1"
    a5 = results / f"{A5_OUT_PREFIX}_f1"
    for d in (legacy, a2, a4, a5):
        d.mkdir(parents=True)
        (d / "seed_0").mkdir()
        (d / "seed_0" / "last.pt").write_bytes(b"x")
    dirs_a4 = candidate_resume_dirs(a4, 1.0, variant="a4")
    assert any(A4_OUT_PREFIX in p.name for p in dirs_a4)
    assert not any("pfdelta" in p.name for p in dirs_a4)
    assert not any(A5_OUT_PREFIX in p.name for p in dirs_a4)
    dirs_a5 = candidate_resume_dirs(a5, 1.0, variant="a5")
    assert any(A5_OUT_PREFIX in p.name for p in dirs_a5)
    assert not any("pfdelta" in p.name for p in dirs_a5)
    assert not any(A4_OUT_PREFIX in p.name for p in dirs_a5)


@pytest.mark.parametrize(
    "variant,channels",
    [
        ("a0", 6),
        ("a1", 6),
        ("a2", 12),
        ("a3", 6),
        ("a4", 6),
        ("sqrt_gram", 6),
        ("a5", 6),
        ("sigma_mhalf", 6),
    ],
)
def test_variant_channel_counts(variant, channels):
    y = _toy_ybus(4, seed=5)
    r = compute_spectral_rpe(y, variant=variant, alpha=0.25)
    assert r.shape[-1] == channels == rpe_channels_for_variant(variant)
