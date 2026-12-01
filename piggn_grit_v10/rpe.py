"""Spectral RPE from full Ybus (A0–A5 variants).

Variants (``rpe_variant``):
  A0 — original raw 6-ch Moore–Penrose RPE (Re/Im of Z, Z^H Z, Z Z^H)
  A1 — same 6-ch + channel-wise standardization (train μ,s)
  A2 — spectrally separated (dom+rem) 12-ch + standardization
  A3 — fractional spectral weighting α on 6-ch + standardization
       (Z uses (Σ†)^α; II/VV use (Σ†)^{2α} — not equal-family)
  A4 — sqrt-gram 6-ch (default): equal-family Σ^{-1}
       R^VI=Z=V Σ† U^H; R^II=U Σ† U^H; R^VV=V Σ† V^H
       aliases: ``sqrt_gram``, ``sqrtgram``. Tag: ``v1.1-sqrtgram``.
  A5 — equal-family Σ^{-1/2}: all three use (Σ†)^{1/2}
       R^VI=V (Σ†)^{1/2} U^H; R^II=U (Σ†)^{1/2} U^H; R^VV=V (Σ†)^{1/2} V^H
       aliases: ``sigma_mhalf``, ``sigma_sqrt``. Tag: ``v1.2-sigma-sqrt``.

SVD uses Y = U Σ V^H; Z = V Σ† U^H. Singular values for A2 are sorted
**increasing** so σ_1 is the smallest retained mode (largest 1/σ in Z).
Degenerate groups stay with the dominant band. No nonzero retained mode
is discarded: Z_dom + Z_rem = Z (and same for Z^H Z / Z Z^H) up to tol.

A4/A5 are raw (no channel std) like A0; each has a distinct out_dir stem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Legacy 6-channel names (A0/A1/A3). Ablation/diagnostics use
# ``rpe_feature_names_for_variant`` for the active width.
RPE_FEATURE_NAMES: tuple[str, ...] = (
    "Z_Re",
    "Z_Im",
    "ZHZ_Re",
    "ZHZ_Im",
    "ZZH_Re",
    "ZZH_Im",
)
# Shared 6-ch names for equal-family A4/A5 (VI / II / VV Re+Im).
RPE_FEATURE_NAMES_EQUAL: tuple[str, ...] = (
    "Z_Re",
    "Z_Im",
    "RII_Re",
    "RII_Im",
    "RVV_Re",
    "RVV_Im",
)
RPE_FEATURE_NAMES_A4 = RPE_FEATURE_NAMES_EQUAL
RPE_FEATURE_NAMES_A5 = RPE_FEATURE_NAMES_EQUAL
RPE_FEATURE_NAMES_12: tuple[str, ...] = (
    "Z_dom_Re",
    "Z_dom_Im",
    "Z_rem_Re",
    "Z_rem_Im",
    "RII_dom_Re",
    "RII_dom_Im",
    "RII_rem_Re",
    "RII_rem_Im",
    "RVV_dom_Re",
    "RVV_dom_Im",
    "RVV_rem_Re",
    "RVV_rem_Im",
)
# Legacy constant: A0/A1/A3/A4/A5 width. Prefer ``rpe_channels_for_variant``.
RPE_DIM = len(RPE_FEATURE_NAMES)

RPE_VARIANT_ALIASES: dict[str, str] = {
    "sqrt_gram": "a4",
    "sqrtgram": "a4",
    "a4_sqrtgram": "a4",
    "sigma_mhalf": "a5",
    "sigma_sqrt": "a5",
    "sigma-sqrt": "a5",
    "v1.2-sigma-sqrt": "a5",
    "a5_sigma_mhalf": "a5",
}
RPE_VARIANTS = frozenset({"a0", "a1", "a2", "a3", "a4", "a5"})
# Fresh-start experiment families with distinct out_dir stems (no legacy resume).
ISOLATED_RPE_VARIANTS = frozenset({"a4", "a5"})
DEFAULT_RPE_VARIANT = "a4"
DEFAULT_RPE_ALPHA = 0.5
DEFAULT_SVD_RCOND = 1e-12
DEFAULT_DOM_TOL = 1e-8
# Human-facing experiment brands (logs / run_config / notebook).
A4_EXPERIMENT_TAG = "v1.1-sqrtgram"
A5_EXPERIMENT_TAG = "v1.2-sigma-sqrt"
EXPERIMENT_TAGS: dict[str, str] = {
    "a4": A4_EXPERIMENT_TAG,
    "a5": A5_EXPERIMENT_TAG,
}

_ACTIVE_VARIANT = DEFAULT_RPE_VARIANT
_ACTIVE_ALPHA = DEFAULT_RPE_ALPHA


def normalize_rpe_variant(variant: str | None) -> str:
    raw = (variant or DEFAULT_RPE_VARIANT).strip().lower()
    v = RPE_VARIANT_ALIASES.get(raw, raw)
    if v not in RPE_VARIANTS:
        raise ValueError(f"rpe_variant must be one of {sorted(RPE_VARIANTS)}, got {variant!r}")
    return v


def rpe_channels_for_variant(variant: str | None = None) -> int:
    v = normalize_rpe_variant(variant)
    return 12 if v == "a2" else 6


def rpe_feature_names_for_variant(variant: str | None = None) -> tuple[str, ...]:
    v = normalize_rpe_variant(variant)
    if v == "a2":
        return RPE_FEATURE_NAMES_12
    if v in ("a4", "a5"):
        return RPE_FEATURE_NAMES_EQUAL
    return RPE_FEATURE_NAMES


def variant_uses_standardization(variant: str | None = None) -> bool:
    # A4/A5 are raw equal-family matrices (user formula); A1/A2/A3 standardize.
    return normalize_rpe_variant(variant) in ("a1", "a2", "a3")


def experiment_tag_for_variant(variant: str | None = None) -> str | None:
    v = normalize_rpe_variant(variant)
    return EXPERIMENT_TAGS.get(v)


def is_isolated_rpe_variant(variant: str | None = None) -> bool:
    return normalize_rpe_variant(variant) in ISOLATED_RPE_VARIANTS


def configure_rpe(variant: str | None = None, alpha: float | None = None) -> tuple[str, float, int]:
    """Set process-wide active RPE variant (used by graph builders / ablation names)."""
    global _ACTIVE_VARIANT, _ACTIVE_ALPHA
    _ACTIVE_VARIANT = normalize_rpe_variant(variant)
    if alpha is not None:
        _ACTIVE_ALPHA = float(alpha)
    return _ACTIVE_VARIANT, _ACTIVE_ALPHA, rpe_channels_for_variant(_ACTIVE_VARIANT)


def active_rpe_variant() -> str:
    return _ACTIVE_VARIANT


def active_rpe_alpha() -> float:
    return float(_ACTIVE_ALPHA)


def active_rpe_dim() -> int:
    return rpe_channels_for_variant(_ACTIVE_VARIANT)


def active_rpe_feature_names() -> tuple[str, ...]:
    return rpe_feature_names_for_variant(_ACTIVE_VARIANT)


def _stack_complex_channels(*mats: np.ndarray) -> np.ndarray:
    parts: list[np.ndarray] = []
    for m in mats:
        parts.append(m.real)
        parts.append(m.imag)
    return np.stack(parts, axis=-1).astype(np.float32)


def _pinv_rpe_six(ybus: np.ndarray, rcond: float) -> np.ndarray:
    """Original A0 construction via ``np.linalg.pinv``."""
    z = np.linalg.pinv(ybus, rcond=rcond)
    r_ii = z.conj().T @ z
    r_vv = z @ z.conj().T
    return _stack_complex_channels(z, r_ii, r_vv)


def ybus_svd_factors(
    ybus: np.ndarray,
    *,
    rcond: float = DEFAULT_SVD_RCOND,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return retained (U, s, V, mask) for Y ≈ U diag(s) V^H with s descending.

    Modes with ``s <= rcond * s_max`` are dropped (same spirit as ``pinv``).
    ``V`` has orthonormal columns (right singular vectors).
    """
    y = np.asarray(ybus, dtype=np.complex128)
    u, s, vh = np.linalg.svd(y, full_matrices=False)
    if s.size == 0:
        n = y.shape[0]
        empty_u = np.zeros((n, 0), dtype=np.complex128)
        empty_v = np.zeros((n, 0), dtype=np.complex128)
        return empty_u, np.zeros(0, dtype=np.float64), empty_v, np.zeros(0, dtype=bool)
    s_max = float(s[0]) if s.size else 0.0
    thresh = float(rcond) * s_max
    keep = s > thresh
    u_k = u[:, keep]
    s_k = s[keep].astype(np.float64)
    v_k = vh[keep, :].conj().T  # columns = right singular vectors
    return u_k, s_k, v_k, keep


def _dominant_mask_ascending(s_asc: np.ndarray, tol: float = DEFAULT_DOM_TOL) -> np.ndarray:
    """Boolean mask over ascending singular values: dominant band = smallest σ group."""
    if s_asc.size == 0:
        return np.zeros(0, dtype=bool)
    s0 = float(s_asc[0])
    # Relative equality within tol; keep degeneracy with the dominant (smallest) band.
    return np.abs(s_asc - s0) <= float(tol) * max(s0, 1.0)


def spectral_split_matrices(
    ybus: np.ndarray,
    *,
    rcond: float = DEFAULT_SVD_RCOND,
    dom_tol: float = DEFAULT_DOM_TOL,
) -> dict[str, Any]:
    """Build Z / RII / RVV and their dom/rem splits from SVD of Y.

    Singular values are processed in **increasing** order so σ_1 is the
    smallest retained mode (largest 1/σ contribution to Z).
    """
    u, s_desc, v, _keep = ybus_svd_factors(ybus, rcond=rcond)
    n = int(np.asarray(ybus).shape[0])
    if s_desc.size == 0:
        z = np.zeros((n, n), dtype=np.complex128)
        zero = z.copy()
        return {
            "U": u,
            "s": s_desc,
            "V": v,
            "s_asc": s_desc,
            "dom_mask": np.zeros(0, dtype=bool),
            "Z": z,
            "Z_dom": zero,
            "Z_rem": zero,
            "RII": zero,
            "RII_dom": zero,
            "RII_rem": zero,
            "RVV": zero,
            "RVV_dom": zero,
            "RVV_rem": zero,
        }

    order = np.argsort(s_desc)  # ascending
    s_asc = s_desc[order]
    u_asc = u[:, order]
    v_asc = v[:, order]
    dom = _dominant_mask_ascending(s_asc, tol=dom_tol)
    rem = ~dom

    inv = 1.0 / s_asc
    inv2 = inv * inv

    def _accum(u_cols: np.ndarray, v_cols: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        # Z = sum_k c_k v_k u_k^H
        if coeffs.size == 0:
            return np.zeros((n, n), dtype=np.complex128)
        return (v_cols * coeffs.reshape(1, -1)) @ u_cols.conj().T

    def _accum_uu(u_cols: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        # RII = sum_k c_k u_k u_k^H
        if coeffs.size == 0:
            return np.zeros((n, n), dtype=np.complex128)
        return (u_cols * coeffs.reshape(1, -1)) @ u_cols.conj().T

    def _accum_vv(v_cols: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        if coeffs.size == 0:
            return np.zeros((n, n), dtype=np.complex128)
        return (v_cols * coeffs.reshape(1, -1)) @ v_cols.conj().T

    z = _accum(u_asc, v_asc, inv)
    z_dom = _accum(u_asc[:, dom], v_asc[:, dom], inv[dom])
    z_rem = _accum(u_asc[:, rem], v_asc[:, rem], inv[rem])

    rii = _accum_uu(u_asc, inv2)
    rii_dom = _accum_uu(u_asc[:, dom], inv2[dom])
    rii_rem = _accum_uu(u_asc[:, rem], inv2[rem])

    rvv = _accum_vv(v_asc, inv2)
    rvv_dom = _accum_vv(v_asc[:, dom], inv2[dom])
    rvv_rem = _accum_vv(v_asc[:, rem], inv2[rem])

    return {
        "U": u_asc,
        "s": s_desc,
        "V": v_asc,
        "s_asc": s_asc,
        "dom_mask": dom,
        "Z": z,
        "Z_dom": z_dom,
        "Z_rem": z_rem,
        "RII": rii,
        "RII_dom": rii_dom,
        "RII_rem": rii_rem,
        "RVV": rvv,
        "RVV_dom": rvv_dom,
        "RVV_rem": rvv_rem,
    }


def fractional_spectral_matrices(
    ybus: np.ndarray,
    *,
    alpha: float = DEFAULT_RPE_ALPHA,
    rcond: float = DEFAULT_SVD_RCOND,
) -> dict[str, np.ndarray]:
    """Z_α = V (Σ†)^α U^H ; RII_α = U (Σ†)^{2α} U^H ; RVV_α = V (Σ†)^{2α} V^H."""
    u, s, v, _ = ybus_svd_factors(ybus, rcond=rcond)
    n = int(np.asarray(ybus).shape[0])
    if s.size == 0:
        z = np.zeros((n, n), dtype=np.complex128)
        return {"Z": z, "RII": z.copy(), "RVV": z.copy(), "s": s, "U": u, "V": v}
    inv_a = np.power(1.0 / s, float(alpha))
    inv_2a = inv_a * inv_a
    z = (v * inv_a.reshape(1, -1)) @ u.conj().T
    rii = (u * inv_2a.reshape(1, -1)) @ u.conj().T
    rvv = (v * inv_2a.reshape(1, -1)) @ v.conj().T
    return {"Z": z, "RII": rii, "RVV": rvv, "s": s, "U": u, "V": v}


def equal_family_matrices(
    ybus: np.ndarray,
    *,
    power: float = 1.0,
    rcond: float = DEFAULT_SVD_RCOND,
) -> dict[str, np.ndarray]:
    """Equal-family VI/II/VV with shared spectral weight ``(Σ†)^power``.

    With Y = U Σ V^H (nonzero modes kept via ``rcond``):
      R^VI = V (Σ†)^p U^H
      R^II = U (Σ†)^p U^H
      R^VV = V (Σ†)^p V^H
    ``power=1`` → A4 (Σ^{-1}); ``power=0.5`` → A5 (Σ^{-1/2}).
    """
    u, s, v, _ = ybus_svd_factors(ybus, rcond=rcond)
    n = int(np.asarray(ybus).shape[0])
    if s.size == 0:
        z = np.zeros((n, n), dtype=np.complex128)
        return {"Z": z, "RII": z.copy(), "RVV": z.copy(), "s": s, "U": u, "V": v, "power": float(power)}
    coeffs = np.power(1.0 / s, float(power))
    z = (v * coeffs.reshape(1, -1)) @ u.conj().T
    rii = (u * coeffs.reshape(1, -1)) @ u.conj().T
    rvv = (v * coeffs.reshape(1, -1)) @ v.conj().T
    return {"Z": z, "RII": rii, "RVV": rvv, "s": s, "U": u, "V": v, "power": float(power)}


def sqrt_gram_matrices(
    ybus: np.ndarray,
    *,
    rcond: float = DEFAULT_SVD_RCOND,
) -> dict[str, np.ndarray]:
    """A4 / sqrt-gram: Z, (Z^H Z)^{1/2}, (Z Z^H)^{1/2} via retained Σ† (= equal-family p=1).

    With Y = U Σ V^H (nonzero modes kept via ``rcond``):
      R^VI = Z = V Σ† U^H
      R^II = (Z^H Z)^{1/2} = U Σ† U^H
      R^VV = (Z Z^H)^{1/2} = V Σ† V^H
    """
    return equal_family_matrices(ybus, power=1.0, rcond=rcond)


def sigma_mhalf_matrices(
    ybus: np.ndarray,
    *,
    rcond: float = DEFAULT_SVD_RCOND,
) -> dict[str, np.ndarray]:
    """A5 / σ^{-1/2}: equal-family with shared ``(Σ†)^{1/2}`` on VI/II/VV.

    With Y = U Σ V^H (nonzero modes kept via ``rcond``):
      R^VI = V (Σ†)^{1/2} U^H
      R^II = U (Σ†)^{1/2} U^H
      R^VV = V (Σ†)^{1/2} V^H
    """
    return equal_family_matrices(ybus, power=0.5, rcond=rcond)


def compute_spectral_rpe(
    ybus: np.ndarray,
    rcond: float = DEFAULT_SVD_RCOND,
    *,
    variant: str | None = None,
    alpha: float | None = None,
    dom_tol: float = DEFAULT_DOM_TOL,
) -> np.ndarray:
    """Build raw spectral RPE ``(N, N, C)`` for the requested variant (no standardization)."""
    ybus = np.asarray(ybus, dtype=np.complex128)
    v = normalize_rpe_variant(variant if variant is not None else _ACTIVE_VARIANT)
    a = float(alpha if alpha is not None else _ACTIVE_ALPHA)

    if v in ("a0", "a1"):
        r = _pinv_rpe_six(ybus, rcond=rcond)
    elif v == "a2":
        parts = spectral_split_matrices(ybus, rcond=rcond, dom_tol=dom_tol)
        r = _stack_complex_channels(
            parts["Z_dom"],
            parts["Z_rem"],
            parts["RII_dom"],
            parts["RII_rem"],
            parts["RVV_dom"],
            parts["RVV_rem"],
        )
    elif v == "a4":
        parts = sqrt_gram_matrices(ybus, rcond=rcond)
        r = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"])
    elif v == "a5":
        parts = sigma_mhalf_matrices(ybus, rcond=rcond)
        r = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"])
    else:  # a3
        parts = fractional_spectral_matrices(ybus, alpha=a, rcond=rcond)
        r = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"])

    want = rpe_channels_for_variant(v)
    if r.shape[-1] != want:
        raise RuntimeError(f"spectral RPE last-dim {r.shape[-1]} != expected {want} for {v}")
    if not np.isfinite(r).all():
        raise RuntimeError(f"non-finite spectral RPE for variant={v}")
    return r.astype(np.float32)


@dataclass
class RpeNormStats:
    """Channel-wise mean/std over training graphs (C channels)."""

    mean: np.ndarray  # (C,)
    std: np.ndarray  # (C,)

    @property
    def n_channels(self) -> int:
        return int(self.mean.shape[0])

    def apply(self, r: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        c = self.n_channels
        if r.shape[-1] != c:
            raise ValueError(f"RPE last-dim {r.shape[-1]} != norm channels {c}")
        denom = np.maximum(self.std.reshape(1, 1, c), eps)
        out = (r - self.mean.reshape(1, 1, c)) / denom
        return out.astype(np.float32)


def fit_rpe_norm_stats(rpe_list: list[np.ndarray], eps: float = 1e-8) -> RpeNormStats:
    """Fit μ, σ per channel from a list of raw RPE tensors (N,N,C)."""
    if not rpe_list:
        raise ValueError("fit_rpe_norm_stats requires at least one RPE tensor")
    c = int(rpe_list[0].shape[-1])
    flat = np.concatenate([r.reshape(-1, c) for r in rpe_list], axis=0)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.maximum(std, eps)
    return RpeNormStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


def spectral_energy_diagnostics(
    ybus: np.ndarray,
    *,
    rcond: float = DEFAULT_SVD_RCOND,
    dom_tol: float = DEFAULT_DOM_TOL,
    energy_thresh: float = 0.99,
) -> dict[str, Any]:
    """Singular-value energy distribution + effective rank for reporting."""
    parts = spectral_split_matrices(ybus, rcond=rcond, dom_tol=dom_tol)
    s_asc = np.asarray(parts["s_asc"], dtype=np.float64)
    if s_asc.size == 0:
        return {
            "n_modes": 0,
            "n_dom": 0,
            "energy_frac_dom_inv": float("nan"),
            "energy_frac_dom_inv2": float("nan"),
            "effective_rank_inv": float("nan"),
            "effective_rank_s": float("nan"),
            "s_min": float("nan"),
            "s_max": float("nan"),
            "recon_err_Z": float("nan"),
            "recon_err_RII": float("nan"),
            "recon_err_RVV": float("nan"),
        }
    inv = 1.0 / s_asc
    inv2 = inv * inv
    e_inv = inv**2
    e_inv2 = inv2**2
    dom = parts["dom_mask"]
    frac_dom_inv = float(e_inv[dom].sum() / max(e_inv.sum(), 1e-30))
    frac_dom_inv2 = float(e_inv2[dom].sum() / max(e_inv2.sum(), 1e-30))

    def _eff_rank(w: np.ndarray) -> float:
        w = np.asarray(w, dtype=np.float64)
        w = w[w > 0]
        if w.size == 0:
            return float("nan")
        p = w / w.sum()
        return float(np.exp(-(p * np.log(p + 1e-30)).sum()))

    # Participation count for cumulative energy of (1/σ)^2.
    order = np.argsort(e_inv)[::-1]
    cume = np.cumsum(e_inv[order]) / max(e_inv.sum(), 1e-30)
    n_eff_energy = int(np.searchsorted(cume, energy_thresh) + 1)

    z_err = float(np.max(np.abs(parts["Z_dom"] + parts["Z_rem"] - parts["Z"])))
    rii_err = float(np.max(np.abs(parts["RII_dom"] + parts["RII_rem"] - parts["RII"])))
    rvv_err = float(np.max(np.abs(parts["RVV_dom"] + parts["RVV_rem"] - parts["RVV"])))
    return {
        "n_modes": int(s_asc.size),
        "n_dom": int(dom.sum()),
        "energy_frac_dom_inv": frac_dom_inv,
        "energy_frac_dom_inv2": frac_dom_inv2,
        "effective_rank_inv": _eff_rank(e_inv),
        "effective_rank_s": _eff_rank(s_asc**2),
        "n_modes_for_energy": n_eff_energy,
        "energy_thresh": float(energy_thresh),
        "s_min": float(s_asc[0]),
        "s_max": float(s_asc[-1]),
        "recon_err_Z": z_err,
        "recon_err_RII": rii_err,
        "recon_err_RVV": rvv_err,
    }


def channel_stats_report(rpe: np.ndarray, names: tuple[str, ...] | None = None) -> list[dict[str, float]]:
    """Per-channel mean/std/min/max for pre/post-norm reporting."""
    r = np.asarray(rpe)
    c = int(r.shape[-1])
    if names is None:
        names = RPE_FEATURE_NAMES_12 if c == 12 else RPE_FEATURE_NAMES
    rows: list[dict[str, float]] = []
    for i in range(c):
        plane = r[..., i].ravel()
        name = names[i] if i < len(names) else f"ch{i}"
        rows.append(
            {
                "name": name,
                "channel": float(i),
                "mean": float(plane.mean()),
                "std": float(plane.std()),
                "min": float(plane.min()),
                "max": float(plane.max()),
                "abs_max": float(np.max(np.abs(plane))),
            }
        )
    return rows


def check_moore_penrose(ybus: np.ndarray, z: np.ndarray, atol: float = 1e-3) -> dict[str, float]:
    """Return max residuals for the four Penrose identities (and YZ≈I if square)."""
    y = np.asarray(ybus, dtype=np.complex128)
    z = np.asarray(z, dtype=np.complex128)
    out: dict[str, float] = {}
    out["YZY"] = float(np.max(np.abs(y @ z @ y - y)))
    out["ZYZ"] = float(np.max(np.abs(z @ y @ z - z)))
    yz = y @ z
    out["YZHerm"] = float(np.max(np.abs(yz - yz.conj().T)))
    zy = z @ y
    out["ZYHerm"] = float(np.max(np.abs(zy - zy.conj().T)))
    if y.shape[0] == y.shape[1]:
        out["YZ_I"] = float(np.max(np.abs(yz - np.eye(y.shape[0]))))
    return out
