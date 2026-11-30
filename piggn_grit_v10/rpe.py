"""Fixed six-channel spectral RPE from full Ybus (Version 1.0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Channel order matches ``compute_spectral_rpe`` stack (and ``layers.RPE_DIM=6``).
# Names mirror TPGT ``RPE_FEATURE_NAMES`` so ablation JSON/logs stay comparable.
RPE_FEATURE_NAMES: tuple[str, ...] = (
    "Z_Re",
    "Z_Im",
    "ZHZ_Re",
    "ZHZ_Im",
    "ZZH_Re",
    "ZZH_Im",
)
RPE_DIM = len(RPE_FEATURE_NAMES)


def compute_spectral_rpe(ybus: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    """Moore–Penrose pseudoinverse RPE: stack Re/Im of Z, Z^H Z, Z Z^H."""
    ybus = np.asarray(ybus, dtype=np.complex128)
    z = np.linalg.pinv(ybus, rcond=rcond)
    r_vi = z
    r_ii = z.conj().T @ z
    r_vv = z @ z.conj().T
    r = np.stack(
        [
            r_vi.real,
            r_vi.imag,
            r_ii.real,
            r_ii.imag,
            r_vv.real,
            r_vv.imag,
        ],
        axis=-1,
    )
    if r.shape[-1] != RPE_DIM:
        raise RuntimeError(f"spectral RPE last-dim {r.shape[-1]} != RPE_DIM={RPE_DIM}")
    return r.astype(np.float32)


@dataclass
class RpeNormStats:
    """Channel-wise mean/std over training graphs (6 channels)."""

    mean: np.ndarray  # (6,)
    std: np.ndarray  # (6,)

    def apply(self, r: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        out = (r - self.mean.reshape(1, 1, 6)) / (self.std.reshape(1, 1, 6) + eps)
        return out.astype(np.float32)


def fit_rpe_norm_stats(rpe_list: list[np.ndarray], eps: float = 1e-8) -> RpeNormStats:
    """Fit μ, σ per channel from a list of raw RPE tensors (N,N,6)."""
    flat = np.concatenate([r.reshape(-1, 6) for r in rpe_list], axis=0)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std = np.maximum(std, eps)
    return RpeNormStats(mean=mean.astype(np.float32), std=std.astype(np.float32))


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