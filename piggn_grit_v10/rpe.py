"""Fixed six-channel spectral RPE from full Ybus (Version 1.0)."""

from __future__ import annotations

import numpy as np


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
    return r.astype(np.float32)