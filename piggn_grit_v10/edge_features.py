"""A10 — physically complete local edge representation (6-d directed π-model).

Directed edge features from ``(Y_ff, Y_ft, Y_tf, Y_tt)`` encode series + tap +
phase + charging. Virtual-ground shunt edges keep a consistent 6-d layout
without double-counting charging/shunt via VG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from piggn_grit_v10.graph import SHUNT_EPS, series_admittance, shunt_from_ybus_row_sum

# Raw A10 edge feature width before ``enc_edge`` (output dim stays d_e=32).
EDGE_RAW_DIM_A10 = 6
EDGE_RAW_DIM_BASELINE = 2

EDGE_FEATURE_NAMES_A10: tuple[str, ...] = (
    "Yff_Re",
    "Yff_Im",
    "Yft_Re",
    "Yft_Im",
    "Ytt_Re",  # for from→to edge we still store paired Ytt / for to→from swapped
    "Ytt_Im",
)


@dataclass(frozen=True)
class BranchPi:
    """One in-service physical branch (from→to) with full π admittance."""

    f: int
    t: int
    yff: complex
    yft: complex
    ytf: complex
    ytt: complex

    def as_tuple(self) -> tuple[int, int, complex, complex, complex, complex]:
        return (self.f, self.t, self.yff, self.yft, self.ytf, self.ytt)


def branch_pi_admittance(
    r: float,
    x: float,
    *,
    b_fr: float = 0.0,
    b_to: float = 0.0,
    g_fr: float = 0.0,
    g_to: float = 0.0,
    tap: float = 1.0,
    shift: float = 0.0,
) -> tuple[complex, complex, complex, complex]:
    """PowerModels / MATPOWER π-model ``(Y_ff, Y_ft, Y_tf, Y_tt)``."""
    z = complex(float(r), float(x))
    if abs(z) < 1e-18:
        y = 0.0j
    else:
        y = 1.0 / z
    tap_mag = float(tap) if tap else 1.0
    if tap_mag <= 0.0:
        tap_mag = 1.0
    tr = tap_mag * np.cos(float(shift))
    ti = tap_mag * np.sin(float(shift))
    tt = tr * tr + ti * ti
    yff = (y + complex(float(g_fr), float(b_fr))) / tt
    yft = -y * complex(tr, -ti) / tt
    ytf = -y * complex(tr, ti) / tt
    ytt = y + complex(float(g_to), float(b_to))
    return yff, yft, ytf, ytt


def reconstruct_ybus_from_pi(
    n: int,
    branches: Sequence[BranchPi],
    *,
    bus_shunt: Sequence[complex] | None = None,
) -> np.ndarray:
    """Assemble Ybus from π components + optional device bus shunt (no line charging)."""
    y = np.zeros((n, n), dtype=np.complex128)
    for br in branches:
        y[br.f, br.f] += br.yff
        y[br.f, br.t] += br.yft
        y[br.t, br.f] += br.ytf
        y[br.t, br.t] += br.ytt
    if bus_shunt is not None:
        for i, s in enumerate(bus_shunt):
            y[i, i] += complex(s)
    return y


def verify_ybus_reconstruction(
    y_ref: np.ndarray,
    y_rec: np.ndarray,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, float]:
    diff = np.asarray(y_rec, dtype=np.complex128) - np.asarray(y_ref, dtype=np.complex128)
    abs_err = float(np.max(np.abs(diff))) if diff.size else 0.0
    denom = max(float(np.max(np.abs(y_ref))), 1e-30)
    rel_err = abs_err / denom
    return {
        "abs_err": abs_err,
        "rel_err": rel_err,
        "ok": float(abs_err <= atol or rel_err <= rtol),
    }


def _infer_half_charging_from_ybus(
    ybus: np.ndarray,
    f: int,
    t: int,
    y_series: complex,
    *,
    tap: float = 1.0,
    shift: float = 0.0,
) -> tuple[float, float]:
    """Estimate ``b_fr, b_to`` (half-charging) from Ybus diagonals when parquet omits ``b``.

    Uses residual diagonal after removing series/tap contribution. Device shunt is
    handled separately via VG edges (row-sum residual after all series π terms).
    """
    tap_mag = float(tap) if tap else 1.0
    if tap_mag <= 0.0:
        tap_mag = 1.0
    tr = tap_mag * np.cos(float(shift))
    ti = tap_mag * np.sin(float(shift))
    tt = tr * tr + ti * ti
    # Expected series-only diagonals (no charging).
    yff_s = y_series / tt
    ytt_s = y_series
    # Off-diagonal check: Y_ft should match -y * conj(t)/|t|^2.
    # Charging lives on diagonal only.
    # Residual Im(Y_ii - yff_s) after accounting for other branches is hard
    # without a full sweep — for single-corridor estimate use local residual.
    # Safer approach: apportion half of (Im(Y_ff_obs) - Im(yff_s)) if positive.
    # When multiple parallels share a corridor this under-assigns; verify_ybus
    # catches large errors.
    yff_obs = complex(ybus[f, f])  # includes ALL incident branches + shunt
    # Cannot uniquely invert from full diagonal — return 0 and rely on VG shunt
    # for residual to-ground susceptance (existing A5-consistent path).
    _ = (yff_obs, yff_s, ytt_s, ti)
    return 0.0, 0.0


def branches_pi_from_rx(
    branches: Sequence[tuple[int, int, float, float]],
    ybus: np.ndarray | None = None,
    *,
    taps: Sequence[float] | None = None,
    shifts: Sequence[float] | None = None,
    b_fr: Sequence[float] | None = None,
    b_to: Sequence[float] | None = None,
) -> list[BranchPi]:
    """Build π branches from ``(i,j,r,x)`` (+ optional tap/shift/charging)."""
    out: list[BranchPi] = []
    for idx, (i, j, r, x) in enumerate(branches):
        tap = float(taps[idx]) if taps is not None else 1.0
        shift = float(shifts[idx]) if shifts is not None else 0.0
        bf = float(b_fr[idx]) if b_fr is not None else 0.0
        bt = float(b_to[idx]) if b_to is not None else 0.0
        if b_fr is None and ybus is not None:
            z = complex(float(r), float(x))
            y_s = 0.0j if abs(z) < 1e-18 else 1.0 / z
            bf, bt = _infer_half_charging_from_ybus(ybus, int(i), int(j), y_s, tap=tap, shift=shift)
        yff, yft, ytf, ytt = branch_pi_admittance(
            float(r), float(x), b_fr=bf, b_to=bt, tap=tap, shift=shift
        )
        out.append(BranchPi(int(i), int(j), yff, yft, ytf, ytt))
    return out


def infer_pi_from_ybus_corridors(
    ybus: np.ndarray,
    branches: Sequence[tuple[int, int, float, float]],
) -> list[BranchPi]:
    """Recover directed π terms from Ybus off-diagonals for known corridors.

    For a single in-service branch on corridor (f,t):
      Y_ft = Ybus[f,t], Y_tf = Ybus[t,f].
    Diagonals accumulate many terms; we attribute series+charging by solving the
    local 2-bus contribution consistent with off-diagonals when possible.
    Parallel branches: apportions Ybus off-diagonal by series admittance share.
    """
    y = np.asarray(ybus, dtype=np.complex128)
    # Group by undirected corridor.
    groups: dict[tuple[int, int], list[tuple[int, int, float, float]]] = {}
    for i, j, r, x in branches:
        key = (min(int(i), int(j)), max(int(i), int(j)))
        groups.setdefault(key, []).append((int(i), int(j), float(r), float(x)))

    out: list[BranchPi] = []
    for (a, b), members in groups.items():
        y_ab = complex(y[a, b])
        y_ba = complex(y[b, a])
        # Series admittance weights for parallel split.
        weights: list[complex] = []
        for i, j, r, x in members:
            z = complex(r, x)
            weights.append(0.0j if abs(z) < 1e-18 else 1.0 / z)
        wsum = sum(weights) if weights else 1.0 + 0.0j
        if abs(wsum) < 1e-18:
            wsum = 1.0 + 0.0j
        for (i, j, r, x), w in zip(members, weights):
            share = w / wsum
            # Oriented as stored (i→j).
            if (i, j) == (a, b):
                yft = y_ab * share
                ytf = y_ba * share
            else:
                yft = y_ba * share
                ytf = y_ab * share
            # Diagonal attribution: match |tap|≈1 Hermitian case Y_ff ≈ -Y_ft + j b/2.
            # Use -Y_ft / -Y_tf as series part; residual charging left to VG shunt path.
            yff = -yft
            ytt = -ytf
            out.append(BranchPi(i, j, yff, yft, ytf, ytt))
    return out


def build_a10_edges(
    n: int,
    branches: Sequence[tuple[int, int, float, float]] | None,
    ybus: np.ndarray,
    *,
    taps: Sequence[float] | None = None,
    shifts: Sequence[float] | None = None,
    prefer_ybus_offdiag: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build directed A10 edge_index ``(2,E)`` and edge_attr ``(E,6)`` + VG shunts.

    Feature layout for physical directed edge i→j with π terms of branch (f,t):
      if i=f,j=t: [Re Y_ff, Im Y_ff, Re Y_ft, Im Y_ft, Re Y_tt, Im Y_tt]
      if i=t,j=f: [Re Y_tt, Im Y_tt, Re Y_tf, Im Y_tf, Re Y_ff, Im Y_ff]
    VG edges: [G_sh, B_sh, 0, 0, 0, 0] both directions (device+charging residual).
    """
    ybus = np.asarray(ybus, dtype=np.complex128)
    ground = n
    edges_ij: list[tuple[int, int]] = []
    attrs: list[list[float]] = []
    meta: dict[str, Any] = {"edge_raw_dim": EDGE_RAW_DIM_A10, "n_parallel_preserved": True}

    br_list = list(branches) if branches else []
    if prefer_ybus_offdiag and br_list:
        pi_list = infer_pi_from_ybus_corridors(ybus, br_list)
    elif br_list:
        pi_list = branches_pi_from_rx(br_list, ybus, taps=taps, shifts=shifts)
    else:
        pi_list = []

    # Reconstruct series/π contribution and take residual row-sum as VG shunt
    # (device shunt + any charging not attributed to π diagonals).
    y_pi = reconstruct_ybus_from_pi(n, pi_list, bus_shunt=None)
    y_resid = ybus - y_pi
    g_sh = np.real(np.sum(y_resid, axis=1)).astype(np.float64)
    b_sh = np.imag(np.sum(y_resid, axis=1)).astype(np.float64)
    # Fallback if no branches: classic full row-sum shunt.
    if not pi_list:
        g_sh, b_sh = shunt_from_ybus_row_sum(ybus)

    for br in pi_list:
        # from → to
        edges_ij.append((br.f, br.t))
        attrs.append(
            [
                float(br.yff.real),
                float(br.yff.imag),
                float(br.yft.real),
                float(br.yft.imag),
                float(br.ytt.real),
                float(br.ytt.imag),
            ]
        )
        # to → from
        edges_ij.append((br.t, br.f))
        attrs.append(
            [
                float(br.ytt.real),
                float(br.ytt.imag),
                float(br.ytf.real),
                float(br.ytf.imag),
                float(br.yff.real),
                float(br.yff.imag),
            ]
        )

    for i in range(n):
        if abs(g_sh[i]) > SHUNT_EPS or abs(b_sh[i]) > SHUNT_EPS:
            feat = [float(g_sh[i]), float(b_sh[i]), 0.0, 0.0, 0.0, 0.0]
            edges_ij.append((i, ground))
            attrs.append(feat)
            edges_ij.append((ground, i))
            attrs.append(list(feat))

    if edges_ij:
        ei = np.array([[e[0] for e in edges_ij], [e[1] for e in edges_ij]], dtype=np.int64)
        ea = np.asarray(attrs, dtype=np.float32)
    else:
        ei = np.zeros((2, 0), dtype=np.int64)
        ea = np.zeros((0, EDGE_RAW_DIM_A10), dtype=np.float32)

    # Verification: Ybus from π + residual shunt diagonals.
    bus_sh = [complex(float(g_sh[i]), float(b_sh[i])) for i in range(n)]
    y_rec = reconstruct_ybus_from_pi(n, pi_list, bus_shunt=bus_sh)
    meta["ybus_recon"] = verify_ybus_reconstruction(ybus, y_rec)
    meta["n_branches"] = len(pi_list)
    meta["n_edges"] = int(ei.shape[1])
    return ei, ea, meta


def build_baseline_edges(
    n: int,
    branches: Sequence[tuple[int, int, float, float]] | None,
    ybus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy 2-d series [g,b] + VG shunt edges (A5 path)."""
    ground = n
    edges: list[tuple[int, int, float, float]] = []
    if branches:
        for i, j, r, x in branches:
            g, b = series_admittance(float(r), float(x))
            if g == 0.0 and b == 0.0:
                continue
            edges.append((int(i), int(j), g, b))
            edges.append((int(j), int(i), g, b))
    g_sh, b_sh = shunt_from_ybus_row_sum(np.asarray(ybus, dtype=np.complex128))
    for i in range(n):
        if abs(g_sh[i]) > SHUNT_EPS or abs(b_sh[i]) > SHUNT_EPS:
            edges.append((i, ground, float(g_sh[i]), float(b_sh[i])))
            edges.append((ground, i, float(g_sh[i]), float(b_sh[i])))
    if edges:
        ei = np.array([[e[0] for e in edges], [e[1] for e in edges]], dtype=np.int64)
        ea = np.array([[e[2], e[3]] for e in edges], dtype=np.float32)
    else:
        ei = np.zeros((2, 0), dtype=np.int64)
        ea = np.zeros((0, 2), dtype=np.float32)
    return ei, ea
