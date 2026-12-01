"""Graph construction, Ybus, and physically motivated initialization (Version 1.0).

GNN edges:
  * Series: ``[g_series, b_series]`` from branch ``r,x`` only (no line charging on the series edge).
  * Shunt-to-ground: aggregated per-bus shunt including ``GS/BS`` (pu) plus half line-charging
    from each incident branch. Both ``i→g`` and ``g→i`` so the physical bus receives ground messages.

Limitations (baseline v1.0): transformer tap/shift are not in GNN series features; full ``Ybus``
from MATPOWER is used for RPE and physics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from piggn_grit_v10.rpe import (
    RpeNormStats,
    active_rpe_alpha,
    active_rpe_variant,
    compute_spectral_rpe,
)

# Bus types: 0=PQ, 1=PV, 2=Slack (MATPOWER 1/2/3).
TYPE_PQ = 0
TYPE_PV = 1
TYPE_SLACK = 2

SHUNT_EPS = 1e-12


@dataclass
class PowerFlowGraph:
    """Single-network tensors for one forward pass (no batch dim)."""

    num_buses: int
    types: torch.Tensor  # (N,) int64
    x0: torch.Tensor  # (N, 4) P, Q, |V|, theta
    target: torch.Tensor  # (N, 4) reference solution
    edge_index: torch.Tensor  # (2, E) directed series (both ways) + shunt (both ways)
    edge_attr: torch.Tensor  # (E, 2) raw [g, b]
    ybus: torch.Tensor  # (N, N) complex64
    spectral_rpe: torch.Tensor  # (N, N, C) float32; C=6 (A0/A1/A3) or 12 (A2)
    island_mask: torch.Tensor  # (N, N) bool
    ground_index: int  # always num_buses


def matpower_bus_types(bus: np.ndarray) -> np.ndarray:
    mp = bus[:, 1].astype(np.int64)
    out = np.zeros(len(bus), dtype=np.int64)
    out[mp == 1] = TYPE_PQ
    out[mp == 2] = TYPE_PV
    out[mp == 3] = TYPE_SLACK
    return out


def series_admittance(r: float, x: float) -> tuple[float, float]:
    z = complex(r, x)
    if abs(z) < 1e-12:
        return 0.0, 0.0
    y = 1.0 / z
    return float(y.real), float(y.imag)


def build_island_mask(ybus: np.ndarray) -> np.ndarray:
    n = ybus.shape[0]
    adj = np.abs(ybus) > 1e-10
    np.fill_diagonal(adj, False)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j]:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    comp = np.array([find(i) for i in range(n)])
    return comp.reshape(n, 1) == comp.reshape(1, n)


def initialize_physical_state(
    types: np.ndarray,
    pd: np.ndarray,
    qd: np.ndarray,
    pg: np.ndarray,
    vm_spec: np.ndarray,
    va_spec: np.ndarray,
    qg_spec: np.ndarray | None = None,
) -> np.ndarray:
    """Physically motivated ``x0`` using only specified quantities (no solved unknowns).

    PQ: ``P=Pg-Pd``, ``Q=Qg_spec-Qd`` (``Qg_spec`` is scheduled/fixed reactive generation;
    never use a PV/slack *solved* Qg for those bus types).
    PV: ``Q^{(0)}=0`` (Qg unknown). Slack P/Q close the *initialized* non-slack injections.
    """
    n = len(types)
    if qg_spec is None:
        qg_spec = np.zeros(n, dtype=np.float64)
    slack_idx = np.where(types == TYPE_SLACK)[0]
    if len(slack_idx) != 1:
        raise ValueError(f"expected exactly one slack bus, got {len(slack_idx)}")
    s = int(slack_idx[0])
    v_s = float(vm_spec[s])
    th_s = float(va_spec[s])

    x0 = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        t = types[i]
        if t == TYPE_PQ:
            x0[i, 0] = float(pg[i] - pd[i])
            x0[i, 1] = float(qg_spec[i] - qd[i])
            x0[i, 2] = v_s
            x0[i, 3] = th_s
        elif t == TYPE_PV:
            x0[i, 0] = float(pg[i] - pd[i])
            x0[i, 1] = 0.0
            x0[i, 2] = float(vm_spec[i])
            x0[i, 3] = th_s
        else:
            x0[i, 2] = float(vm_spec[i])
            x0[i, 3] = float(va_spec[i])

    mask = np.ones(n, dtype=bool)
    mask[s] = False
    x0[s, 0] = -float(np.sum(x0[mask, 0]))
    x0[s, 1] = -float(np.sum(x0[mask, 1]))
    return x0


def shunt_from_ybus_row_sum(ybus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-bus shunt ``(G,B)`` as the Ybus row sum (device + in-service line charging)."""
    row = np.sum(ybus, axis=1)
    return np.real(row).astype(np.float64), np.imag(row).astype(np.float64)


def _aggregate_shunt_admittance(
    bus: np.ndarray,
    branch: np.ndarray,
    base_mva: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-bus total shunt ``(G,B)`` in pu: bus ``GS/BS`` + half line charging at each terminal."""
    from pypower.idx_bus import GS, BS
    from pypower.idx_brch import BR_B, BR_STATUS, F_BUS, T_BUS

    n = bus.shape[0]
    g_sh = np.zeros(n, dtype=np.float64)
    b_sh = np.zeros(n, dtype=np.float64)
    g_sh += bus[:, GS] / base_mva
    b_sh += bus[:, BS] / base_mva
    for row in branch:
        if int(row[BR_STATUS]) <= 0:
            continue
        bc = float(row[BR_B])
        if abs(bc) < SHUNT_EPS:
            continue
        i, j = int(row[F_BUS]), int(row[T_BUS])
        b_sh[i] += bc / 2.0
        b_sh[j] += bc / 2.0
    return g_sh, b_sh


def graph_from_matpower_case(
    mpc: dict,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    rcond: float = 1e-12,
    rpe_norm: RpeNormStats | None = None,
    rpe_variant: str | None = None,
    rpe_alpha: float | None = None,
) -> PowerFlowGraph:
    from pypower.makeYbus import makeYbus
    from pypower.ext2int import ext2int
    from pypower.idx_bus import PD, QD, VM, VA
    from pypower.idx_gen import PG, QG, GEN_BUS, GEN_STATUS
    from pypower.idx_brch import F_BUS, T_BUS, BR_R, BR_X, BR_STATUS

    device = device or torch.device("cpu")
    int_mpc = ext2int(mpc)
    bus = int_mpc["bus"]
    gen = int_mpc["gen"]
    branch = int_mpc["branch"]
    base_mva = float(int_mpc["baseMVA"])
    n = bus.shape[0]
    types = matpower_bus_types(bus)

    pd = bus[:, PD] / base_mva
    qd = bus[:, QD] / base_mva
    pg = np.zeros(n)
    qg = np.zeros(n)
    for row in gen:
        if int(row[GEN_STATUS]) <= 0:
            continue
        b = int(row[GEN_BUS])
        pg[b] += row[PG] / base_mva
        qg[b] += row[QG] / base_mva

    # Specified Qg for PQ only (PV/Slack Qg in a solved case is unknown / solved — not an input).
    qg_spec = np.where(types == TYPE_PQ, qg, 0.0)

    vm = bus[:, VM]
    va = np.deg2rad(bus[:, VA])
    x0 = initialize_physical_state(types, pd, qd, pg, vm, va, qg_spec=qg_spec)

    target = np.zeros_like(x0)
    target[:, 0] = pg - pd
    target[:, 1] = qg - qd
    target[:, 2] = vm
    target[:, 3] = va

    ybus, _, _ = makeYbus(base_mva, bus, branch)
    ybus_np = np.asarray(ybus.todense())
    island = build_island_mask(ybus_np)

    variant = rpe_variant if rpe_variant is not None else active_rpe_variant()
    alpha = rpe_alpha if rpe_alpha is not None else active_rpe_alpha()
    rpe_raw = compute_spectral_rpe(ybus_np, rcond=rcond, variant=variant, alpha=alpha)
    rpe = rpe_norm.apply(rpe_raw) if rpe_norm is not None else rpe_raw

    g_sh, b_sh = _aggregate_shunt_admittance(bus, branch, base_mva)
    ground = n
    edges: list[tuple[int, int, float, float]] = []

    for row in branch:
        if int(row[BR_STATUS]) <= 0:
            continue
        i, j = int(row[F_BUS]), int(row[T_BUS])
        g, b = series_admittance(float(row[BR_R]), float(row[BR_X]))
        if g == 0.0 and b == 0.0:
            continue
        edges.append((i, j, g, b))
        edges.append((j, i, g, b))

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

    return PowerFlowGraph(
        num_buses=n,
        types=torch.tensor(types, dtype=torch.long, device=device),
        x0=torch.tensor(x0, dtype=dtype, device=device),
        target=torch.tensor(target, dtype=dtype, device=device),
        edge_index=torch.tensor(ei, dtype=torch.long, device=device),
        edge_attr=torch.tensor(ea, dtype=dtype, device=device),
        ybus=torch.tensor(ybus_np, dtype=torch.complex64, device=device),
        spectral_rpe=torch.tensor(rpe, dtype=torch.float32, device=device),
        island_mask=torch.tensor(island, dtype=torch.bool, device=device),
        ground_index=ground,
    )