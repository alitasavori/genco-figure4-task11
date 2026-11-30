"""Graph construction, Ybus, and physically motivated initialization (Version 1.0)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Bus types: 0=PQ, 1=PV, 2=Slack (MATPOWER 1/2/3).
TYPE_PQ = 0
TYPE_PV = 1
TYPE_SLACK = 2


@dataclass
class PowerFlowGraph:
    """Single-network tensors for one forward pass (no batch dim)."""

    num_buses: int
    types: torch.Tensor  # (N,) int64
    x0: torch.Tensor  # (N, 4) P, Q, |V|, theta
    target: torch.Tensor  # (N, 4) reference solution
    edge_index: torch.Tensor  # (2, E) directed, includes both series directions + shunt→ground
    edge_attr: torch.Tensor  # (E, 2) raw [g, b]
    ybus: torch.Tensor  # (N, N) complex64
    spectral_rpe: torch.Tensor  # (N, N, 6) float32
    island_mask: torch.Tensor  # (N, N) bool — True where attention i←j allowed
    ground_index: int  # always num_buses


def matpower_bus_types(bus: np.ndarray) -> np.ndarray:
    """MATPOWER bus column 2 → 0/1/2."""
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
    """Connected components on |Y_offdiag|>0; allow self-attention; block cross-island."""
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
    mask = comp.reshape(n, 1) == comp.reshape(1, n)
    return mask


def initialize_physical_state(
    types: np.ndarray,
    pd: np.ndarray,
    qd: np.ndarray,
    pg: np.ndarray,
    qg: np.ndarray,
    vm_spec: np.ndarray,
    va_spec: np.ndarray,
) -> np.ndarray:
    """Return (N,4) P,Q,|V|,θ initial estimates per spec §4 (no solution leakage)."""
    n = len(types)
    p_net = pg - pd
    q_net = qg - qd
    slack = np.where(types == TYPE_SLACK)[0]
    if len(slack) != 1:
        raise ValueError(f"expected exactly one slack bus, got {len(slack)}")
    s = int(slack[0])
    v_s = float(vm_spec[s])
    th_s = float(va_spec[s])

    x0 = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        t = types[i]
        if t == TYPE_PQ:
            x0[i, 0] = p_net[i]
            x0[i, 1] = q_net[i]
            x0[i, 2] = v_s
            x0[i, 3] = th_s
        elif t == TYPE_PV:
            x0[i, 0] = p_net[i]
            x0[i, 1] = 0.0  # unavailable PF → zero net Q estimate
            x0[i, 2] = float(vm_spec[i])
            x0[i, 3] = th_s
        else:
            x0[i, 0] = -float(np.sum(p_net) - p_net[i])
            x0[i, 1] = -float(np.sum(q_net) - q_net[i])
            x0[i, 2] = float(vm_spec[i])
            x0[i, 3] = float(va_spec[i])
    return x0


def graph_from_matpower_case(
    mpc: dict,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    rcond: float = 1e-12,
) -> PowerFlowGraph:
    """Build graph from a MATPOWER dict (internal numbering, radians, per unit)."""
    from pypower.makeYbus import makeYbus
    from pypower.ext2int import ext2int
    from pypower.idx_bus import PD, QD, VM, VA, GS, BS, BUS_TYPE
    from pypower.idx_gen import PG, QG, GEN_BUS, GEN_STATUS
    from pypower.idx_brch import (
        F_BUS,
        T_BUS,
        BR_R,
        BR_X,
        BR_B,
        TAP,
        SHIFT,
        BR_STATUS,
    )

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

    vm = bus[:, VM]
    va = np.deg2rad(bus[:, VA])
    x0 = initialize_physical_state(types, pd, qd, pg, qg, vm, va)
    target = np.zeros_like(x0)
    target[:, 0] = pg - pd
    target[:, 1] = qg - qd
    target[:, 2] = vm
    target[:, 3] = va

    ybus, _, _ = makeYbus(base_mva, bus, branch)
    ybus_np = np.asarray(ybus.todense())

    from piggn_grit_v10.rpe import compute_spectral_rpe

    rpe = compute_spectral_rpe(ybus_np, rcond=rcond)
    island = build_island_mask(ybus_np)

    edges: list[tuple[int, int, float, float]] = []
  # series branches (tap=1, shift=0 only in v1.0 baseline)
    for row in branch:
        if int(row[BR_STATUS]) <= 0:
            continue
        i, j = int(row[F_BUS]), int(row[T_BUS])
        g, b = series_admittance(float(row[BR_R]), float(row[BR_X]))
        if g == 0.0 and b == 0.0:
            continue
        half_b = float(row[BR_B]) / 2.0
        edges.append((i, j, g, b + half_b))
        edges.append((j, i, g, b + half_b))

    ground = n
    for i in range(n):
        gs = float(bus[i, GS])
        bs = float(bus[i, BS])
        if abs(gs) > 1e-12 or abs(bs) > 1e-12:
            edges.append((i, ground, gs, bs))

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
        ground_index=n,
    )