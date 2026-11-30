"""PFΔ Task 1.1 (IEEE 57) data — same parquet layout and splits as ``train_tpgt_task11``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from piggn_grit_v10.graph import (
    TYPE_PQ,
    PowerFlowGraph,
    build_island_mask,
    initialize_physical_state,
    series_admittance,
    shunt_from_ybus_row_sum,
    SHUNT_EPS,
)
from piggn_grit_v10.metrics import pbl_stats
from piggn_grit_v10.rpe import RpeNormStats, compute_spectral_rpe, fit_rpe_norm_stats

if TYPE_CHECKING:
    from train_tpgt_task11 import Network, Split

BASE_MVA = 100.0
CASE_NAME = "case57"
DEFAULT_EPOCHS = 100
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_LR = 3e-4
TEST_CATEGORIES = (
    ("N", "test", "n", "feasible"),
    ("N-1", "test", "n-1", "feasible"),
    ("N-2", "test", "n-2", "feasible"),
)


def _import_tpgt():
    os.environ.setdefault("GENCO_TPGT_CASE", CASE_NAME)
    import train_tpgt_task11 as tpgt

    tpgt.apply_case_config()
    return tpgt


def parse_data_fraction() -> float:
    env = os.environ.get("PIGGN_DATA_FRACTION", "").strip() or os.environ.get(
        "GENCO_TPGT_DATA_FRACTION", ""
    ).strip()
    if env:
        return float(env)
    return 1.0


def parse_seeds() -> tuple[int, ...]:
    raw = os.environ.get("PIGGN_SEEDS", "").strip()
    if raw:
        return tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    return DEFAULT_SEEDS


def parse_epochs() -> int:
    return int(os.environ.get("PIGGN_EPOCHS", str(DEFAULT_EPOCHS)))


def scenario_cap(raw: Path, fraction: float) -> int:
    tpgt = _import_tpgt()
    full = tpgt.scenario_count(raw)
    if fraction >= 1.0:
        return full
    if fraction <= 0.0:
        raise ValueError(f"data fraction must be in (0, 1], got {fraction}")
    return max(1, min(full, int(full * fraction)))


def resolve_data_root() -> Path:
    """Locate ``pfdelta_task1.1_case57`` (same vendor path as TPGT case57)."""
    tpgt = _import_tpgt()
    override = os.environ.get("PIGGN_PFDELTA_ROOT", "").strip()
    if override:
        root = Path(override)
        if not (root / CASE_NAME).is_dir():
            raise FileNotFoundError(f"PIGGN_PFDELTA_ROOT missing {CASE_NAME}/ under {root}")
        return root
    drive = tpgt.google_drive_root()
    work = Path.cwd()
    return tpgt.ensure_dataset(work, drive, tpgt.TASKS["1.1"])


def load_folder_split(
    data_root: Path,
    split: str,
    topology: str,
    condition: str,
    *,
    name: str,
    fraction: float,
):
    tpgt = _import_tpgt()
    raw = tpgt.raw_dir(data_root, split, topology, condition)
    if not (raw / "bus_data.parquet").is_file():
        raise FileNotFoundError(f"Missing PFΔ parquet at {raw}")
    cap = scenario_cap(raw, fraction)
    return tpgt.read_split(raw, name, prefix_end=cap)


def load_train_split(data_root: Path, fraction: float):
    """Training = ``train/n/feasible`` only (disjoint from validation)."""
    return load_folder_split(
        data_root, "train", "n", "feasible", name="train_n", fraction=fraction
    )


def load_valid_split(data_root: Path, fraction: float):
    """Validation = ``valid/n/feasible`` only (never mixed into training)."""
    return load_folder_split(
        data_root, "valid", "n", "feasible", name="valid_n", fraction=fraction
    )


def load_training_union(data_root: Path, fraction: float):
    """Deprecated: train∪valid overlaps validation. Prefer ``load_train_split``."""
    tpgt = _import_tpgt()
    return tpgt.merge_splits(
        load_train_split(data_root, fraction),
        load_valid_split(data_root, fraction),
    )


def load_test_category(data_root: Path, split: str, topology: str, condition: str, label: str):
    """Test splits always use full scenario count (DATA_FRACTION does not apply)."""
    return load_folder_split(
        data_root, split, topology, condition, name=f"test_{label}", fraction=1.0
    )


def fit_rpe_norm_from_split(split, max_networks: int = 32) -> RpeNormStats | None:
    """Channel-wise RPE stats from distinct topologies in the train union."""
    rpes: list[np.ndarray] = []
    seen = 0
    for net in split.networks:
        if seen >= max_networks:
            break
        y = net.ybus.cpu().numpy().astype(np.complex128)
        rpes.append(compute_spectral_rpe(y))
        seen += 1
    if not rpes:
        return None
    return fit_rpe_norm_stats(rpes)


@dataclass
class _StaticTopology:
    num_buses: int
    types: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    ybus: torch.Tensor
    spectral_rpe: torch.Tensor
    island_mask: torch.Tensor
    ground_index: int


class GraphTopologyCache:
    """Build ``PowerFlowGraph`` views over a TPGT ``Split`` (topology tensors cached per network)."""

    def __init__(
        self,
        split: Split,
        device: torch.device,
        *,
        rpe_norm: RpeNormStats | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.split = split
        self.device = device
        self.rpe_norm = rpe_norm
        self.dtype = dtype
        self._static: dict[int, _StaticTopology] = {}

    def _build_static(self, network: Network) -> _StaticTopology:
        """Build G, Y, R from the *same* Network (contingency-consistent)."""
        types_np = network.types.cpu().numpy().astype(np.int64)
        n = int(types_np.shape[0])
        ybus_np = network.ybus.cpu().numpy().astype(np.complex128)
        # RPE always from this topology's Y (N-1/N-2 ≠ base N).
        rpe_raw = compute_spectral_rpe(ybus_np)
        if not np.isfinite(rpe_raw).all():
            raise RuntimeError("non-finite spectral RPE for a topology")
        rpe = self.rpe_norm.apply(rpe_raw) if self.rpe_norm is not None else rpe_raw
        island = build_island_mask(ybus_np)
        ground = n
        edges: list[tuple[int, int, float, float]] = []
        # In-service series only (outages already dropped from Network.branches).
        if network.branches:
            for i, j, r, x in network.branches:
                g, b = series_admittance(float(r), float(x))
                if g == 0.0 and b == 0.0:
                    continue
                edges.append((int(i), int(j), g, b))
                edges.append((int(j), int(i), g, b))
        # Shunt = Y row sum → device BS + charging of *in-service* branches only.
        g_sh, b_sh = shunt_from_ybus_row_sum(ybus_np)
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
        return _StaticTopology(
            num_buses=n,
            types=torch.tensor(types_np, dtype=torch.long, device=self.device),
            edge_index=torch.tensor(ei, dtype=torch.long, device=self.device),
            edge_attr=torch.tensor(ea, dtype=self.dtype, device=self.device),
            ybus=network.ybus.to(device=self.device, dtype=torch.complex64),
            spectral_rpe=torch.tensor(rpe, dtype=torch.float32, device=self.device),
            island_mask=torch.tensor(island, dtype=torch.bool, device=self.device),
            ground_index=ground,
        )

    def graph_at(self, index: int) -> PowerFlowGraph:
        split = self.split
        nid = int(split.network_index[index].item())
        if nid not in self._static:
            self._static[nid] = self._build_static(split.networks[nid])
        static = self._static[nid]
        pd = split.demand_p[index].cpu().numpy()
        qd = split.demand_q[index].cpu().numpy()
        pg = split.supply_p[index].cpu().numpy()
        # supply_q is Qg from parquet; only PQ buses treat it as specified (PV uses 0).
        qg_all = split.supply_q[index].cpu().numpy()
        types = static.types.cpu().numpy()
        qg_spec = np.where(types == TYPE_PQ, qg_all, 0.0)
        vm = split.voltage[index].cpu().numpy()
        va = split.angle[index].cpu().numpy()
        x0 = initialize_physical_state(types, pd, qd, pg, vm, va, qg_spec=qg_spec)
        target = np.zeros_like(x0)
        target[:, 0] = split.power_p[index].cpu().numpy()
        target[:, 1] = split.power_q[index].cpu().numpy()
        target[:, 2] = vm
        target[:, 3] = va
        return PowerFlowGraph(
            num_buses=static.num_buses,
            types=static.types,
            x0=torch.tensor(x0, dtype=self.dtype, device=self.device),
            target=torch.tensor(target, dtype=self.dtype, device=self.device),
            edge_index=static.edge_index,
            edge_attr=static.edge_attr,
            ybus=static.ybus,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
        )


def mean_pbl_on_split(
    model,
    cache: GraphTopologyCache,
    *,
    progress_every: int = 500,
    label: str | None = None,
) -> float:
    """Mean over scenarios of per-bus mean PBL (same aggregation as TPGT ``evaluate_pbl``)."""
    model.eval()
    total = 0.0
    n = int(cache.split.count)
    with torch.no_grad():
        for i in range(n):
            g = cache.graph_at(i)
            total += pbl_stats(model(g), g.ybus)["pbl_mean"]
            if label and progress_every > 0 and (i == 0 or (i + 1) % progress_every == 0 or i + 1 == n):
                print(f"  {label}: scored {i + 1}/{n} scenarios", flush=True)
    model.train()
    return total / max(n, 1)


def split_pbl_report(model, cache: GraphTopologyCache) -> dict[str, float]:
    """Mean / max / p95 PBL — mean matches TPGT; max/p95 pool all bus residuals."""
    from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus

    model.eval()
    scenario_means: list[float] = []
    bus_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(cache.split.count):
            g = cache.graph_at(i)
            pred = model(g)
            per_bus = pbl_per_bus(nodal_power_residual(pred, g.ybus))
            scenario_means.append(float(per_bus.mean()))
            bus_chunks.append(per_bus.cpu().numpy())
    model.train()
    flat = np.concatenate(bus_chunks) if bus_chunks else np.array([], dtype=np.float64)
    return {
        "pbl_mean": float(np.mean(scenario_means)) if scenario_means else float("nan"),
        "pbl_max": float(flat.max()) if flat.size else float("nan"),
        "pbl_p95": float(np.quantile(flat, 0.95)) if flat.size else float("nan"),
    }