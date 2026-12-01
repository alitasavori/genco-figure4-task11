"""PFΔ Task 1.1 (IEEE 57) data — same parquet layout and splits as ``train_tpgt_task11``."""

from __future__ import annotations

import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np
import torch

from piggn_grit_v10.edge_features import (
    EDGE_RAW_DIM_A10,
    EDGE_RAW_DIM_BASELINE,
    build_a10_edges,
    build_baseline_edges,
)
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
from piggn_grit_v10.rpe import (
    RpeNormStats,
    active_rpe_alpha,
    active_rpe_variant,
    compute_spectral_rpe,
    fit_a6_rpe_norm_stats,
    fit_rpe_norm_stats,
    normalize_rpe_variant,
    variant_uses_standardization,
)

if TYPE_CHECKING:
    from train_tpgt_task11 import Network, Split

BASE_MVA = 100.0
CASE_NAME = "case57"
DEFAULT_EPOCHS = 100
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_LR = 3e-4
SPLIT_CACHE_VERSION = "piggn-split-1"
# Scenario x0/target are RPE-agnostic — shared across A0–A5 (FRESH_START does not wipe these).
STATES_CACHE_VERSION = "piggn-states-1"
# Per-topology graph structure (edges/Y/island) is RPE-agnostic for baseline edges.
TOPO_STRUCT_CACHE_VERSION = "piggn-topo-struct-1"
# A10 6-d edge structure (isolated from baseline 2-d cache).
TOPO_STRUCT_CACHE_VERSION_A10 = "piggn-topo-struct-a10-1"
# Spectral RPE tensors are keyed by variant (+ alpha when relevant).
RPE_TENSOR_CACHE_VERSION = "piggn-rpe-tensor-1"
TEST_CATEGORIES = (
    ("N", "test", "n", "feasible"),
    ("N-1", "test", "n-1", "feasible"),
    ("N-2", "test", "n-2", "feasible"),
    # Same C2I (nose) slot TPGT uses for Figure-4 bars; skipped if parquet missing.
    ("C2I", "test", "n", "nose"),
)


def _import_tpgt():
    os.environ.setdefault("GENCO_TPGT_CASE", CASE_NAME)
    if "train_tpgt_task11" not in sys.modules:
        print("[piggn] importing train_tpgt_task11 (large module; can take ~30–90s)…", flush=True)
        t0 = time.perf_counter()
        import train_tpgt_task11 as tpgt

        print(f"[piggn] train_tpgt_task11 imported in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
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


def split_cache_dir() -> Path:
    """Prefer Colab local SSD; else repo ``results/piggn_split_cache``."""
    override = os.environ.get("PIGGN_SPLIT_CACHE", "").strip()
    if override:
        path = Path(override)
    elif Path("/content").is_dir():
        path = Path("/content/piggn_case57_split_cache")
    else:
        path = Path.cwd() / "results" / "piggn_split_cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cache_key(raw: Path, name: str, cap: int) -> str:
    bus = raw / "bus_data.parquet"
    stamp = f"{SPLIT_CACHE_VERSION}|{raw.resolve()}|{name}|{cap}|{bus.stat().st_size}|{int(bus.stat().st_mtime)}"
    return hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:20]


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _ybus_fingerprint(ybus: np.ndarray | torch.Tensor) -> str:
    if torch.is_tensor(ybus):
        arr = ybus.detach().cpu().numpy()
    else:
        arr = np.asarray(ybus)
    # Complex128 bytes → stable short id (topology identity across RPE variants).
    raw = np.ascontiguousarray(arr.astype(np.complex128)).tobytes()
    return hashlib.sha1(raw).hexdigest()[:16]


def _split_states_cache_path(split, tag: str) -> Path:
    n = int(split.count)
    n_topo = len(split.networks)
    stamp = (
        f"{STATES_CACHE_VERSION}|{tag}|n={n}|topo={n_topo}|"
        f"net0={_ybus_fingerprint(split.networks[0].ybus)}"
    )
    key = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:20]
    return split_cache_dir() / f"states_{tag}_{n}_{key}.pt"


def _topo_struct_cache_path(ybus_fp: str, n_bus: int, *, edge_raw_dim: int = 2) -> Path:
    if int(edge_raw_dim) == EDGE_RAW_DIM_A10:
        stamp = f"{TOPO_STRUCT_CACHE_VERSION_A10}|{ybus_fp}|n={n_bus}|e6"
        key = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:16]
        return split_cache_dir() / f"topo_a10_{ybus_fp}_{key}.pt"
    stamp = f"{TOPO_STRUCT_CACHE_VERSION}|{ybus_fp}|n={n_bus}"
    key = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:16]
    return split_cache_dir() / f"topo_{ybus_fp}_{key}.pt"


def _rpe_tensor_cache_path(ybus_fp: str, variant: str, alpha: float) -> Path:
    stamp = f"{RPE_TENSOR_CACHE_VERSION}|{ybus_fp}|{variant}|a={alpha:g}"
    key = hashlib.sha1(stamp.encode("utf-8")).hexdigest()[:16]
    return split_cache_dir() / f"rpe_{variant}_{ybus_fp}_{key}.pt"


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
    key = _cache_key(raw, name, cap)
    cache_path = split_cache_dir() / f"{name}_{cap}_{key}.pt"
    tag = f"{name}_{cap}_{key}"
    if cache_path.is_file():
        print(
            f"[piggn] loading cached split {name} ({cap} scenarios) from {cache_path} "
            f"(RPE-agnostic; reused across a0–a5)",
            flush=True,
        )
        t0 = time.perf_counter()
        split_obj = _torch_load(cache_path)
        print(f"[piggn] cached {name} ready in {time.perf_counter() - t0:.1f}s", flush=True)
        setattr(split_obj, "_piggn_cache_tag", tag)
        return split_obj
    print(
        f"[piggn] building split {name} from parquet ({cap} scenarios) — first time can take several minutes…",
        flush=True,
    )
    t0 = time.perf_counter()
    split_obj = tpgt.read_split(raw, name, prefix_end=cap)
    torch.save(split_obj, cache_path)
    setattr(split_obj, "_piggn_cache_tag", tag)
    print(
        f"[piggn] built+cached {name}: {split_obj.count} scenarios, "
        f"{len(split_obj.networks)} topologies in {time.perf_counter() - t0:.1f}s → {cache_path}",
        flush=True,
    )
    return split_obj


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


def fit_rpe_norm_from_split(
    split,
    max_networks: int = 32,
    *,
    rpe_variant: str | None = None,
    rpe_alpha: float | None = None,
) -> RpeNormStats | None:
    """Channel-wise RPE stats from distinct topologies in the train union.

    Fits μ,s on **training topologies only**; reuse for valid/test.
    A6 uses island-masked equal-topology weighting (see ``fit_a6_rpe_norm_stats``).
    """
    variant = normalize_rpe_variant(
        rpe_variant if rpe_variant is not None else active_rpe_variant()
    )
    alpha = rpe_alpha if rpe_alpha is not None else active_rpe_alpha()
    if not variant_uses_standardization(variant):
        return None
    # A6: careful topology/pair weighting; exclude cross-island pairs.
    if variant == "a6":
        samples: list[tuple[np.ndarray, np.ndarray | None]] = []
        seen = 0
        for net in split.networks:
            if seen >= max_networks:
                break
            y = net.ybus.cpu().numpy().astype(np.complex128)
            types = net.types.cpu().numpy().astype(np.int64)
            # Raw A5 formula (a6 construction key maps to same tensor).
            rpe = compute_spectral_rpe(y, variant="a6", alpha=alpha, types=types)
            island = build_island_mask(y)
            samples.append((rpe, island))
            seen += 1
        if not samples:
            return None
        return fit_a6_rpe_norm_stats(samples)
    rpes: list[np.ndarray] = []
    seen = 0
    for net in split.networks:
        if seen >= max_networks:
            break
        y = net.ybus.cpu().numpy().astype(np.complex128)
        types = net.types.cpu().numpy().astype(np.int64)
        rpes.append(compute_spectral_rpe(y, variant=variant, alpha=alpha, types=types))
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
        rpe_variant: str | None = None,
        rpe_alpha: float | None = None,
        dtype: torch.dtype = torch.float32,
        edge_raw_dim: int = EDGE_RAW_DIM_BASELINE,
        complete_edges: bool = False,
    ) -> None:
        self.split = split
        self.device = device
        self.rpe_norm = rpe_norm
        self.rpe_variant = normalize_rpe_variant(
            rpe_variant if rpe_variant is not None else active_rpe_variant()
        )
        self.rpe_alpha = float(rpe_alpha if rpe_alpha is not None else active_rpe_alpha())
        self.dtype = dtype
        self.complete_edges = bool(complete_edges) or int(edge_raw_dim) == EDGE_RAW_DIM_A10
        self.edge_raw_dim = EDGE_RAW_DIM_A10 if self.complete_edges else EDGE_RAW_DIM_BASELINE
        self._static: dict[int, _StaticTopology] = {}
        self._x0: torch.Tensor | None = None
        self._target: torch.Tensor | None = None
        self._cache_tag = str(getattr(split, "_piggn_cache_tag", None) or f"anon_{split.count}")
        print(
            f"[piggn] preparing scenario tensors for {split.count} cases "
            f"({len(split.networks)} topologies) "
            f"[rpe_variant={self.rpe_variant} alpha={self.rpe_alpha:g} "
            f"edge_raw_dim={self.edge_raw_dim}] "
            f"(split/state caches shared across RPE variants; only RPE/edge tensors are variant-specific)…",
            flush=True,
        )
        t0 = time.perf_counter()
        self._materialize_states()
        print(f"[piggn] scenario tensors ready in {time.perf_counter() - t0:.1f}s", flush=True)

    def _materialize_states(self) -> None:
        """Precompute ``x0`` / ``target`` for all scenarios (CPU then device)."""
        split = self.split
        n_sc = int(split.count)
        # Warm every topology once so RPE work is front-loaded with progress.
        for nid, net in enumerate(split.networks):
            if nid not in self._static:
                if nid == 0 or (nid + 1) % 10 == 0 or nid + 1 == len(split.networks):
                    print(
                        f"[piggn]   topology RPE {nid + 1}/{len(split.networks)}",
                        flush=True,
                    )
                self._static[nid] = self._build_static(net)

        states_path = _split_states_cache_path(split, self._cache_tag)
        if states_path.is_file():
            print(
                f"[piggn]   loading cached x0/target (RPE-agnostic) from {states_path.name}",
                flush=True,
            )
            blob = _torch_load(states_path)
            x0_t = blob["x0"]
            tgt_t = blob["target"]
        else:
            types0 = self._static[int(split.network_index[0].item())].types.cpu().numpy()
            n_bus = len(types0)
            x0 = np.zeros((n_sc, n_bus, 4), dtype=np.float32)
            tgt = np.zeros((n_sc, n_bus, 4), dtype=np.float32)
            for i in range(n_sc):
                nid = int(split.network_index[i].item())
                types = self._static[nid].types.cpu().numpy()
                pd = split.demand_p[i].numpy()
                qd = split.demand_q[i].numpy()
                pg = split.supply_p[i].numpy()
                qg_all = split.supply_q[i].numpy()
                qg_spec = np.where(types == TYPE_PQ, qg_all, 0.0)
                vm = split.voltage[i].numpy()
                va = split.angle[i].numpy()
                x0[i] = initialize_physical_state(
                    types, pd, qd, pg, vm, va, qg_spec=qg_spec
                ).astype(np.float32)
                tgt[i, :, 0] = split.power_p[i].numpy()
                tgt[i, :, 1] = split.power_q[i].numpy()
                tgt[i, :, 2] = vm
                tgt[i, :, 3] = va
                if i == 0 or (i + 1) % 1000 == 0 or i + 1 == n_sc:
                    print(f"[piggn]   init states {i + 1}/{n_sc}", flush=True)
            x0_t = torch.tensor(x0, dtype=torch.float32)
            tgt_t = torch.tensor(tgt, dtype=torch.float32)
            torch.save({"x0": x0_t, "target": tgt_t, "tag": self._cache_tag}, states_path)
            print(
                f"[piggn]   cached x0/target (shared by all RPE variants) → {states_path.name}",
                flush=True,
            )

        # Keep scenario tensors on CPU (pin if CUDA) so full-dataset train+val+test
        # does not reserve multi‑GB of GPU just for x0/target staging.
        self._x0 = x0_t.to(dtype=self.dtype)
        self._target = tgt_t.to(dtype=self.dtype)
        if self.device.type == "cuda":
            self._x0 = self._x0.pin_memory()
            self._target = self._target.pin_memory()

    def static_at(self, network_id: int) -> _StaticTopology:
        if network_id not in self._static:
            self._static[network_id] = self._build_static(self.split.networks[network_id])
        return self._static[network_id]

    def _build_static(self, network: Network) -> _StaticTopology:
        """Build G, Y, R from the *same* Network (contingency-consistent)."""
        types_np = network.types.cpu().numpy().astype(np.int64)
        n = int(types_np.shape[0])
        ybus_np = network.ybus.cpu().numpy().astype(np.complex128)
        ybus_fp = _ybus_fingerprint(ybus_np)
        branches = list(network.branches) if network.branches else []

        # --- topology structure (baseline 2-d or A10 6-d; separate caches) ---
        struct_path = _topo_struct_cache_path(ybus_fp, n, edge_raw_dim=self.edge_raw_dim)
        if struct_path.is_file():
            struct = _torch_load(struct_path)
            ei = struct["edge_index"].numpy()
            ea = struct["edge_attr"].numpy()
            island = struct["island_mask"].numpy()
            ground = int(struct["ground_index"])
            types_np = struct["types"].numpy().astype(np.int64)
            if ea.ndim != 2 or ea.shape[-1] != self.edge_raw_dim:
                struct_path.unlink(missing_ok=True)
                island = build_island_mask(ybus_np)
                ground = n
                if self.complete_edges:
                    ei, ea, _meta = build_a10_edges(n, branches, ybus_np)
                else:
                    ei, ea = build_baseline_edges(n, branches, ybus_np)
                torch.save(
                    {
                        "types": torch.tensor(types_np, dtype=torch.long),
                        "edge_index": torch.tensor(ei, dtype=torch.long),
                        "edge_attr": torch.tensor(ea, dtype=torch.float32),
                        "island_mask": torch.tensor(island, dtype=torch.bool),
                        "ground_index": ground,
                        "ybus_fp": ybus_fp,
                        "edge_raw_dim": int(self.edge_raw_dim),
                    },
                    struct_path,
                )
        else:
            island = build_island_mask(ybus_np)
            ground = n
            if self.complete_edges:
                ei, ea, _meta = build_a10_edges(n, branches, ybus_np)
            else:
                ei, ea = build_baseline_edges(n, branches, ybus_np)
            torch.save(
                {
                    "types": torch.tensor(types_np, dtype=torch.long),
                    "edge_index": torch.tensor(ei, dtype=torch.long),
                    "edge_attr": torch.tensor(ea, dtype=torch.float32),
                    "island_mask": torch.tensor(island, dtype=torch.bool),
                    "ground_index": ground,
                    "ybus_fp": ybus_fp,
                    "edge_raw_dim": int(self.edge_raw_dim),
                },
                struct_path,
            )

        # --- spectral RPE (variant-specific; cached per a0/a4/a5/a9a/…) ---
        rpe_path = _rpe_tensor_cache_path(ybus_fp, self.rpe_variant, self.rpe_alpha)
        if rpe_path.is_file():
            rpe_raw = _torch_load(rpe_path)["rpe"].numpy().astype(np.float64)
        else:
            rpe_raw = compute_spectral_rpe(
                ybus_np,
                variant=self.rpe_variant,
                alpha=self.rpe_alpha,
                types=types_np,
            )
            if not np.isfinite(rpe_raw).all():
                raise RuntimeError("non-finite spectral RPE for a topology")
            torch.save(
                {
                    "rpe": torch.tensor(rpe_raw, dtype=torch.float32),
                    "variant": self.rpe_variant,
                    "alpha": self.rpe_alpha,
                    "ybus_fp": ybus_fp,
                },
                rpe_path,
            )
        if not np.isfinite(rpe_raw).all():
            raise RuntimeError("non-finite spectral RPE for a topology")
        rpe = self.rpe_norm.apply(rpe_raw) if self.rpe_norm is not None else rpe_raw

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

    @property
    def spectral_rpe_dim(self) -> int:
        if not self._static:
            return 0
        first = next(iter(self._static.values()))
        return int(first.spectral_rpe.shape[-1])

    def _states_to_device(self, x0: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            x0.to(self.device, non_blocking=True),
            target.to(self.device, non_blocking=True),
        )

    def graph_at(self, index: int) -> PowerFlowGraph:
        nid = int(self.split.network_index[index].item())
        static = self.static_at(nid)
        assert self._x0 is not None and self._target is not None
        x0, target = self._states_to_device(self._x0[index], self._target[index])
        return PowerFlowGraph(
            num_buses=static.num_buses,
            types=static.types,
            x0=x0,
            target=target,
            edge_index=static.edge_index,
            edge_attr=static.edge_attr,
            ybus=static.ybus,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
        )

    def batch_tensors(self, indices: np.ndarray | list[int]) -> tuple[_StaticTopology, torch.Tensor, torch.Tensor]:
        """Stack same-topology scenarios; raises if network ids differ."""
        idx = np.asarray(indices, dtype=np.int64)
        nids = self.split.network_index[idx].cpu().numpy()
        if not np.all(nids == nids[0]):
            raise ValueError("batch_tensors requires a single topology")
        static = self.static_at(int(nids[0]))
        assert self._x0 is not None and self._target is not None
        x0, target = self._states_to_device(self._x0[idx], self._target[idx])
        return static, x0, target

    def iter_same_topo_batches(
        self, order: np.ndarray, batch_size: int
    ) -> Iterator[tuple[_StaticTopology, torch.Tensor, torch.Tensor]]:
        """Yield ``(static, x0, target)`` batches that share one topology."""
        batch_size = max(1, int(batch_size))
        net = self.split.network_index.cpu().numpy()
        # Group shuffled indices by topology, then chunk.
        by_topo: dict[int, list[int]] = {}
        for i in order:
            by_topo.setdefault(int(net[int(i)]), []).append(int(i))
        for nid, idxs in by_topo.items():
            static = self.static_at(nid)
            assert self._x0 is not None and self._target is not None
            for start in range(0, len(idxs), batch_size):
                chunk = idxs[start : start + batch_size]
                x0, target = self._states_to_device(self._x0[chunk], self._target[chunk])
                yield static, x0, target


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


def split_pbl_report(model, cache: GraphTopologyCache, *, eval_batch: int = 64) -> dict[str, float]:
    """Mean / max / p95 PBL — mean matches TPGT; max/p95 pool all bus residuals."""
    from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus

    model.eval()
    scenario_means: list[float] = []
    bus_chunks: list[np.ndarray] = []
    order = np.arange(cache.split.count)
    with torch.no_grad():
        for static, x0, _target in cache.iter_same_topo_batches(order, eval_batch):
            pred = model.forward_batch(
                x0=x0,
                types=static.types,
                edge_attr=static.edge_attr,
                edge_index=static.edge_index,
                spectral_rpe=static.spectral_rpe,
                island_mask=static.island_mask,
                ground_index=static.ground_index,
                num_buses=static.num_buses,
            )
            residual = nodal_power_residual(pred, static.ybus)
            per_bus = pbl_per_bus(residual)
            scenario_means.extend(per_bus.mean(dim=-1).tolist())
            bus_chunks.append(per_bus.reshape(-1).cpu().numpy())
    model.train()
    flat = np.concatenate(bus_chunks) if bus_chunks else np.array([], dtype=np.float64)
    return {
        "pbl_mean": float(np.mean(scenario_means)) if scenario_means else float("nan"),
        "pbl_max": float(flat.max()) if flat.size else float("nan"),
        "pbl_p95": float(np.quantile(flat, 0.95)) if flat.size else float("nan"),
    }