"""Periodic Diagnostic Framework for PI-GNN–GRIT Task 1.1 training.

Runs at epoch 0 (before training), epoch 1, and every 3 epochs thereafter.
Frozen checkpoint; eval mode; never steps the optimizer or mutates weights.
Reports train and valid separately on fixed 256+256 scenario subsets.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK
from piggn_grit_v10.losses import (
    angle_wrap_error,
    power_physics_loss,
    power_physics_pbl,
    supervised_loss_components,
)
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritV10
from piggn_grit_v10.rpe import RPE_DIM, RPE_FEATURE_NAMES, compute_spectral_rpe
from piggn_grit_v10.task11_data import GraphTopologyCache

DIAG_SUBSET_N = 256
DIAG_SEED = 0
MODULE_GROUPS = (
    "enc_pq",
    "enc_pv",
    "enc_slack",
    "enc_ground",
    "enc_edge",
    "enc_pair",
    "layers",
    "dec_pq",
    "dec_pv",
    "dec_slack",
)

# Top-level JSON keys expected by the smoke test / consumers.
SCHEMA_TOP_KEYS = (
    "epoch",
    "protocol",
    "D1",
    "D2",
    "D3",
    "D4",
    "D5",
    "D6",
    "D7",
    "D8",
    "D9",
    "D10",
    "D11",
    "D12",
    "D13",
)


def wants_periodic_diagnostics(*, default: bool = True) -> bool:
    if "--skip-periodic-diagnostics" in sys.argv:
        return False
    if "--periodic-diagnostics" in sys.argv:
        return True
    for key in ("PIGGN_PERIODIC_DIAGNOSTICS", "GENCO_PIGGN_PERIODIC_DIAGNOSTICS"):
        flag = os.environ.get(key, "").strip().lower()
        if flag in ("0", "false", "no", "off"):
            return False
        if flag in ("1", "true", "yes", "on"):
            return True
    return bool(default)


def is_periodic_diag_epoch(epoch: int) -> bool:
    """Epoch 0 (pre-train), 1, then every 3 thereafter (3,6,9,…)."""
    ep = int(epoch)
    if ep == 0 or ep == 1:
        return True
    return ep > 0 and ep % 3 == 0


def fixed_subset_indices(n_total: int, k: int = DIAG_SUBSET_N, *, seed: int = DIAG_SEED) -> np.ndarray:
    """Reproducible fixed subset; same indices every diagnostic call."""
    n_total = int(n_total)
    k = min(int(k), max(n_total, 0))
    if n_total <= 0 or k <= 0:
        return np.zeros(0, dtype=np.int64)
    rng = np.random.RandomState(int(seed))
    return np.sort(rng.choice(n_total, size=k, replace=False).astype(np.int64))


class _SubsetCache:
    """Lightweight view: same GraphTopologyCache + fixed scenario indices."""

    def __init__(self, cache: GraphTopologyCache, indices: np.ndarray) -> None:
        self.cache = cache
        self.indices = np.asarray(indices, dtype=np.int64)
        self.split = cache.split
        self.device = cache.device

    @property
    def count(self) -> int:
        return int(self.indices.size)

    def iter_same_topo_batches(self, order: np.ndarray, batch_size: int):
        # Remap shuffled local order → global indices, then group by topology.
        global_order = self.indices[np.asarray(order, dtype=np.int64)]
        net = self.cache.split.network_index.cpu().numpy()
        by_topo: dict[int, list[int]] = {}
        for gi in global_order:
            by_topo.setdefault(int(net[int(gi)]), []).append(int(gi))
        for nid, idxs in by_topo.items():
            static = self.cache.static_at(nid)
            assert self.cache._x0 is not None and self.cache._target is not None
            for start in range(0, len(idxs), max(1, int(batch_size))):
                chunk = idxs[start : start + int(batch_size)]
                x0, target = self.cache._states_to_device(
                    self.cache._x0[chunk], self.cache._target[chunk]
                )
                yield static, x0, target


def _wrap_cache_for_helpers(subset: _SubsetCache) -> GraphTopologyCache:
    """Monkey-patch a thin adapter that existing helpers can consume.

    Helpers call ``cache.split.count`` and ``cache.iter_same_topo_batches(order, …)``
    with ``order = np.arange(count)``. We temporarily shrink the visible count by
    swapping methods on a shallow wrapper object that reuses the real cache.
    """

    class _Adapter:
        def __init__(self) -> None:
            self._sub = subset
            self.device = subset.device
            self.rpe_norm = subset.cache.rpe_norm
            self.dtype = subset.cache.dtype
            self._x0 = subset.cache._x0
            self._target = subset.cache._target

        @property
        def split(self):
            return _SplitView(subset)

        def static_at(self, network_id: int):
            return subset.cache.static_at(network_id)

        def graph_at(self, index: int):
            # ``index`` is local 0..k-1
            return subset.cache.graph_at(int(subset.indices[int(index)]))

        def batch_tensors(self, indices):
            idx = np.asarray(indices, dtype=np.int64)
            global_idx = subset.indices[idx]
            return subset.cache.batch_tensors(global_idx)

        def iter_same_topo_batches(self, order, batch_size: int):
            return subset.iter_same_topo_batches(np.asarray(order, dtype=np.int64), batch_size)

    return _Adapter()  # type: ignore[return-value]


class _SplitView:
    def __init__(self, subset: _SubsetCache) -> None:
        self._sub = subset
        self.networks = subset.cache.split.networks
        self.name = f"{subset.cache.split.name}_diag{len(subset.indices)}"

    @property
    def count(self) -> int:
        return int(self._sub.indices.size)

    @property
    def network_index(self) -> torch.Tensor:
        return self._sub.cache.split.network_index[self._sub.indices]


def _summarize(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"n": 0.0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"),
                "median": float("nan"), "p5": float("nan"), "p95": float("nan")}
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "p5": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)),
    }


def _finite_flags(t: torch.Tensor) -> dict[str, float]:
    x = t.detach()
    return {
        "n_nan": float(torch.isnan(x).sum()),
        "n_inf": float(torch.isinf(x).sum()),
        "all_finite": bool(torch.isfinite(x).all()),
    }


# ---------------------------------------------------------------------------
# D1–D13
# ---------------------------------------------------------------------------


@torch.no_grad()
def d1_physical_state(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    """GT / x0 / pred PBL; V range; NaN/Inf; known-slot drift."""
    # Lazy import avoids circular import via diagnostics_task11 → train_pfdelta.
    from piggn_grit_v10.diagnostics_task11 import evaluate_pred_pbl_by_type, evaluate_state_pbl

    model.eval()
    gt = evaluate_state_pbl(cache, which="target", eval_batch=eval_batch)
    x0 = evaluate_state_pbl(cache, which="x0", eval_batch=eval_batch)
    pred = evaluate_pred_pbl_by_type(model, cache, eval_batch=eval_batch, top_k=5)
    # Spot-check one batch for V / known-slot consistency.
    order = np.arange(min(cache.split.count, eval_batch))
    static, x0b, tgt = next(cache.iter_same_topo_batches(order, eval_batch))
    out = model.forward_batch(
        x0=x0b,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
    )
    types = static.types
    pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
    known_ok = True
    if pq.any():
        known_ok = known_ok and bool(torch.allclose(out[:, pq, 0], x0b[:, pq, 0], atol=1e-5))
        known_ok = known_ok and bool(torch.allclose(out[:, pq, 1], x0b[:, pq, 1], atol=1e-5))
    if pv.any():
        known_ok = known_ok and bool(torch.allclose(out[:, pv, 0], x0b[:, pv, 0], atol=1e-5))
        known_ok = known_ok and bool(torch.allclose(out[:, pv, 2], x0b[:, pv, 2], atol=1e-5))
    if slack.any():
        known_ok = known_ok and bool(torch.allclose(out[:, slack, 2], x0b[:, slack, 2], atol=1e-5))
        known_ok = known_ok and bool(torch.allclose(out[:, slack, 3], x0b[:, slack, 3], atol=1e-5))
    return {
        "gt_pbl": gt,
        "x0_pbl": x0,
        "pred_pbl": pred["overall"],
        "pred_by_type": pred.get("by_type", {}),
        "V_pred": _summarize(out[:, :, 2].reshape(-1).cpu().numpy()),
        "V_target": _summarize(tgt[:, :, 2].reshape(-1).cpu().numpy()),
        "finite_pred": _finite_flags(out),
        "known_slots_match_x0": known_ok,
    }


def d2_batch_physics(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    eval_batch: int,
    scales: dict[str, float] | None = None,  # noqa: ARG001 — kept for call-site symmetry
) -> dict[str, Any]:
    """Single vs batch isolation; train L_phys vs eval PBL consistency."""
    was_training = model.training
    model.eval()
    order = np.arange(min(cache.split.count, max(eval_batch, 2)))
    static, x0b, _tgt = next(cache.iter_same_topo_batches(order, max(2, min(eval_batch, 8))))
    with torch.no_grad():
        batched = model.forward_batch(
            x0=x0b,
            types=static.types,
            edge_attr=static.edge_attr,
            edge_index=static.edge_index,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
            num_buses=static.num_buses,
        )
        singles = []
        for i in range(int(x0b.shape[0])):
            singles.append(
                model.forward_batch(
                    x0=x0b[i : i + 1],
                    types=static.types,
                    edge_attr=static.edge_attr,
                    edge_index=static.edge_index,
                    spectral_rpe=static.spectral_rpe,
                    island_mask=static.island_mask,
                    ground_index=static.ground_index,
                    num_buses=static.num_buses,
                )
            )
        stacked = torch.cat(singles, dim=0)
        max_diff = float((batched - stacked).abs().max())
    from piggn_grit_v10.diagnostics_task11 import train_eval_physics_consistency

    phys = train_eval_physics_consistency(model, cache, scenario_index=0)
    if was_training:
        model.train()
    return {
        "single_vs_batch_max_abs_diff": max_diff,
        "single_vs_batch_ok": max_diff < 1e-5,
        "physics_consistency": phys,
    }


@torch.no_grad()
def d3_prediction_accuracy(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scales: dict[str, float],
    eval_batch: int,
) -> dict[str, Any]:
    """MAE/RMSE/bias for unknowns on pred and x0; L_sup contributions."""
    from piggn_grit_v10.diagnostics_task11 import supervised_and_raw_errors

    model.eval()
    raw = supervised_and_raw_errors(model, cache, scales=scales, eval_batch=eval_batch)
    # Extended stats: bias + NMSE on pred unknowns.
    buckets: dict[str, list[float]] = {
        "PQ_V": [],
        "PQ_theta": [],
        "PV_Q": [],
        "PV_theta": [],
        "Slack_P": [],
        "Slack_Q": [],
    }
    x0_buckets = {k: [] for k in buckets}
    for static, x0, target in cache.iter_same_topo_batches(np.arange(cache.split.count), eval_batch):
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
        types = static.types
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK

        def _push(dst, key, err):
            dst[key].extend(err.reshape(-1).tolist())

        if pq.any():
            _push(buckets, "PQ_V", (pred[:, pq, 2] - target[:, pq, 2]).cpu().numpy())
            _push(buckets, "PQ_theta", angle_wrap_error(pred[:, pq, 3], target[:, pq, 3]).cpu().numpy())
            _push(x0_buckets, "PQ_V", (x0[:, pq, 2] - target[:, pq, 2]).cpu().numpy())
            _push(x0_buckets, "PQ_theta", angle_wrap_error(x0[:, pq, 3], target[:, pq, 3]).cpu().numpy())
        if pv.any():
            _push(buckets, "PV_Q", (pred[:, pv, 1] - target[:, pv, 1]).cpu().numpy())
            _push(buckets, "PV_theta", angle_wrap_error(pred[:, pv, 3], target[:, pv, 3]).cpu().numpy())
            _push(x0_buckets, "PV_Q", (x0[:, pv, 1] - target[:, pv, 1]).cpu().numpy())
            _push(x0_buckets, "PV_theta", angle_wrap_error(x0[:, pv, 3], target[:, pv, 3]).cpu().numpy())
        if slack.any():
            _push(buckets, "Slack_P", (pred[:, slack, 0] - target[:, slack, 0]).cpu().numpy())
            _push(buckets, "Slack_Q", (pred[:, slack, 1] - target[:, slack, 1]).cpu().numpy())
            _push(x0_buckets, "Slack_P", (x0[:, slack, 0] - target[:, slack, 0]).cpu().numpy())
            _push(x0_buckets, "Slack_Q", (x0[:, slack, 1] - target[:, slack, 1]).cpu().numpy())

    def _err_report(src: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for k, vals in src.items():
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size == 0:
                out[k] = {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "nmse": float("nan")}
                continue
            mse = float((arr**2).mean())
            var = float(np.var(arr - arr.mean())) if arr.size > 1 else float("nan")
            out[k] = {
                "mae": float(np.abs(arr).mean()),
                "rmse": float(np.sqrt(mse)),
                "bias": float(arr.mean()),
                "max_abs": float(np.abs(arr).max()),
                "nmse": float(mse / (var + 1e-12)) if np.isfinite(var) else float("nan"),
                "n": int(arr.size),
            }
        return out

    return {
        "supervised": raw,
        "pred_errors": _err_report(buckets),
        "x0_errors": _err_report(x0_buckets),
        "scales": dict(scales),
    }


@torch.no_grad()
def d4_op_responsiveness(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    from piggn_grit_v10.diag_physics_grads import variability_diagnostic

    return variability_diagnostic(model, cache, eval_batch=eval_batch, max_scenarios=cache.split.count)


def d5_grad_interaction(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    lambda_physics: float,
    scales: dict[str, float],
    eval_batch: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """g_sup / g_phys norms, cosine, λ-ratio; module groups; param norms."""
    from piggn_grit_v10.diagnostics_task11 import gradient_diagnostics

    was_training = model.training
    report = gradient_diagnostics(
        model,
        cache,
        lambda_physics=lambda_physics,
        scales=scales,
        batch_size=min(eval_batch, max(cache.split.count, 1)),
        micro_batch=min(8, eval_batch),
        seed=DIAG_SEED,
    )
    # Module-group grad norms on one supervised+phys forward.
    model.train()
    model.zero_grad(set_to_none=True)
    order = np.arange(min(cache.split.count, max(4, eval_batch // 4)))
    static, x0, target = next(cache.iter_same_topo_batches(order, min(8, max(order.size, 1))))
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
    parts = supervised_loss_components(pred, target, static.types, scales)
    loss = parts["sup"] + float(lambda_physics) * power_physics_loss(pred, static.ybus)
    loss.backward()
    by_module: dict[str, float] = {}
    for name in MODULE_GROUPS:
        mod = getattr(model, name, None)
        if mod is None:
            continue
        total = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().norm() ** 2)
        by_module[name] = float(np.sqrt(total))
    param_norm = float(
        torch.sqrt(sum(p.detach().norm() ** 2 for p in model.parameters() if p.requires_grad))
    )
    update_norm = float("nan")
    if optimizer is not None:
        # Hypothetical AdamW step size proxy without stepping: lr * ||grad|| (rough).
        lr = float(optimizer.param_groups[0].get("lr", float("nan")))
        gnorm = float(
            torch.sqrt(
                sum(
                    (p.grad.detach().norm() ** 2)
                    for p in model.parameters()
                    if p.grad is not None
                )
            )
        )
        update_norm = lr * gnorm if np.isfinite(lr) else float("nan")
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    else:
        model.eval()
    return {
        "gradient_diagnostics": report,
        "grad_norm_by_module": by_module,
        "param_norm": param_norm,
        "update_norm_proxy": update_norm,
    }


def d6_layerwise_grads(model: PiGnnGritV10, cache: GraphTopologyCache, *, scales: dict[str, float], eval_batch: int) -> dict[str, Any]:
    """Per-listed-module grad presence: unused (never used) vs disconnected (zero grad this batch)."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    order = np.arange(min(cache.split.count, max(4, 1)))
    static, x0, target = next(cache.iter_same_topo_batches(order, min(4, max(order.size, 1))))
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
    loss = supervised_loss_components(pred, target, static.types, scales)["sup"]
    loss.backward()
    rows = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            status = "frozen"
            gnorm = 0.0
        elif p.grad is None:
            status = "unused_or_disconnected"
            gnorm = 0.0
        else:
            gnorm = float(p.grad.detach().norm())
            status = "active" if gnorm > 0 else "zero_grad_this_batch"
        rows.append({"name": name, "status": status, "grad_norm": gnorm, "numel": int(p.numel())})
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    else:
        model.eval()
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"param_rows": rows, "status_counts": counts}


@torch.no_grad()
def d7_op_info_propagation(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    """Intermediates across composite layers for two OPs on the same topology + load perturbation."""
    model.eval()
    # Find a topology with >=2 scenarios.
    net = cache.split.network_index.cpu().numpy()
    counts = {}
    for i, nid in enumerate(net[: cache.split.count]):
        counts[int(nid)] = counts.get(int(nid), 0) + 1
    nid = max(counts, key=counts.get) if counts else 0
    idxs = [i for i in range(cache.split.count) if int(net[i]) == nid][: max(2, min(4, eval_batch))]
    if len(idxs) < 2:
        return {"skipped": True, "reason": "need >=2 scenarios on one topology"}
    static, x0, _tgt = cache.batch_tensors(np.asarray(idxs[:2], dtype=np.int64))
    pred, extras = model.forward_batch(
        x0=x0,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
        return_intermediates=True,
    )
    # Load perturbation: scale P/Q injections on x0 slightly for OP0.
    x0_pert = x0.clone()
    x0_pert[0, :, 0] = x0_pert[0, :, 0] * 1.01
    x0_pert[0, :, 1] = x0_pert[0, :, 1] * 1.01
    pred_p, extras_p = model.forward_batch(
        x0=x0_pert,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
        return_intermediates=True,
    )
    layer_delta = []
    for i, (a, b) in enumerate(zip(extras.get("layers", []), extras_p.get("layers", []))):
        layer_delta.append(
            {
                "layer": i,
                "h_phys_norm_base": a.get("h_phys_norm"),
                "h_phys_norm_pert": b.get("h_phys_norm"),
                "abs_h_norm_delta": abs(float(b.get("h_phys_norm", 0)) - float(a.get("h_phys_norm", 0))),
                "o_norm_base": a.get("o_norm"),
                "o_norm_pert": b.get("o_norm"),
            }
        )
    return {
        "skipped": False,
        "n_ops": 2,
        "pred_op_diff": float((pred[0] - pred[1]).abs().mean()),
        "pred_pert_diff": float((pred_p[0] - pred[0]).abs().mean()),
        "layer_norms": extras.get("layers", []),
        "layer_perturbation": layer_delta,
    }


@torch.no_grad()
def d8_attention(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    model.eval()
    order = np.arange(min(cache.split.count, 1))
    static, x0, _ = next(cache.iter_same_topo_batches(order, 1))
    _pred, extras = model.forward_batch(
        x0=x0[:1],
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
        return_intermediates=True,
    )
    rows = []
    for i, layer in enumerate(extras.get("layers", [])):
        attn = layer.get("attention") or {}
        rows.append({"layer": i, **attn})
    return {"layers": rows}


@torch.no_grad()
def d9_rpe_pair(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    model.eval()
    order = np.arange(min(cache.split.count, 2))
    static, x0, _ = next(cache.iter_same_topo_batches(order, min(2, max(order.size, 1))))
    rpe = static.spectral_rpe
    ch_stats = []
    for c, name in enumerate(RPE_FEATURE_NAMES):
        plane = rpe[..., c]
        ch_stats.append({"name": name, "channel": c, **_summarize(plane.detach().cpu().numpy().ravel())})
    # Independent Ybus recompute check (first network).
    ybus_np = static.ybus.detach().cpu().numpy().astype(np.complex128)
    rpe_indep = compute_spectral_rpe(ybus_np)
    # Compare shapes / finite; if cache applied rpe_norm, magnitudes differ — report correlation per channel.
    corr = []
    for c in range(RPE_DIM):
        a = rpe[..., c].detach().cpu().numpy().ravel()
        b = rpe_indep[..., c].ravel()
        if a.std() < 1e-12 or b.std() < 1e-12:
            corr.append(float("nan"))
        else:
            corr.append(float(np.corrcoef(a, b)[0, 1]))
    _pred, extras = model.forward_batch(
        x0=x0[:1],
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
        return_intermediates=True,
    )
    layer_pair = []
    for i, layer in enumerate(extras.get("layers", [])):
        attn = layer.get("attention") or {}
        layer_pair.append(
            {
                "layer": i,
                "p_dyn_in_norm": layer.get("p_dyn_in_norm"),
                "p_dyn_out_norm": layer.get("p_dyn_out_norm"),
                "r_fixed_norm": attn.get("r_fixed_norm"),
                "delta_p_norm": attn.get("delta_p_norm"),
                "p_over_r_ratio": (
                    float(attn["p_dyn_norm"]) / (float(attn["r_fixed_norm"]) + 1e-12)
                    if attn.get("r_fixed_norm") is not None
                    else float("nan")
                ),
            }
        )
    pred_ops = model.forward_batch(
        x0=x0,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
    )
    op_diff = (
        float((pred_ops[0] - pred_ops[1]).abs().mean())
        if int(x0.shape[0]) > 1
        else float("nan")
    )
    return {
        "channel_stats": ch_stats,
        "ybus_recompute_channel_corr": corr,
        "r_fixed_norm": extras.get("r_fixed_norm"),
        "layer_pair_dominance": layer_pair,
        "n_ops": int(x0.shape[0]),
        "pred_op_mean_abs_diff": op_diff,
    }


@torch.no_grad()
def d10_residual_layernorm(model: PiGnnGritV10, cache: GraphTopologyCache) -> dict[str, Any]:
    model.eval()
    order = np.arange(min(cache.split.count, 1))
    static, x0, _ = next(cache.iter_same_topo_batches(order, 1))
    _pred, extras = model.forward_batch(
        x0=x0[:1],
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
        return_intermediates=True,
    )
    rows = []
    for i, layer in enumerate(extras.get("layers", [])):
        pre = float(layer.get("pre_norm_norm", float("nan")))
        post = float(layer.get("h_phys_norm", float("nan")))
        o = float(layer.get("o_norm", float("nan")))
        rows.append(
            {
                "layer": i,
                "pre_norm_norm": pre,
                "post_norm_norm": post,
                "residual_o_norm": o,
                "o_over_pre": o / (pre + 1e-12),
            }
        )
    return {"layers": rows}


@torch.no_grad()
def d11_residual_distribution(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    from piggn_grit_v10.diagnostics_task11 import evaluate_pred_pbl_by_type

    model.eval()
    pred_rep = evaluate_pred_pbl_by_type(model, cache, eval_batch=eval_batch, top_k=15)
    dP_all: list[float] = []
    dQ_all: list[float] = []
    mse_share = []
    for static, x0, _ in cache.iter_same_topo_batches(np.arange(cache.split.count), eval_batch):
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
        res = nodal_power_residual(pred, static.ybus)
        dP_all.extend(res[..., 0].reshape(-1).cpu().tolist())
        dQ_all.extend(res[..., 1].reshape(-1).cpu().tolist())
        per = pbl_per_bus(res).reshape(-1).cpu().numpy()
        total = float(per.sum()) + 1e-12
        mse_share.append(float((per**2).sum() / (total**2)))
    return {
        "pbl": pred_rep["overall"],
        "by_type": pred_rep.get("by_type", {}),
        "worst_buses": pred_rep.get("worst_buses", []),
        "dP": _summarize(np.asarray(dP_all, dtype=np.float64)),
        "dQ": _summarize(np.asarray(dQ_all, dtype=np.float64)),
        "mse_concentration_mean": float(np.mean(mse_share)) if mse_share else float("nan"),
    }


@torch.no_grad()
def d12_baselines(
    model: PiGnnGritV10,
    train_cache: GraphTopologyCache,
    eval_cache: GraphTopologyCache,
    *,
    eval_batch: int,
) -> dict[str, Any]:
    """x0, per-bus mean, mean-correction; train-fit only."""
    from piggn_grit_v10.diag_extended import mean_correction_baseline
    from piggn_grit_v10.diagnostics_task11 import evaluate_pred_pbl_by_type, evaluate_state_pbl

    model.eval()
    x0_pbl = evaluate_state_pbl(eval_cache, which="x0", eval_batch=eval_batch)
    # Per-bus mean of train targets, evaluated as constant prediction on eval (same topo when possible).
    mean_corr = mean_correction_baseline(train_cache, eval_cache, eval_batch=eval_batch)
    # Fixed-topo linear regression baseline (train-fit unknowns → target) on dominant train topo.
    lin = _linear_topo_baseline(train_cache, eval_cache)
    pred = evaluate_pred_pbl_by_type(model, eval_cache, eval_batch=eval_batch, top_k=3)
    return {
        "x0_pbl": x0_pbl,
        "pred_pbl": pred["overall"],
        "mean_correction": mean_corr,
        "linear_topo": lin,
    }


def _linear_topo_baseline(train_cache: GraphTopologyCache, eval_cache: GraphTopologyCache) -> dict[str, Any]:
    """Per-bus least-squares from x0 unknowns → target on one train topology; eval same topo if present."""
    net = train_cache.split.network_index.cpu().numpy()
    counts: dict[int, int] = {}
    for i in range(train_cache.split.count):
        counts[int(net[i])] = counts.get(int(net[i]), 0) + 1
    if not counts:
        return {"skipped": True}
    nid = max(counts, key=counts.get)
    tr_idx = [i for i in range(train_cache.split.count) if int(net[i]) == nid]
    if len(tr_idx) < 4:
        return {"skipped": True, "reason": "too few train scenarios on dominant topo"}
    static, x0, tgt = train_cache.batch_tensors(np.asarray(tr_idx, dtype=np.int64))
    types = static.types
    # Fit independent linear maps per unknown slot column using flattened buses of that type.
    preds_eval = []
    # Use eval scenarios on same network id if available.
    enet = eval_cache.split.network_index.cpu().numpy()
    ev_idx = [i for i in range(eval_cache.split.count) if int(enet[i]) == nid]
    if not ev_idx:
        return {"skipped": True, "reason": "dominant train topo absent from eval subset"}
    estatic, ex0, etgt = eval_cache.batch_tensors(np.asarray(ev_idx, dtype=np.int64))
    out = ex0.clone()
    for tcode, cols in (
        (TYPE_PQ, (2, 3)),
        (TYPE_PV, (1, 3)),
        (TYPE_SLACK, (0, 1)),
    ):
        mask = types == tcode
        if not mask.any():
            continue
        for col in cols:
            # X: (M, n_type) from x0; Y from target — fit per-bus affine y = a*x + b
            X = x0[:, mask, col].detach().cpu().numpy()
            Y = tgt[:, mask, col].detach().cpu().numpy()
            Xe = ex0[:, mask, col].detach().cpu().numpy()
            a = np.zeros(X.shape[1], dtype=np.float64)
            b = np.zeros(X.shape[1], dtype=np.float64)
            for j in range(X.shape[1]):
                xj, yj = X[:, j], Y[:, j]
                var = float(np.var(xj))
                if var < 1e-12:
                    a[j] = 0.0
                    b[j] = float(np.mean(yj))
                else:
                    a[j] = float(np.cov(xj, yj, ddof=0)[0, 1] / var)
                    b[j] = float(np.mean(yj) - a[j] * np.mean(xj))
            Ye = a.reshape(1, -1) * Xe + b.reshape(1, -1)
            out[:, mask, col] = torch.tensor(Ye, dtype=out.dtype, device=out.device)
    res = nodal_power_residual(out, estatic.ybus)
    per = pbl_per_bus(res)
    return {
        "skipped": False,
        "n_train": len(tr_idx),
        "n_eval": len(ev_idx),
        "pbl_mean": float(per.mean()),
        "pbl_max": float(per.max()),
        "L_phys_mse": float(power_physics_loss(out, estatic.ybus)),
    }


@torch.no_grad()
def d13_oracle_residual(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    """Replace predicted unknown groups with GT; measure ΔPBL / Δphys MSE."""
    model.eval()
    groups = {
        "all_pred": None,
        "oracle_PQ": "PQ",
        "oracle_PV": "PV",
        "oracle_Slack": "Slack",
        "oracle_all_unknowns": "ALL",
    }
    results = {}
    for name, which in groups.items():
        pbls = []
        phys = []
        for static, x0, target in cache.iter_same_topo_batches(np.arange(cache.split.count), eval_batch):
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
            state = pred.clone()
            types = static.types
            if which == "PQ" or which == "ALL":
                m = types == TYPE_PQ
                if m.any():
                    state[:, m, 2] = target[:, m, 2]
                    state[:, m, 3] = target[:, m, 3]
            if which == "PV" or which == "ALL":
                m = types == TYPE_PV
                if m.any():
                    state[:, m, 1] = target[:, m, 1]
                    state[:, m, 3] = target[:, m, 3]
            if which == "Slack" or which == "ALL":
                m = types == TYPE_SLACK
                if m.any():
                    state[:, m, 0] = target[:, m, 0]
                    state[:, m, 1] = target[:, m, 1]
            per = pbl_per_bus(nodal_power_residual(state, static.ybus))
            pbls.extend(per.mean(dim=-1).tolist())
            phys.append(float(power_physics_loss(state, static.ybus)))
        results[name] = {
            "pbl_mean": float(np.mean(pbls)) if pbls else float("nan"),
            "L_phys_mse": float(np.mean(phys)) if phys else float("nan"),
        }
    base = results["all_pred"]["pbl_mean"]
    for name, row in results.items():
        row["delta_pbl_vs_pred"] = float(row["pbl_mean"] - base) if np.isfinite(base) else float("nan")
        row["delta_phys_vs_pred"] = float(
            row["L_phys_mse"] - results["all_pred"]["L_phys_mse"]
        ) if np.isfinite(results["all_pred"]["L_phys_mse"]) else float("nan")
    return results


# ---------------------------------------------------------------------------
# Orchestration / IO
# ---------------------------------------------------------------------------


def _append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _write_convergence_plots(history_rows: list[dict[str, Any]], out_dir: Path) -> None:
    if len(history_rows) < 1:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    epochs = [r["epoch"] for r in history_rows]
    series = [
        ("train_pred_pbl", "Train pred PBL"),
        ("valid_pred_pbl", "Valid pred PBL"),
        ("train_x0_pbl", "Train x0 PBL"),
        ("valid_x0_pbl", "Valid x0 PBL"),
        ("grad_cosine", "grad cosine(sup,phys)"),
        ("grad_ratio_phys_over_sup", "||g_phys||/||g_sup||"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for ax, (key, title) in zip(axes, series):
        vals = [r.get(key, float("nan")) for r in history_rows]
        ax.plot(epochs, vals, marker="o")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "convergence_major_quantities.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_periodic_diagnostics(
    *,
    model: PiGnnGritV10,
    train_cache: GraphTopologyCache,
    val_cache: GraphTopologyCache,
    epoch: int,
    out_dir: Path,
    scales: dict[str, float],
    lambda_physics: float = 1.0,
    eval_batch: int = 32,
    optimizer: torch.optim.Optimizer | None = None,
    subset_n: int = DIAG_SUBSET_N,
    subset_seed: int = DIAG_SEED,
) -> dict[str, Any]:
    """Run D1–D13 on fixed subsets; write JSON/CSVs/plots. Does not step optimizer."""
    was_training = model.training
    # Snapshot params to prove no mutation.
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)

    train_idx = fixed_subset_indices(train_cache.split.count, subset_n, seed=subset_seed)
    val_idx = fixed_subset_indices(val_cache.split.count, subset_n, seed=subset_seed + 1)
    train_sub = _wrap_cache_for_helpers(_SubsetCache(train_cache, train_idx))
    val_sub = _wrap_cache_for_helpers(_SubsetCache(val_cache, val_idx))

    diag_dir = Path(out_dir) / "periodic_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[piggn] periodic diagnostics epoch {epoch}: "
        f"train_subset={len(train_idx)} valid_subset={len(val_idx)} → {diag_dir}",
        flush=True,
    )

    report: dict[str, Any] = {
        "epoch": int(epoch),
        "protocol": {
            "subset_n": int(subset_n),
            "subset_seed": int(subset_seed),
            "n_train": int(len(train_idx)),
            "n_valid": int(len(val_idx)),
            "train_indices_head": train_idx[:8].tolist(),
            "valid_indices_head": val_idx[:8].tolist(),
            "lambda_physics": float(lambda_physics),
            "eval_batch": int(eval_batch),
            "full_precision": True,
        },
    }

    def _both(fn, **kwargs):
        return {
            "train": fn(model, train_sub, **kwargs),
            "valid": fn(model, val_sub, **kwargs),
        }

    try:
        report["D1"] = _both(d1_physical_state, eval_batch=eval_batch)
        report["D2"] = _both(d2_batch_physics, scales=scales, eval_batch=eval_batch)
        report["D3"] = _both(d3_prediction_accuracy, scales=scales, eval_batch=eval_batch)
        report["D4"] = _both(d4_op_responsiveness, eval_batch=eval_batch)
        report["D5"] = {
            "train": d5_grad_interaction(
                model, train_sub, lambda_physics=lambda_physics, scales=scales,
                eval_batch=eval_batch, optimizer=optimizer,
            ),
            "valid": d5_grad_interaction(
                model, val_sub, lambda_physics=lambda_physics, scales=scales,
                eval_batch=eval_batch, optimizer=optimizer,
            ),
        }
        report["D6"] = _both(d6_layerwise_grads, scales=scales, eval_batch=eval_batch)
        report["D7"] = _both(d7_op_info_propagation, eval_batch=eval_batch)
        report["D8"] = _both(d8_attention, eval_batch=eval_batch)
        report["D9"] = _both(d9_rpe_pair, eval_batch=eval_batch)
        report["D10"] = _both(d10_residual_layernorm)
        report["D11"] = _both(d11_residual_distribution, eval_batch=eval_batch)
        report["D12"] = {
            "valid": d12_baselines(model, train_sub, val_sub, eval_batch=eval_batch),
            "train": d12_baselines(model, train_sub, train_sub, eval_batch=eval_batch),
        }
        report["D13"] = _both(d13_oracle_residual, eval_batch=eval_batch)
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[piggn] periodic diagnostics error at epoch {epoch}: {exc}", flush=True)

    # Integrity: weights unchanged.
    with torch.no_grad():
        max_delta = 0.0
        for k, v in model.state_dict().items():
            max_delta = max(max_delta, float((v - snap[k]).abs().max()))
    report["weights_unchanged"] = max_delta < 1e-12
    report["weight_max_abs_delta"] = max_delta
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    else:
        model.eval()

    # Persist JSON
    json_path = diag_dir / f"diagnostics_epoch_{int(epoch):03d}.json"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # Cumulative history + specialty CSVs
    hist_row = {
        "epoch": int(epoch),
        "train_pred_pbl": _safe_get(report, ["D1", "train", "pred_pbl", "pbl_mean"]),
        "valid_pred_pbl": _safe_get(report, ["D1", "valid", "pred_pbl", "pbl_mean"]),
        "train_x0_pbl": _safe_get(report, ["D1", "train", "x0_pbl", "pbl_mean"]),
        "valid_x0_pbl": _safe_get(report, ["D1", "valid", "x0_pbl", "pbl_mean"]),
        "grad_cosine": _safe_get(
            report, ["D5", "train", "gradient_diagnostics", "grad_cosine_sup_vs_phys"]
        ),
        "grad_ratio_phys_over_sup": _safe_get(
            report, ["D5", "train", "gradient_diagnostics", "grad_norms", "ratio_phys_over_sup"]
        ),
        "weights_unchanged": report.get("weights_unchanged"),
    }

    hist_fields = list(hist_row.keys())
    _append_csv(diag_dir / "diagnostics_history.csv", hist_fields, hist_row)

    # gradients_by_module.csv
    for split_name in ("train", "valid"):
        mods = (((report.get("D5") or {}).get(split_name) or {}).get("grad_norm_by_module")) or {}
        for mod, gnorm in mods.items():
            _append_csv(
                diag_dir / "gradients_by_module.csv",
                ["epoch", "split", "module", "grad_norm"],
                {"epoch": int(epoch), "split": split_name, "module": mod, "grad_norm": gnorm},
            )

    # prediction_accuracy_by_variable.csv
    for split_name in ("train", "valid"):
        errs = (((report.get("D3") or {}).get(split_name) or {}).get("pred_errors")) or {}
        for var, stats in errs.items():
            _append_csv(
                diag_dir / "prediction_accuracy_by_variable.csv",
                ["epoch", "split", "variable", "mae", "rmse", "bias", "nmse"],
                {
                    "epoch": int(epoch),
                    "split": split_name,
                    "variable": var,
                    "mae": stats.get("mae"),
                    "rmse": stats.get("rmse"),
                    "bias": stats.get("bias"),
                    "nmse": stats.get("nmse"),
                },
            )

    # pbl_by_bus.csv (worst buses from D11 valid)
    for split_name in ("train", "valid"):
        worst = (((report.get("D11") or {}).get(split_name) or {}).get("worst_buses")) or []
        for row in worst:
            _append_csv(
                diag_dir / "pbl_by_bus.csv",
                ["epoch", "split", "bus", "type", "pbl", "dP", "dQ"],
                {"epoch": int(epoch), "split": split_name, **row},
            )

    # attention_statistics.csv
    for split_name in ("train", "valid"):
        for row in (((report.get("D8") or {}).get(split_name) or {}).get("layers")) or []:
            _append_csv(
                diag_dir / "attention_statistics.csv",
                ["epoch", "split", "layer", "alpha_mean", "alpha_max", "entropy_mean", "row_sum_mean"],
                {
                    "epoch": int(epoch),
                    "split": split_name,
                    "layer": row.get("layer"),
                    "alpha_mean": row.get("alpha_mean"),
                    "alpha_max": row.get("alpha_max"),
                    "entropy_mean": row.get("entropy_mean"),
                    "row_sum_mean": row.get("row_sum_mean"),
                },
            )

    # representation_statistics.csv (D7/D10 norms)
    for split_name in ("train", "valid"):
        for row in (((report.get("D10") or {}).get(split_name) or {}).get("layers")) or []:
            _append_csv(
                diag_dir / "representation_statistics.csv",
                ["epoch", "split", "layer", "pre_norm_norm", "post_norm_norm", "residual_o_norm", "o_over_pre"],
                {"epoch": int(epoch), "split": split_name, **row},
            )

    # oracle_residual_analysis.csv
    for split_name in ("train", "valid"):
        oracle = (report.get("D13") or {}).get(split_name) or {}
        for name, stats in oracle.items():
            if not isinstance(stats, dict):
                continue
            _append_csv(
                diag_dir / "oracle_residual_analysis.csv",
                ["epoch", "split", "ablation", "pbl_mean", "L_phys_mse", "delta_pbl_vs_pred", "delta_phys_vs_pred"],
                {
                    "epoch": int(epoch),
                    "split": split_name,
                    "ablation": name,
                    "pbl_mean": stats.get("pbl_mean"),
                    "L_phys_mse": stats.get("L_phys_mse"),
                    "delta_pbl_vs_pred": stats.get("delta_pbl_vs_pred"),
                    "delta_phys_vs_pred": stats.get("delta_phys_vs_pred"),
                },
            )

    # Convergence plots from cumulative history
    hist_path = diag_dir / "diagnostics_history.csv"
    history_rows: list[dict[str, Any]] = []
    if hist_path.is_file():
        with hist_path.open(encoding="utf-8", newline="") as handle:
            history_rows = list(csv.DictReader(handle))
            for r in history_rows:
                for k, v in list(r.items()):
                    if k == "epoch":
                        r[k] = int(float(v))
                    else:
                        try:
                            r[k] = float(v) if v not in ("", "None", "True", "False") else v
                        except ValueError:
                            pass
                if r.get("weights_unchanged") in ("True", "true", True):
                    r["weights_unchanged"] = True
    _write_convergence_plots(history_rows, diag_dir)
    print(f"[piggn] wrote {json_path.name} (+ CSVs/plots) weights_unchanged={report['weights_unchanged']}", flush=True)
    return report


def _safe_get(payload: dict, path: list[str]) -> Any:
    cur: Any = payload
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur
