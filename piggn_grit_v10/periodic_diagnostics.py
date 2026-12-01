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
from piggn_grit_v10.rpe import (
    RPE_DIM,
    RPE_FEATURE_NAMES,
    active_rpe_feature_names,
    channel_stats_report,
    compute_spectral_rpe,
    spectral_energy_diagnostics,
)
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


def _apply_oracle_unknowns(state: torch.Tensor, target: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
    """x0/pred known slots + ground-truth unknowns (oracle decode)."""
    out = state.clone()
    pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
    if pq.any():
        out[:, pq, 2] = target[:, pq, 2]
        out[:, pq, 3] = target[:, pq, 3]
    if pv.any():
        out[:, pv, 1] = target[:, pv, 1]
        out[:, pv, 3] = target[:, pv, 3]
    if slack.any():
        out[:, slack, 0] = target[:, slack, 0]
        out[:, slack, 1] = target[:, slack, 1]
    return out


def _known_slot_max_abs(a: torch.Tensor, b: torch.Tensor, types: torch.Tensor) -> float:
    """Max |a-b| on specified (known) slots only."""
    diffs: list[torch.Tensor] = []
    pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
    if pq.any():
        diffs.append((a[:, pq, 0] - b[:, pq, 0]).abs())
        diffs.append((a[:, pq, 1] - b[:, pq, 1]).abs())
    if pv.any():
        diffs.append((a[:, pv, 0] - b[:, pv, 0]).abs())
        diffs.append((a[:, pv, 2] - b[:, pv, 2]).abs())
    if slack.any():
        diffs.append((a[:, slack, 2] - b[:, slack, 2]).abs())
        diffs.append((a[:, slack, 3] - b[:, slack, 3]).abs())
    if not diffs:
        return float("nan")
    return float(torch.cat([d.reshape(-1) for d in diffs]).max())


@torch.no_grad()
def d1_physical_state(model: PiGnnGritV10, cache: GraphTopologyCache, *, eval_batch: int) -> dict[str, Any]:
    """GT / x0 / pred / oracle-decoded PBL; V range; NaN/Inf; known-slot drift."""
    # Lazy import avoids circular import via diagnostics_task11 → train_pfdelta.
    from piggn_grit_v10.diagnostics_task11 import evaluate_pred_pbl_by_type, evaluate_state_pbl

    model.eval()
    gt = evaluate_state_pbl(cache, which="target", eval_batch=eval_batch)
    x0 = evaluate_state_pbl(cache, which="x0", eval_batch=eval_batch)
    pred = evaluate_pred_pbl_by_type(model, cache, eval_batch=eval_batch, top_k=5)

    oracle_means: list[float] = []
    oracle_bus: list[np.ndarray] = []
    max_known_x0_vs_gt = 0.0
    max_known_pred_vs_x0 = 0.0
    known_ok = True
    v_pred_chunks: list[np.ndarray] = []
    v_tgt_chunks: list[np.ndarray] = []
    finite = {"n_nan": 0.0, "n_inf": 0.0, "all_finite": True}

    for static, x0b, tgt in cache.iter_same_topo_batches(np.arange(cache.split.count), eval_batch):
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
        oracle = _apply_oracle_unknowns(x0b, tgt, static.types)
        per = pbl_per_bus(nodal_power_residual(oracle, static.ybus))
        oracle_means.extend(per.mean(dim=-1).tolist())
        oracle_bus.append(per.reshape(-1).cpu().numpy())
        max_known_x0_vs_gt = max(max_known_x0_vs_gt, _known_slot_max_abs(x0b, tgt, static.types))
        max_known_pred_vs_x0 = max(max_known_pred_vs_x0, _known_slot_max_abs(out, x0b, static.types))
        types = static.types
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
        if pq.any():
            known_ok = known_ok and bool(torch.allclose(out[:, pq, 0], x0b[:, pq, 0], atol=1e-5))
            known_ok = known_ok and bool(torch.allclose(out[:, pq, 1], x0b[:, pq, 1], atol=1e-5))
        if pv.any():
            known_ok = known_ok and bool(torch.allclose(out[:, pv, 0], x0b[:, pv, 0], atol=1e-5))
            known_ok = known_ok and bool(torch.allclose(out[:, pv, 2], x0b[:, pv, 2], atol=1e-5))
        if slack.any():
            known_ok = known_ok and bool(torch.allclose(out[:, slack, 2], x0b[:, slack, 2], atol=1e-5))
            known_ok = known_ok and bool(torch.allclose(out[:, slack, 3], x0b[:, slack, 3], atol=1e-5))
        v_pred_chunks.append(out[:, :, 2].reshape(-1).cpu().numpy())
        v_tgt_chunks.append(tgt[:, :, 2].reshape(-1).cpu().numpy())
        flags = _finite_flags(out)
        finite["n_nan"] += flags["n_nan"]
        finite["n_inf"] += flags["n_inf"]
        finite["all_finite"] = bool(finite["all_finite"] and flags["all_finite"])

    flat_or = np.concatenate(oracle_bus) if oracle_bus else np.array([], dtype=np.float64)
    oracle_pbl = {
        "pbl_mean": float(np.mean(oracle_means)) if oracle_means else float("nan"),
        "pbl_max": float(flat_or.max()) if flat_or.size else float("nan"),
        "pbl_p95": float(np.quantile(flat_or, 0.95)) if flat_or.size else float("nan"),
        "n_scenarios": float(len(oracle_means)),
    }
    return {
        "gt_pbl": gt,
        "x0_pbl": x0,
        "pred_pbl": pred["overall"],
        "oracle_decoded_pbl": oracle_pbl,
        "pred_by_type": pred.get("by_type", {}),
        "V_pred": _summarize(np.concatenate(v_pred_chunks) if v_pred_chunks else np.array([])),
        "V_target": _summarize(np.concatenate(v_tgt_chunks) if v_tgt_chunks else np.array([])),
        "finite_pred": finite,
        "known_slots_match_x0": known_ok,
        "max_abs_known_x0_vs_gt": float(max_known_x0_vs_gt),
        "max_abs_known_pred_vs_x0": float(max_known_pred_vs_x0),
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
        abs_err = (batched - stacked).abs()
        max_diff = float(abs_err.max())
        denom = float(stacked.norm().clamp_min(1e-12))
        rel_l2 = float(abs_err.reshape(-1).norm() / denom)
        # Ordering: reverse batch order → outputs should reverse correspondingly.
        order_ok = True
        order_max = float("nan")
        if int(x0b.shape[0]) >= 2:
            rev = model.forward_batch(
                x0=x0b.flip(0),
                types=static.types,
                edge_attr=static.edge_attr,
                edge_index=static.edge_index,
                spectral_rpe=static.spectral_rpe,
                island_mask=static.island_mask,
                ground_index=static.ground_index,
                num_buses=static.num_buses,
            )
            order_max = float((rev.flip(0) - batched).abs().max())
            order_ok = order_max < 1e-5
    from piggn_grit_v10.diagnostics_task11 import train_eval_physics_consistency

    phys = train_eval_physics_consistency(model, cache, scenario_index=0)
    if was_training:
        model.train()
    return {
        "single_vs_batch_max_abs_diff": max_diff,
        "single_vs_batch_rel_l2": rel_l2,
        "single_vs_batch_ok": max_diff < 1e-5,
        "order_invariance_max_abs_diff": order_max,
        "order_invariance_ok": order_ok,
        "physics_consistency": phys,
        "NOT_COMPUTED": [
            "cross-scenario batch isolation (mutate other OPs, check selected OP unchanged)",
        ],
    }


@torch.no_grad()
def d3_prediction_accuracy(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scales: dict[str, float],
    eval_batch: int,
) -> dict[str, Any]:
    """MAE/RMSE/bias for unknowns on pred and x0; L_sup contributions.

    NMSE uses ground-truth normalization:
      NMSE = E[e^2] / (Var(target) + eps),  e = pred-target (angle-wrapped for theta).
    (Not E[e^2]/Var(e), which collapses near 1 for unbiased errors.)
    """
    from piggn_grit_v10.diagnostics_task11 import supervised_and_raw_errors

    model.eval()
    raw = supervised_and_raw_errors(model, cache, scales=scales, eval_batch=eval_batch)
    # Extended stats: bias + GT-normalized NMSE on pred unknowns.
    buckets: dict[str, list[float]] = {
        "PQ_V": [],
        "PQ_theta": [],
        "PV_Q": [],
        "PV_theta": [],
        "Slack_P": [],
        "Slack_Q": [],
    }
    tgt_buckets = {k: [] for k in buckets}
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

        def _push_pred(key, err, tgt):
            buckets[key].extend(err.reshape(-1).tolist())
            tgt_buckets[key].extend(tgt.reshape(-1).tolist())

        def _push_x0(key, err):
            x0_buckets[key].extend(err.reshape(-1).tolist())

        if pq.any():
            _push_pred("PQ_V", (pred[:, pq, 2] - target[:, pq, 2]).cpu().numpy(), target[:, pq, 2].cpu().numpy())
            _push_pred(
                "PQ_theta",
                angle_wrap_error(pred[:, pq, 3], target[:, pq, 3]).cpu().numpy(),
                target[:, pq, 3].cpu().numpy(),
            )
            _push_x0("PQ_V", (x0[:, pq, 2] - target[:, pq, 2]).cpu().numpy())
            _push_x0("PQ_theta", angle_wrap_error(x0[:, pq, 3], target[:, pq, 3]).cpu().numpy())
        if pv.any():
            _push_pred("PV_Q", (pred[:, pv, 1] - target[:, pv, 1]).cpu().numpy(), target[:, pv, 1].cpu().numpy())
            _push_pred(
                "PV_theta",
                angle_wrap_error(pred[:, pv, 3], target[:, pv, 3]).cpu().numpy(),
                target[:, pv, 3].cpu().numpy(),
            )
            _push_x0("PV_Q", (x0[:, pv, 1] - target[:, pv, 1]).cpu().numpy())
            _push_x0("PV_theta", angle_wrap_error(x0[:, pv, 3], target[:, pv, 3]).cpu().numpy())
        if slack.any():
            _push_pred("Slack_P", (pred[:, slack, 0] - target[:, slack, 0]).cpu().numpy(), target[:, slack, 0].cpu().numpy())
            _push_pred("Slack_Q", (pred[:, slack, 1] - target[:, slack, 1]).cpu().numpy(), target[:, slack, 1].cpu().numpy())
            _push_x0("Slack_P", (x0[:, slack, 0] - target[:, slack, 0]).cpu().numpy())
            _push_x0("Slack_Q", (x0[:, slack, 1] - target[:, slack, 1]).cpu().numpy())

    nmse_formula = "NMSE = E[e^2] / (Var(target) + 1e-12); e = pred-target (angle-wrapped for theta)"

    def _err_report(err_src: dict[str, list[float]], tgt_src: dict[str, list[float]]) -> dict[str, Any]:
        out = {}
        for k, vals in err_src.items():
            arr = np.asarray(vals, dtype=np.float64)
            tgt = np.asarray(tgt_src.get(k, []), dtype=np.float64)
            if arr.size == 0:
                out[k] = {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "nmse": float("nan")}
                continue
            mse = float((arr**2).mean())
            # GT variability in the denominator (not Var(error)).
            var_tgt = float(np.var(tgt)) if tgt.size > 1 else float("nan")
            out[k] = {
                "mae": float(np.abs(arr).mean()),
                "rmse": float(np.sqrt(mse)),
                "bias": float(arr.mean()),
                "max_abs": float(np.abs(arr).max()),
                "nmse": float(mse / (var_tgt + 1e-12)) if np.isfinite(var_tgt) else float("nan"),
                "var_target": var_tgt,
                "n": int(arr.size),
            }
        return out

    return {
        "supervised": raw,
        "pred_errors": _err_report(buckets, tgt_buckets),
        "x0_errors": _err_report(x0_buckets, tgt_buckets),
        "nmse_formula": nmse_formula,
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
    """g_sup / g_phys norms, cosine, λ-ratio; module groups; param norms.

    Module norms are partitions of the *same* combined full-batch gradient that
    produces ``||g_comb||`` (not a second forward / different batch):
      ||g_M|| = sqrt(sum_{p in M} ||g_p||^2)
      ||g_all||^2 = sum_M ||g_M||^2   (MODULE_GROUPS cover all trainable params)
    Individual ||g_M|| can be large, but no single module may exceed ||g_all||;
    sum_M ||g_M|| (sum of norms) may exceed ||g_all|| (triangle inequality).
    """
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
    # Module-group norms from leftover param.grads of the combined_full_batch backward
    # inside gradient_diagnostics (same vector as ||g_comb||). Do NOT re-forward.
    by_module: dict[str, float] = {}
    sq_sum = 0.0
    for name in MODULE_GROUPS:
        mod = getattr(model, name, None)
        if mod is None:
            continue
        total = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                total += float(p.grad.detach().norm() ** 2)
        by_module[name] = float(np.sqrt(total))
        sq_sum += total
    global_from_modules = float(np.sqrt(sq_sum))
    g_comb = float(((report.get("grad_norms") or {}).get("combined_full_batch")) or float("nan"))
    param_norm = float(
        torch.sqrt(sum(p.detach().norm() ** 2 for p in model.parameters() if p.requires_grad))
    )
    update_norm = float("nan")
    if optimizer is not None:
        # Hypothetical AdamW step size proxy without stepping: lr * ||grad|| (rough).
        lr = float(optimizer.param_groups[0].get("lr", float("nan")))
        update_norm = lr * g_comb if np.isfinite(lr) and np.isfinite(g_comb) else float("nan")
    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()
    else:
        model.eval()
    return {
        "gradient_diagnostics": report,
        "grad_norm_by_module": by_module,
        "grad_norm_global_from_modules": global_from_modules,
        "module_grad_formula": (
            "||g_M||=sqrt(sum_{p in M} ||g_p||^2) on same combined_full_batch grad as ||g_comb||; "
            "sum_M ||g_M||^2 == ||g_comb||^2"
        ),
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
    """Intermediates across composite layers for two OPs on the same topology + load perturbation.

    Primary distance is relative Frobenius on embeddings (OP0 base vs 1% P/Q pert):
      rel_frob = ||H_base - H_pert||_F / (||H_base||_F + eps)
      cosine   = cos(flatten(H_base), flatten(H_pert))
    ``abs_h_norm_delta`` = |||H_pert|| - ||H_base||| is kept only as a secondary diagnostic
    (norm-of-diff is *not* the same as diff-of-norms).
    """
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
        ha = a.get("h_phys")
        hb = b.get("h_phys")
        # Compare OP0 only (batch index 0) when batched.
        if isinstance(ha, torch.Tensor) and isinstance(hb, torch.Tensor):
            if ha.dim() == 3:
                ha0, hb0 = ha[0], hb[0]
            else:
                ha0, hb0 = ha, hb
            diff = ha0 - hb0
            na = float(ha0.norm())
            rel_frob = float(diff.norm() / (na + 1e-12))
            fa = ha0.reshape(-1)
            fb = hb0.reshape(-1)
            cos = float(
                torch.nn.functional.cosine_similarity(fa.unsqueeze(0), fb.unsqueeze(0)).item()
            )
        else:
            rel_frob = float("nan")
            cos = float("nan")
        layer_delta.append(
            {
                "layer": i,
                "h_phys_norm_base": a.get("h_phys_norm"),
                "h_phys_norm_pert": b.get("h_phys_norm"),
                "rel_frobenius": rel_frob,
                "cosine": cos,
                "abs_h_norm_delta": abs(
                    float(b.get("h_phys_norm", 0)) - float(a.get("h_phys_norm", 0))
                ),
                "o_norm_base": a.get("o_norm"),
                "o_norm_pert": b.get("o_norm"),
            }
        )
    # Drop heavy tensors before JSON serialization (norms already stored as floats).
    layer_norms_light = []
    for layer in extras.get("layers", []):
        layer_norms_light.append({k: v for k, v in layer.items() if k != "h_phys"})
    return {
        "skipped": False,
        "n_ops": 2,
        "distance_formula": (
            "rel_frob=||H_base-H_pert||_F/(||H_base||_F+eps); "
            "cosine on flattened H; abs_h_norm_delta=|||H_pert||-||H_base||| (secondary)"
        ),
        "pred_op_diff": float((pred[0] - pred[1]).abs().mean()),
        "pred_pert_diff": float((pred_p[0] - pred[0]).abs().mean()),
        "layer_norms": layer_norms_light,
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
    n_ch = int(rpe.shape[-1])
    variant = getattr(cache, "rpe_variant", None)
    alpha = float(getattr(cache, "rpe_alpha", 0.5))
    names = list(active_rpe_feature_names())
    if len(names) != n_ch:
        names = [f"ch{i}" for i in range(n_ch)]
    ch_stats = []
    for c, name in enumerate(names):
        plane = rpe[..., c]
        ch_stats.append({"name": name, "channel": c, **_summarize(plane.detach().cpu().numpy().ravel())})
    # Independent Ybus recompute check (first network).
    ybus_np = static.ybus.detach().cpu().numpy().astype(np.complex128)
    rpe_indep = compute_spectral_rpe(ybus_np, variant=variant, alpha=alpha)
    # Compare shapes / finite; if cache applied rpe_norm, magnitudes differ — report correlation per channel.
    corr = []
    for c in range(min(n_ch, int(rpe_indep.shape[-1]))):
        a = rpe[..., c].detach().cpu().numpy().ravel()
        b = rpe_indep[..., c].ravel()
        if a.std() < 1e-12 or b.std() < 1e-12:
            corr.append(float("nan"))
        else:
            corr.append(float(np.corrcoef(a, b)[0, 1]))
    variant = getattr(cache, "rpe_variant", None)
    alpha = float(getattr(cache, "rpe_alpha", 0.5))
    spectral = spectral_energy_diagnostics(ybus_np, variant=variant, alpha=alpha)
    pre_stats = channel_stats_report(rpe_indep, tuple(names))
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
        "rpe_variant": variant,
        "rpe_alpha": alpha,
        "rpe_channels": n_ch,
        "channel_stats": ch_stats,
        "channel_stats_pre_norm_recompute": pre_stats,
        "spectral_energy": spectral,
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
def _per_bus_mean_unknown_baseline(
    train_cache: GraphTopologyCache,
    eval_cache: GraphTopologyCache,
    *,
    eval_batch: int,
) -> dict[str, Any]:
    """Fit per-bus mean of **unknown** target slots on train; evaluate on eval (same topo).

    Known slots stay at x0 (protocol matches model decode). Prefer dominant shared topology.
    """
    from piggn_grit_v10.diag_physics_grads import known_mask, unknown_mask

    net = train_cache.split.network_index.cpu().numpy()
    counts: dict[int, int] = {}
    for i in range(train_cache.split.count):
        counts[int(net[i])] = counts.get(int(net[i]), 0) + 1
    if not counts:
        return {"skipped": True, "reason": "empty train"}
    nid = max(counts, key=counts.get)
    tr_idx = np.asarray(
        [i for i in range(train_cache.split.count) if int(net[i]) == nid], dtype=np.int64
    )
    enet = eval_cache.split.network_index.cpu().numpy()
    ev_idx = np.asarray(
        [i for i in range(eval_cache.split.count) if int(enet[i]) == nid], dtype=np.int64
    )
    if tr_idx.size == 0:
        return {"skipped": True, "reason": "no train on dominant topo"}
    if ev_idx.size == 0:
        return {"skipped": True, "reason": "dominant train topo absent from eval"}

    static, _x0, tgt = train_cache.batch_tensors(tr_idx)
    types = static.types
    u_mask = unknown_mask(types)
    k_mask = known_mask(types)
    # Per-bus mean of train targets on unknown slots only.
    mean_tgt = tgt.mean(dim=0)
    mean_unk = mean_tgt.clone()
    # Known slots ignored at fit time; will be overwritten by eval x0.

    scen_pbl: list[float] = []
    scen_state: list[float] = []
    for start in range(0, int(ev_idx.size), max(1, int(eval_batch))):
        chunk = ev_idx[start : start + int(eval_batch)]
        estatic, ex0, etgt = eval_cache.batch_tensors(chunk)
        pred = ex0.clone()
        mu = mean_unk.to(device=ex0.device, dtype=ex0.dtype)
        # Broadcast mean unknown targets; keep known slots at x0.
        pred = pred.clone()
        for b in range(int(ex0.shape[0])):
            pred[b][u_mask] = mu[u_mask]
            pred[b][k_mask] = ex0[b][k_mask]
        per = pbl_per_bus(nodal_power_residual(pred, estatic.ybus))
        scen_pbl.extend(per.mean(dim=-1).tolist())
        # Supervised unknown MAE proxy (unscaled abs).
        scen_state.append(float((pred - etgt)[0:1][:, u_mask].abs().mean()))
    return {
        "skipped": False,
        "definition": (
            "pred[unknown] = mean_train(target[unknown]) on dominant topo; "
            "pred[known] = x0[known]; evaluate PBL on eval same topo"
        ),
        "network_id": int(nid),
        "n_train": int(tr_idx.size),
        "n_eval": int(ev_idx.size),
        "pbl_mean": float(np.mean(scen_pbl)) if scen_pbl else float("nan"),
        "unknown_mae_proxy_first_batch": float(np.mean(scen_state)) if scen_state else float("nan"),
    }


@torch.no_grad()
def d12_baselines(
    model: PiGnnGritV10,
    train_cache: GraphTopologyCache,
    eval_cache: GraphTopologyCache,
    *,
    eval_batch: int,
) -> dict[str, Any]:
    """x0, per-bus mean unknowns, mean-correction, linear; train-fit only, eval on eval_cache."""
    from piggn_grit_v10.diag_extended import mean_correction_baseline
    from piggn_grit_v10.diagnostics_task11 import evaluate_pred_pbl_by_type, evaluate_state_pbl

    model.eval()
    x0_pbl = evaluate_state_pbl(eval_cache, which="x0", eval_batch=eval_batch)
    # Preferred non-learned baseline: per-bus mean of unknown targets on train.
    per_bus_mean = _per_bus_mean_unknown_baseline(
        train_cache, eval_cache, eval_batch=eval_batch
    )
    # Mean (target-x0) correction — distinct from constant mean-target.
    mean_corr = mean_correction_baseline(train_cache, eval_cache, eval_batch=eval_batch)
    # Fixed-topo linear regression baseline (train-fit unknowns → target) on dominant train topo.
    lin = _linear_topo_baseline(train_cache, eval_cache)
    pred = evaluate_pred_pbl_by_type(model, eval_cache, eval_batch=eval_batch, top_k=3)
    return {
        "x0_pbl": x0_pbl,
        "pred_pbl": pred["overall"],
        "per_bus_mean_unknown": per_bus_mean,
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
    # (name, list of (type_code_or_None, col) ; None type = all buses for that col)
    # type_code uses TYPE_* ; "ALL_UNK" special for every unknown slot.
    groups: list[tuple[str, Any]] = [
        ("all_pred", None),
        ("oracle_PQ_V", [(TYPE_PQ, 2)]),
        ("oracle_PQ_theta", [(TYPE_PQ, 3)]),
        ("oracle_PV_theta", [(TYPE_PV, 3)]),
        ("oracle_PV_Q", [(TYPE_PV, 1)]),
        ("oracle_Slack_P", [(TYPE_SLACK, 0)]),
        ("oracle_Slack_Q", [(TYPE_SLACK, 1)]),
        # |V| only (PV/Slack |V| known → mostly PQ |V|); kept name for CSV continuity.
        ("oracle_all_V", [(TYPE_PQ, 2), (TYPE_PV, 2), (TYPE_SLACK, 2)]),
        # Joint voltage oracles.
        ("oracle_all_theta", [(TYPE_PQ, 3), (TYPE_PV, 3), (TYPE_SLACK, 3)]),
        (
            "oracle_all_V_mag_theta",
            [
                (TYPE_PQ, 2),
                (TYPE_PQ, 3),
                (TYPE_PV, 2),
                (TYPE_PV, 3),
                (TYPE_SLACK, 2),
                (TYPE_SLACK, 3),
            ],
        ),
        ("oracle_all_powers", [(TYPE_PQ, 0), (TYPE_PQ, 1), (TYPE_PV, 0), (TYPE_PV, 1), (TYPE_SLACK, 0), (TYPE_SLACK, 1)]),
        ("oracle_all_unknowns", "ALL_UNK"),
        # Coarse type groups (kept for CSV continuity).
        ("oracle_PQ", [(TYPE_PQ, 2), (TYPE_PQ, 3)]),
        ("oracle_PV", [(TYPE_PV, 1), (TYPE_PV, 3)]),
        ("oracle_Slack", [(TYPE_SLACK, 0), (TYPE_SLACK, 1)]),
    ]
    results: dict[str, Any] = {}
    for name, which in groups:
        pbls: list[float] = []
        phys: list[float] = []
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
            if which == "ALL_UNK":
                state = _apply_oracle_unknowns(pred, target, types)
            elif which is not None:
                for tcode, col in which:
                    m = types == tcode
                    if m.any():
                        state[:, m, col] = target[:, m, col]
            per = pbl_per_bus(nodal_power_residual(state, static.ybus))
            pbls.extend(per.mean(dim=-1).tolist())
            phys.append(float(power_physics_loss(state, static.ybus)))
        results[name] = {
            "pbl_mean": float(np.mean(pbls)) if pbls else float("nan"),
            "L_phys_mse": float(np.mean(phys)) if phys else float("nan"),
        }
    base = results["all_pred"]["pbl_mean"]
    base_phys = results["all_pred"]["L_phys_mse"]
    for _name, row in results.items():
        row["delta_pbl_vs_pred"] = float(row["pbl_mean"] - base) if np.isfinite(base) else float("nan")
        row["delta_phys_vs_pred"] = (
            float(row["L_phys_mse"] - base_phys) if np.isfinite(base_phys) else float("nan")
        )
    return results


# ---------------------------------------------------------------------------
# Human-readable Colab / training-log report
# ---------------------------------------------------------------------------


def _fmt(v: Any, *, digits: int = 4) -> str:
    if v is None:
        return "None"
    if isinstance(v, bool):
        return "True" if v else "False"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "nan"
    return f"{f:.{digits}g}"


def _pbl_brief(stats: Any) -> str:
    if not isinstance(stats, dict):
        return "NOT COMPUTED"
    return (
        f"mean={_fmt(stats.get('pbl_mean'))}  "
        f"max={_fmt(stats.get('pbl_max'))}  "
        f"p95={_fmt(stats.get('pbl_p95'))}"
    )


def _summ_brief(stats: Any, keys: tuple[str, ...] = ("mean", "median", "p95", "max")) -> str:
    if not isinstance(stats, dict):
        return "NOT COMPUTED"
    parts = [f"{k}={_fmt(stats.get(k))}" for k in keys if k in stats]
    if "n" in stats:
        parts.append(f"n={_fmt(stats.get('n'), digits=0)}")
    return "  ".join(parts) if parts else "NOT COMPUTED"


def _section(title: str) -> str:
    return f"=== {title} ==="


def _split_block(report: dict[str, Any], key: str) -> dict[str, Any]:
    block = report.get(key)
    if not isinstance(block, dict):
        return {}
    return block


def format_periodic_diagnostics_report(report: dict[str, Any]) -> str:
    """ASCII-safe, sectioned D1–D13 dump for Colab stdout (numbers, not just paths)."""
    lines: list[str] = []
    ep = report.get("epoch", "?")
    proto = report.get("protocol") or {}
    lines.append(
        f"=== Periodic diagnostics epoch {ep} "
        f"(train_n={proto.get('n_train')} valid_n={proto.get('n_valid')} "
        f"lambda={_fmt(proto.get('lambda_physics'))}) ==="
    )
    lines.append(
        f"  weights_unchanged={report.get('weights_unchanged')}  "
        f"weight_max_abs_delta={_fmt(report.get('weight_max_abs_delta'))}"
    )
    if report.get("error"):
        lines.append(f"  ERROR during compute: {report['error']}")

    # ---- D1 ----
    lines.append(_section("(D1) Physical state and decoder consistency"))
    d1 = _split_block(report, "D1")
    if not d1:
        lines.append("  NOT COMPUTED: entire D1 block missing")
    else:
        for split in ("train", "valid"):
            s = d1.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}]")
            lines.append(f"    GT PBL:     {_pbl_brief(s.get('gt_pbl'))}")
            lines.append(f"    x0 PBL:     {_pbl_brief(s.get('x0_pbl'))}")
            lines.append(f"    pred PBL:   {_pbl_brief(s.get('pred_pbl'))}")
            ora = s.get("oracle_decoded_pbl")
            lines.append(
                f"    oracle PBL: {_pbl_brief(ora)}"
                if ora is not None
                else "    oracle PBL: NOT COMPUTED"
            )
            lines.append(
                f"    known_slots_match_x0={s.get('known_slots_match_x0')}  "
                f"max|known x0-GT|={_fmt(s.get('max_abs_known_x0_vs_gt'))}  "
                f"max|known pred-x0|={_fmt(s.get('max_abs_known_pred_vs_x0'))}"
            )
            vp = s.get("V_pred") or {}
            lines.append(f"    V_pred min/max={_fmt(vp.get('min'))}/{_fmt(vp.get('max'))}")
            fin = s.get("finite_pred") or {}
            lines.append(
                f"    finite: all_finite={fin.get('all_finite')}  "
                f"n_nan={_fmt(fin.get('n_nan'), digits=0)}  n_inf={_fmt(fin.get('n_inf'), digits=0)}"
            )
            by_t = s.get("pred_by_type") or {}
            if by_t:
                bits = [f"{k}:{_fmt((v or {}).get('pbl_mean'))}" for k, v in by_t.items()]
                lines.append(f"    pred PBL by type: {', '.join(bits)}")

    # ---- D2 ----
    lines.append(_section("(D2) Batched forward and physics consistency"))
    d2 = _split_block(report, "D2")
    if not d2:
        lines.append("  NOT COMPUTED: entire D2 block missing")
    else:
        for split in ("train", "valid"):
            s = d2.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(
                f"  [{split}] single_vs_batch max_abs={_fmt(s.get('single_vs_batch_max_abs_diff'))}  "
                f"rel_L2={_fmt(s.get('single_vs_batch_rel_l2'))}  ok={s.get('single_vs_batch_ok')}"
            )
            lines.append(
                f"         order_invariance max_abs={_fmt(s.get('order_invariance_max_abs_diff'))}  "
                f"ok={s.get('order_invariance_ok')}"
            )
            phys = s.get("physics_consistency") or {}
            onp = (phys.get("on_prediction") or {}) if isinstance(phys, dict) else {}
            lines.append(
                f"         phys: L_phys_train={_fmt(onp.get('L_phys_training_mse'))}  "
                f"L_phys_eval_mean_pbl_sq={_fmt(onp.get('L_phys_eval_mean_pbl_sq'))}  "
                f"PBL_train={_fmt(onp.get('train_PBL_mean_L2'))}  "
                f"PBL_eval={_fmt(onp.get('eval_PBL_mean_L2'))}  "
                f"match={onp.get('pass_L_phys_match')}"
            )
            for note in s.get("NOT_COMPUTED") or []:
                lines.append(f"         NOT COMPUTED: {note}")

    # ---- D3 ----
    lines.append(_section("(D3) Physical prediction accuracy"))
    d3 = _split_block(report, "D3")
    if not d3:
        lines.append("  NOT COMPUTED: entire D3 block missing")
    else:
        for split in ("train", "valid"):
            s = d3.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}] scales={s.get('scales')}")
            if s.get("nmse_formula"):
                lines.append(f"    NMSE formula: {s.get('nmse_formula')}")
            sup = (s.get("supervised") or {}).get("supervised_scaled_mean_over_batches") or {}
            if sup:
                lines.append(
                    f"    L_sup parts: PQ={_fmt(sup.get('PQ'))} PV={_fmt(sup.get('PV'))} "
                    f"Slack={_fmt(sup.get('Slack'))} total={_fmt(sup.get('sup'))}"
                )
            lines.append("    pred errors (mae / rmse / bias / max_abs / nmse):")
            for var, st in (s.get("pred_errors") or {}).items():
                lines.append(
                    f"      {var:12s}  mae={_fmt(st.get('mae'))}  rmse={_fmt(st.get('rmse'))}  "
                    f"bias={_fmt(st.get('bias'))}  max={_fmt(st.get('max_abs'))}  nmse={_fmt(st.get('nmse'))}"
                )
            lines.append("    x0 errors (mae / rmse / bias / nmse):")
            for var, st in (s.get("x0_errors") or {}).items():
                lines.append(
                    f"      {var:12s}  mae={_fmt(st.get('mae'))}  rmse={_fmt(st.get('rmse'))}  "
                    f"bias={_fmt(st.get('bias'))}  nmse={_fmt(st.get('nmse'))}"
                )

    # ---- D4 ----
    lines.append(_section("(D4) Operating-point responsiveness"))
    d4 = _split_block(report, "D4")
    if not d4:
        lines.append("  NOT COMPUTED: entire D4 block missing")
    else:
        for split in ("train", "valid"):
            s = d4.get(split) or {}
            if not s or s.get("skipped"):
                lines.append(
                    f"  [{split}] NOT COMPUTED"
                    + (f" ({s.get('reason')})" if s.get("reason") else "")
                )
                continue
            g = s.get("gamma_all_unknowns") or {}
            c = s.get("pearson_corr_all_unknowns") or {}
            lines.append(
                f"  [{split}] gamma median/p10/p90="
                f"{_fmt(g.get('median'))}/{_fmt(g.get('p10'))}/{_fmt(g.get('p90'))}  "
                f"corr median/p10/p90="
                f"{_fmt(c.get('median'))}/{_fmt(c.get('p10'))}/{_fmt(c.get('p90'))}  "
                f"avg_solution_suspicion={s.get('suspicion_average_solution')}"
            )
            for ukey, urow in (s.get("per_unknown") or {}).items():
                if not isinstance(urow, dict) or urow.get("skipped"):
                    continue
                gg, cc = urow.get("gamma") or {}, urow.get("pearson_corr") or {}
                lines.append(
                    f"    {ukey}: gamma_med={_fmt(gg.get('median'))}  "
                    f"corr_med={_fmt(cc.get('median'))}  "
                    f"frac_corr_nan={_fmt(urow.get('frac_corr_nan'))}"
                )
            lines.append(
                "    NOT COMPUTED: std of corrections; corr of corrections; "
                "per-bus R^2 vs train-mean baseline; near-constant target count (beyond frac_corr_nan)"
            )

    # ---- D5 ----
    lines.append(_section("(D5) Supervised and physics gradient interaction"))
    d5 = _split_block(report, "D5")
    if not d5:
        lines.append("  NOT COMPUTED: entire D5 block missing")
    else:
        for split in ("train", "valid"):
            s = d5.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            gd = s.get("gradient_diagnostics") or {}
            gn = gd.get("grad_norms") or {}
            lam = float(gd.get("lambda_physics", proto.get("lambda_physics") or 1.0) or 1.0)
            ratio = gn.get("ratio_phys_over_sup")
            weighted = (lam * float(ratio)) if ratio is not None and np.isfinite(float(ratio)) else float("nan")
            lines.append(
                f"  [{split}] ||g_sup||={_fmt(gn.get('supervised'))}  "
                f"||g_phys||={_fmt(gn.get('physics_mse'))}  "
                f"||g_comb||={_fmt(gn.get('combined_full_batch'))}  "
                f"cos(sup,phys)={_fmt(gd.get('grad_cosine_sup_vs_phys'))}"
            )
            lines.append(
                f"         ||g_phys||/||g_sup||={_fmt(ratio)}  "
                f"lambda*ratio={_fmt(weighted)}  "
                f"param_norm={_fmt(s.get('param_norm'))}  "
                f"update_norm_proxy(lr*||g||)={_fmt(s.get('update_norm_proxy'))}"
            )
            loss_b = gd.get("loss_batch_mean") or {}
            lines.append(
                f"         L_PQ={_fmt(loss_b.get('L_PQ'))} L_PV={_fmt(loss_b.get('L_PV'))} "
                f"L_Slack={_fmt(loss_b.get('L_Slack'))} (loss values; NOT separate type grads)"
            )
            mods = s.get("grad_norm_by_module") or {}
            if mods:
                if s.get("module_grad_formula"):
                    lines.append(f"         module formula: {s.get('module_grad_formula')}")
                lines.append(
                    f"         grad_norm by module (same combined_full_batch grad; "
                    f"sqrt(sum_M ||g_M||^2)={_fmt(s.get('grad_norm_global_from_modules'))}):"
                )
                for mname, gnorm in mods.items():
                    lines.append(f"           {mname:12s}  {_fmt(gnorm)}")
            lines.append(
                "         NOT COMPUTED: separate g_PQ/g_PV/g_Slack parameter grads; "
                "multi-batch gradient interaction stats; true AdamW update norm"
            )

    # ---- D6 ----
    lines.append(_section("(D6) Layer-wise gradient propagation"))
    d6 = _split_block(report, "D6")
    if not d6:
        lines.append("  NOT COMPUTED: entire D6 block missing")
    else:
        for split in ("train", "valid"):
            s = d6.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            counts = s.get("status_counts") or {}
            lines.append(f"  [{split}] status_counts={counts}")
            rows = s.get("param_rows") or []
            # Compact: show non-active params + top-5 active by grad_norm.
            inactive = [r for r in rows if r.get("status") != "active"]
            active = sorted(
                [r for r in rows if r.get("status") == "active"],
                key=lambda r: -float(r.get("grad_norm") or 0),
            )[:8]
            if inactive:
                lines.append(f"    non-active params ({len(inactive)}):")
                for r in inactive[:12]:
                    lines.append(
                        f"      {r.get('status'):24s}  {_fmt(r.get('grad_norm'))}  {r.get('name')}"
                    )
                if len(inactive) > 12:
                    lines.append(f"      ... +{len(inactive) - 12} more")
            lines.append("    top active grad_norms:")
            for r in active:
                lines.append(f"      {_fmt(r.get('grad_norm')):>10s}  {r.get('name')}")
            lines.append(
                "    NOT COMPUTED: typed GRIT projections per type-pair; "
                "Message/Update MLP split; relative grad; max|grad|; zero/nonfinite fractions per module"
            )

    # ---- D7 ----
    lines.append(_section("(D7) Layer-wise OP information propagation"))
    d7 = _split_block(report, "D7")
    if not d7:
        lines.append("  NOT COMPUTED: entire D7 block missing")
    else:
        for split in ("train", "valid"):
            s = d7.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            if s.get("skipped"):
                lines.append(f"  [{split}] skipped: {s.get('reason')}")
                continue
            if s.get("distance_formula"):
                lines.append(f"  [{split}] formula: {s.get('distance_formula')}")
            lines.append(
                f"  [{split}] pred_op_diff={_fmt(s.get('pred_op_diff'))}  "
                f"pred_pert_diff={_fmt(s.get('pred_pert_diff'))}"
            )
            for row in s.get("layer_perturbation") or []:
                lines.append(
                    f"    L{row.get('layer')}: h_norm {_fmt(row.get('h_phys_norm_base'))} -> "
                    f"{_fmt(row.get('h_phys_norm_pert'))}  "
                    f"rel_frob={_fmt(row.get('rel_frobenius'))}  "
                    f"cos={_fmt(row.get('cosine'))}  "
                    f"|Δ||H|||={_fmt(row.get('abs_h_norm_delta'))}  "
                    f"o_norm {_fmt(row.get('o_norm_base'))}/{_fmt(row.get('o_norm_pert'))}"
                )
            lines.append(
                "    NOT COMPUTED: per-tensor mean/std; across-OP variance; effective rank; "
                "full capture points (raw/enc/MPNN msg/MPNN out/GRIT/pre-LN/post-LN/pair/decoder)"
            )

    # ---- D8 ----
    lines.append(_section("(D8) GRIT attention diagnostics"))
    d8 = _split_block(report, "D8")
    if not d8:
        lines.append("  NOT COMPUTED: entire D8 block missing")
    else:
        for split in ("train", "valid"):
            s = d8.get(split) or {}
            layers = (s or {}).get("layers") or []
            if not layers:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}]")
            for row in layers:
                lines.append(
                    f"    L{row.get('layer')}: alpha_mean={_fmt(row.get('alpha_mean'))}  "
                    f"alpha_max={_fmt(row.get('alpha_max'))}  "
                    f"entropy={_fmt(row.get('entropy_mean'))}  "
                    f"row_sum={_fmt(row.get('row_sum_mean'))}  "
                    f"n_nan_alpha={_fmt(row.get('n_nan_alpha'), digits=0)}"
                )
            lines.append(
                "    NOT COMPUTED: per-head logits min/max/mean/std; effective attended buses; "
                "mass by sender type / self / 1-hop / distant; OP variation; head similarity; "
                "by receiving bus type; masked-pair zero-mass proof"
            )

    # ---- D9 ----
    lines.append(_section("(D9) RPE and dynamic pair dominance"))
    d9 = _split_block(report, "D9")
    if not d9:
        lines.append("  NOT COMPUTED: entire D9 block missing")
    else:
        for split in ("train", "valid"):
            s = d9.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(
                f"  [{split}] r_fixed_norm={_fmt(s.get('r_fixed_norm'))}  "
                f"pred_op_mean_abs_diff={_fmt(s.get('pred_op_mean_abs_diff'))}  "
                f"n_ops={s.get('n_ops')}"
            )
            corr = s.get("ybus_recompute_channel_corr") or []
            if corr:
                corr_s = ", ".join(f"{_fmt(c)}" for c in corr)
                lines.append(f"    Ybus-recompute channel corr: [{corr_s}]")
            for ch in s.get("channel_stats") or []:
                lines.append(
                    f"    {ch.get('name', '?'):12s}  mean={_fmt(ch.get('mean'))}  "
                    f"std={_fmt(ch.get('std'))}  min={_fmt(ch.get('min'))}  max={_fmt(ch.get('max'))}"
                )
            for row in s.get("layer_pair_dominance") or []:
                lines.append(
                    f"    L{row.get('layer')}: p_in={_fmt(row.get('p_dyn_in_norm'))}  "
                    f"p_out={_fmt(row.get('p_dyn_out_norm'))}  "
                    f"r={_fmt(row.get('r_fixed_norm'))}  "
                    f"delta_p={_fmt(row.get('delta_p_norm'))}  "
                    f"p/r={_fmt(row.get('p_over_r_ratio'))}"
                )
            lines.append(
                "    NOT COMPUTED: Q/K/V norms; multiplicative/additive modulation norms; "
                "signed-sqrt interaction; ReLU inactive fraction; fixed-vs-dynamic pair projection split"
            )

    # ---- D10 ----
    lines.append(_section("(D10) Residual connection and LayerNorm"))
    d10 = _split_block(report, "D10")
    if not d10:
        lines.append("  NOT COMPUTED: entire D10 block missing")
    else:
        for split in ("train", "valid"):
            s = d10.get(split) or {}
            layers = (s or {}).get("layers") or []
            if not layers:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}]")
            for row in layers:
                lines.append(
                    f"    L{row.get('layer')}: pre_LN={_fmt(row.get('pre_norm_norm'))}  "
                    f"post_LN={_fmt(row.get('post_norm_norm'))}  "
                    f"o={_fmt(row.get('residual_o_norm'))}  "
                    f"o/pre={_fmt(row.get('o_over_pre'))}"
                )
            lines.append(
                "    NOT COMPUTED: separate H-input vs MPNN-G norms; cos(H,O); "
                "across-OP variation pre/post LN; dynamic pair LN analysis"
            )

    # ---- D11 ----
    lines.append(_section("(D11) Physical residual distribution"))
    d11 = _split_block(report, "D11")
    if not d11:
        lines.append("  NOT COMPUTED: entire D11 block missing")
    else:
        for split in ("train", "valid"):
            s = d11.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}] PBL {_pbl_brief(s.get('pbl'))}")
            by_t = s.get("by_type") or {}
            if by_t:
                bits = [f"{k}:{_fmt((v or {}).get('pbl_mean'))}" for k, v in by_t.items()]
                lines.append(f"    by type: {', '.join(bits)}")
            lines.append(f"    dP: {_summ_brief(s.get('dP'))}")
            lines.append(f"    dQ: {_summ_brief(s.get('dQ'))}")
            lines.append(f"    mse_concentration_mean={_fmt(s.get('mse_concentration_mean'))}")
            worst = s.get("worst_buses") or []
            if worst:
                lines.append("    worst buses (top):")
                for row in worst[:10]:
                    lines.append(
                        f"      bus={row.get('bus')} type={row.get('type')}  "
                        f"pbl={_fmt(row.get('pbl'))}  dP={_fmt(row.get('dP'))}  dQ={_fmt(row.get('dQ'))}"
                    )
            lines.append(
                "    NOT COMPUTED: p99 PBL; V/power prediction errors on worst buses; "
                "% physics MSE from worst 1/5/10 buses (mse_concentration_mean is a proxy)"
            )

    # ---- D12 ----
    lines.append(_section("(D12) Statistical baseline comparison"))
    d12 = _split_block(report, "D12")
    if not d12:
        lines.append("  NOT COMPUTED: entire D12 block missing")
    else:
        for split in ("train", "valid"):
            s = d12.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}]")
            lines.append(f"    model pred PBL: {_pbl_brief(s.get('pred_pbl'))}")
            lines.append(f"    x0 PBL:         {_pbl_brief(s.get('x0_pbl'))}")
            pbm = s.get("per_bus_mean_unknown") or {}
            if pbm.get("skipped"):
                lines.append(f"    per_bus_mean_unknown: skipped ({pbm.get('reason')})")
            else:
                lines.append(
                    f"    per_bus_mean_unknown: pbl_mean={_fmt(pbm.get('pbl_mean'))}  "
                    f"n_train={pbm.get('n_train')} n_eval={pbm.get('n_eval')}  "
                    f"net={pbm.get('network_id')}"
                )
            mc = s.get("mean_correction") or {}
            if mc.get("skipped"):
                lines.append(f"    mean_correction: skipped ({mc.get('reason')})")
            else:
                # mean_correction returns train_N / valid_N nested.
                for label in ("valid_N", "train_N"):
                    ev = mc.get(label)
                    if isinstance(ev, dict):
                        lines.append(
                            f"    mean_corr[{label}]: PBL={_fmt(ev.get('mean_correction_pbl_mean'))}  "
                            f"x0={_fmt(ev.get('x0_pbl_mean'))}  gt={_fmt(ev.get('gt_pbl_mean'))}"
                        )
            lin = s.get("linear_topo") or {}
            if lin.get("skipped"):
                lines.append(f"    linear_topo: skipped ({lin.get('reason')})")
            else:
                lines.append(
                    f"    linear_topo: pbl_mean={_fmt(lin.get('pbl_mean'))}  "
                    f"pbl_max={_fmt(lin.get('pbl_max'))}  L_phys={_fmt(lin.get('L_phys_mse'))}  "
                    f"n_train={lin.get('n_train')} n_eval={lin.get('n_eval')}"
                )

    # ---- D13 ----
    lines.append(_section("(D13) Component-wise oracle residual analysis"))
    d13 = _split_block(report, "D13")
    if not d13:
        lines.append("  NOT COMPUTED: entire D13 block missing")
    else:
        for split in ("train", "valid"):
            s = d13.get(split) or {}
            if not s:
                lines.append(f"  [{split}] NOT COMPUTED")
                continue
            lines.append(f"  [{split}] ablation  PBL  dPBL  L_phys  dphys")
            preferred = [
                "all_pred",
                "oracle_PQ_V",
                "oracle_PQ_theta",
                "oracle_PV_theta",
                "oracle_PV_Q",
                "oracle_Slack_P",
                "oracle_Slack_Q",
                "oracle_all_V",  # |V| magnitudes only
                "oracle_all_theta",
                "oracle_all_V_mag_theta",
                "oracle_all_powers",
                "oracle_all_unknowns",
                "oracle_PQ",
                "oracle_PV",
                "oracle_Slack",
            ]
            seen = set()
            for name in preferred + list(s.keys()):
                if name in seen or name not in s:
                    continue
                seen.add(name)
                row = s[name]
                if not isinstance(row, dict):
                    continue
                lines.append(
                    f"    {name:22s}  {_fmt(row.get('pbl_mean')):>10s}  "
                    f"{_fmt(row.get('delta_pbl_vs_pred')):>10s}  "
                    f"{_fmt(row.get('L_phys_mse')):>10s}  "
                    f"{_fmt(row.get('delta_phys_vs_pred')):>10s}"
                )

    lines.append(
        f"=== end periodic diagnostics epoch {ep} "
        f"(JSON/CSV also under results/.../periodic_diagnostics/) ==="
    )
    return "\n".join(lines)


def print_periodic_diagnostics_report(report: dict[str, Any]) -> None:
    text = format_periodic_diagnostics_report(report)
    print(text, flush=True)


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
        f"train_subset={len(train_idx)} valid_subset={len(val_idx)} -> {diag_dir}",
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

    # Mandatory Colab/stdout dump (numbers, not just the JSON path).
    try:
        print_periodic_diagnostics_report(report)
    except Exception as exc:  # noqa: BLE001 — never abort training for pretty-print
        print(f"[piggn] periodic diagnostics print failed: {exc}", flush=True)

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
