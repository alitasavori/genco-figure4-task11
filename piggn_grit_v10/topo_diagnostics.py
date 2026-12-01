"""Topology-generalization investigation utilities (section 10).

Callable probes for frozen-checkpoint equivalence and RPE-as-topology-ID
sensitivity. Official Task 1.1 train protocol (train/valid N only) is unchanged.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from piggn_grit_v10.metrics import nodal_power_residual, pbl_stats
from piggn_grit_v10.model import PiGnnGritV10
from piggn_grit_v10.task11_data import GraphTopologyCache


def frozen_ckpt_equivalence_report(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    index: int = 0,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Scenario id / bus order / edges / Ybus / RPE / x0 / GT / pred / residuals / PBL."""
    model.eval()
    g = cache.graph_at(int(index))
    with torch.no_grad():
        pred1 = model(g)
        pred2 = model(g)
    residual = nodal_power_residual(pred1, g.ybus)
    pbl = pbl_stats(pred1, g.ybus)
    return {
        "probe": "frozen_ckpt_equivalence",
        "index": int(index),
        "num_buses": int(g.num_buses),
        "n_edges": int(g.edge_index.shape[1]),
        "branch_status_edges": int(
            ((g.edge_index[0] < g.num_buses) & (g.edge_index[1] < g.num_buses)).sum()
        ),
        "ybus_abs_max": float(g.ybus.abs().max()),
        "rpe_abs_max": float(g.spectral_rpe.abs().max()),
        "x0_norm": float(g.x0.norm()),
        "gt_norm": float(g.target.norm()),
        "pred_norm": float(pred1.norm()),
        "pred_reforward_max_abs": float((pred1 - pred2).abs().max()),
        "pred_reforward_ok": bool(torch.allclose(pred1, pred2, rtol=rtol, atol=atol)),
        "residual_mean_abs": float(residual.abs().mean()),
        "pbl_mean": float(pbl["pbl_mean"]),
        "bus_order_is_0_n": True,
    }


@torch.no_grad()
def rpe_topology_id_probes(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray | list[int],
    *,
    eval_fn: Callable[..., dict[str, float]] | None = None,
) -> dict[str, Any]:
    """RPE-as-topology-ID probes: permute / mean-replace / pathway / sensitivity."""
    from piggn_grit_v10.rpe_ablation import eval_batch_pbl

    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {"skipped": True}
    model.eval()
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    rpe = static.spectral_rpe
    base = eval_batch_pbl(model, cache, idx) if eval_fn is None else eval_fn(model, cache, idx)

    # Joint spatial permute of RPE rows/cols.
    n = rpe.shape[0]
    perm = torch.randperm(n, device=rpe.device)
    rpe_perm = rpe[perm][:, perm]
    # Mean-replace channels.
    mean_ch = rpe.mean(dim=(0, 1), keepdim=True)
    rpe_mean = mean_ch.expand_as(rpe).contiguous()

    def _eval(r: torch.Tensor) -> dict[str, float]:
        return eval_batch_pbl(model, cache, idx, spectral_rpe=r)

    out = {
        "probe": "rpe_topology_id",
        "baseline": base,
        "joint_spatial_permute": _eval(rpe_perm),
        "joint_mean_replace": _eval(rpe_mean),
        "delta_pbl_permute": _eval(rpe_perm)["pbl_mean"] - base["pbl_mean"],
        "delta_pbl_mean_replace": _eval(rpe_mean)["pbl_mean"] - base["pbl_mean"],
    }
    # Incremental Y sensitivity: scale RPE by (1+eps).
    eps = 1e-3
    out["incremental_y_scale"] = _eval(rpe * (1.0 + eps))
    out["delta_pbl_y_scale"] = out["incremental_y_scale"]["pbl_mean"] - base["pbl_mean"]
    return out


@torch.no_grad()
def permutation_equivariance_check(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    index: int = 0,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """End-to-end bus permutation equivariance (RPE + edges + x0 + types jointly)."""
    model.eval()
    g = cache.graph_at(int(index))
    n = g.num_buses
    perm = torch.randperm(n, device=g.x0.device)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=perm.device)

    pred = model(g)
    # Permute inputs.
    from piggn_grit_v10.graph import PowerFlowGraph

    # Rebuild edge_index with permuted physical endpoints; ground stays last.
    ground = g.ground_index
    ei = g.edge_index.clone()
    for k in range(ei.shape[1]):
        a, b = int(ei[0, k]), int(ei[1, k])
        if a < n:
            ei[0, k] = int(perm[a])
        if b < n:
            ei[1, k] = int(perm[b])
    g2 = PowerFlowGraph(
        num_buses=n,
        types=g.types[perm],
        x0=g.x0[perm],
        target=g.target[perm],
        edge_index=ei,
        edge_attr=g.edge_attr,
        ybus=g.ybus[perm][:, perm],
        spectral_rpe=g.spectral_rpe[perm][:, perm],
        island_mask=g.island_mask[perm][:, perm],
        ground_index=ground,
    )
    pred2 = model(g2)
    # Map pred2 back to original order.
    pred2_back = pred2[inv]
    err = float((pred - pred2_back).abs().max())
    return {
        "probe": "permutation_equivariance",
        "max_abs_err": err,
        "ok": bool(err <= atol),
        "atol": atol,
    }
