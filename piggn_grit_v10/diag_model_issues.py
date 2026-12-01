"""One-shot / periodic probes for known PI-GNN–GRIT model-issue investigations.

Does **not** change the default training objective. Each probe returns a structured
dict suitable for JSON logging.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK
from piggn_grit_v10.losses import angle_wrap_error, power_physics_loss
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritV10
from piggn_grit_v10.rpe import fit_rpe_norm_stats
from piggn_grit_v10.task11_data import GraphTopologyCache


def probe_a5_channel_standardization(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
    eval_batch: int = 32,
) -> dict[str, Any]:
    """Compare PBL/L_sup with raw A5 RPE vs channel-wise standardized A5 RPE."""
    from piggn_grit_v10.rpe_ablation import eval_batch_pbl

    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {"skipped": True}
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    rpe = static.spectral_rpe.detach().cpu().numpy()
    stats = fit_rpe_norm_stats([rpe])
    rpe_std = torch.as_tensor(stats.apply(rpe), dtype=static.spectral_rpe.dtype, device=static.spectral_rpe.device)
    base = eval_batch_pbl(
        model, cache, idx, eval_batch=eval_batch, lambda_physics=lambda_physics, scales=scales
    )
    std = eval_batch_pbl(
        model,
        cache,
        idx,
        spectral_rpe=rpe_std,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    return {
        "probe": "a5_channel_standardization",
        "baseline": base,
        "standardized": std,
        "delta_pbl_mean": std["pbl_mean"] - base["pbl_mean"],
        "delta_state_mse": std["state_mse"] - base["state_mse"],
        "norm_stats": {"mean": stats.mean.tolist(), "std": stats.std.tolist()},
    }


def probe_duplicated_ii_vv(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
    eval_batch: int = 32,
) -> dict[str, Any]:
    """Sensitivity when II channels are copied onto VV (or vice versa)."""
    from piggn_grit_v10.rpe_ablation import eval_batch_pbl

    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {"skipped": True}
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    rpe = static.spectral_rpe
    if int(rpe.shape[-1]) < 6:
        return {"skipped": True, "reason": "need >=6 RPE channels"}
    base = eval_batch_pbl(
        model, cache, idx, eval_batch=eval_batch, lambda_physics=lambda_physics, scales=scales
    )
    # Channels: 0,1=Z; 2,3=RII; 4,5=RVV (equal-family / A0 layout).
    ii_to_vv = rpe.clone()
    ii_to_vv[..., 4:6] = rpe[..., 2:4]
    vv_to_ii = rpe.clone()
    vv_to_ii[..., 2:4] = rpe[..., 4:6]
    m_ii = eval_batch_pbl(
        model, cache, idx, spectral_rpe=ii_to_vv, eval_batch=eval_batch,
        lambda_physics=lambda_physics, scales=scales,
    )
    m_vv = eval_batch_pbl(
        model, cache, idx, spectral_rpe=vv_to_ii, eval_batch=eval_batch,
        lambda_physics=lambda_physics, scales=scales,
    )
    return {
        "probe": "duplicated_ii_vv",
        "baseline": base,
        "copy_II_onto_VV": m_ii,
        "copy_VV_onto_II": m_vv,
        "delta_pbl_II_onto_VV": m_ii["pbl_mean"] - base["pbl_mean"],
        "delta_pbl_VV_onto_II": m_vv["pbl_mean"] - base["pbl_mean"],
    }


@torch.no_grad()
def probe_voltage_phasor_errors(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    n: int = 64,
) -> dict[str, Any]:
    """Voltage magnitude / angle and branch angle-difference errors vs target."""
    model.eval()
    n = min(int(n), int(cache.split.count))
    dV, dTh, dBranch = [], [], []
    for i in range(n):
        g = cache.graph_at(i)
        pred = model(g)
        pq = g.types == TYPE_PQ
        if pq.any():
            dV.extend((pred[pq, 2] - g.target[pq, 2]).abs().cpu().tolist())
            dTh.extend(angle_wrap_error(pred[pq, 3], g.target[pq, 3]).abs().cpu().tolist())
        # Branch angle difference on undirected edges (first half if directed twice).
        ei = g.edge_index
        n_e = int(ei.shape[1])
        take = n_e // 2 if n_e >= 2 else n_e
        for e in range(take):
            a, b = int(ei[0, e]), int(ei[1, e])
            if a >= g.num_buses or b >= g.num_buses:
                continue
            d_pred = angle_wrap_error(pred[a, 3], pred[b, 3])
            d_tgt = angle_wrap_error(g.target[a, 3], g.target[b, 3])
            dBranch.append(float((d_pred - d_tgt).abs()))
    def _summ(xs: list[float]) -> dict[str, float]:
        arr = np.asarray(xs, dtype=np.float64)
        if arr.size == 0:
            return {"n": 0.0, "mean": float("nan"), "p95": float("nan"), "max": float("nan")}
        return {
            "n": float(arr.size),
            "mean": float(arr.mean()),
            "p95": float(np.quantile(arr, 0.95)),
            "max": float(arr.max()),
        }

    return {
        "probe": "voltage_phasor_branch_angle",
        "n_scenarios": n,
        "PQ_dV": _summ(dV),
        "PQ_dtheta": _summ(dTh),
        "branch_dtheta_err": _summ(dBranch),
    }


def probe_physics_grads_by_bustype(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    index: int = 0,
) -> dict[str, Any]:
    """Separate ||∂L_phys/∂pred|| aggregated on PQ / PV / slack buses."""
    g = cache.graph_at(int(index))
    model.eval()
    pred = model(g).detach().requires_grad_(True)
    loss = power_physics_loss(pred, g.ybus)
    (gpred,) = torch.autograd.grad(loss, pred, retain_graph=False)
    out: dict[str, Any] = {"probe": "physics_grads_by_bustype", "L_phys": float(loss.detach())}
    for name, mask in (
        ("PQ", g.types == TYPE_PQ),
        ("PV", g.types == TYPE_PV),
        ("Slack", g.types == TYPE_SLACK),
    ):
        if not mask.any():
            out[name] = {"norm": float("nan"), "mean_abs": float("nan")}
            continue
        block = gpred[mask]
        out[name] = {
            "norm": float(block.norm()),
            "mean_abs": float(block.abs().mean()),
            "n_buses": int(mask.sum()),
        }
    return out


@torch.no_grad()
def probe_local_edge_feature_utilization(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    index: int = 0,
) -> dict[str, Any]:
    """Compare prediction with real edge_attr vs zeroed / mean-replaced edge features."""
    g = cache.graph_at(int(index))
    model.eval()
    pred0 = model(g)
    pbl0 = float(pbl_per_bus(nodal_power_residual(pred0, g.ybus)).mean())

    from dataclasses import replace

    ea_zero = g.edge_attr * 0.0
    g_zero = replace(g, edge_attr=ea_zero)
    pred_z = model(g_zero)
    pbl_z = float(pbl_per_bus(nodal_power_residual(pred_z, g.ybus)).mean())

    ea_mean = g.edge_attr.clone()
    ea_mean[:] = g.edge_attr.mean(dim=0, keepdim=True)
    g_mean = replace(g, edge_attr=ea_mean)
    pred_m = model(g_mean)
    pbl_m = float(pbl_per_bus(nodal_power_residual(pred_m, g.ybus)).mean())
    return {
        "probe": "local_edge_feature_utilization",
        "pbl_full": pbl0,
        "pbl_edge_zero": pbl_z,
        "pbl_edge_mean": pbl_m,
        "delta_pbl_zero": pbl_z - pbl0,
        "delta_pbl_mean": pbl_m - pbl0,
        "max_abs_pred_diff_zero": float((pred_z - pred0).abs().max()),
        "max_abs_pred_diff_mean": float((pred_m - pred0).abs().max()),
    }


@torch.no_grad()
def probe_attention_saturation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    indices: np.ndarray | None = None,
    n: int = 8,
) -> dict[str, Any]:
    """Per-head entropy / max-α across a few OPs — saturation & responsiveness."""
    model.eval()
    if indices is None:
        indices = np.arange(min(int(n), int(cache.split.count)), dtype=np.int64)
    ents, amax, row_sums = [], [], []
    for i in indices:
        g = cache.graph_at(int(i))
        _pred, info = model(g, return_intermediates=True)
        for layer in info.get("layers") or []:
            attn = layer.get("attention") or {}
            if "entropy_mean" in attn:
                ents.append(float(attn["entropy_mean"]))
            if "alpha_max" in attn:
                amax.append(float(attn["alpha_max"]))
            if "row_sum_mean" in attn:
                row_sums.append(float(attn["row_sum_mean"]))
    arr_e = np.asarray(ents, dtype=np.float64) if ents else np.array([])
    arr_a = np.asarray(amax, dtype=np.float64) if amax else np.array([])
    return {
        "probe": "attention_saturation",
        "n_scenarios": int(len(indices)),
        "entropy_mean": float(arr_e.mean()) if arr_e.size else float("nan"),
        "entropy_std_across_ops": float(arr_e.std()) if arr_e.size > 1 else 0.0,
        "alpha_max_mean": float(arr_a.mean()) if arr_a.size else float("nan"),
        "alpha_max_std_across_ops": float(arr_a.std()) if arr_a.size > 1 else 0.0,
        "row_sum_mean": float(np.mean(row_sums)) if row_sums else float("nan"),
        "note": "Low entropy_std across OPs suggests attention not OP-responsive.",
    }


@torch.no_grad()
def probe_fixed_slack_conditioned_rpe(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
    eval_batch: int = 32,
) -> dict[str, Any]:
    """Zero RPE rows/cols involving the slack bus (electrical distance to slack removed)."""
    from piggn_grit_v10.rpe_ablation import eval_batch_pbl

    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {"skipped": True}
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    slack = (static.types == TYPE_SLACK).nonzero(as_tuple=False).flatten()
    if slack.numel() == 0:
        return {"skipped": True, "reason": "no slack bus"}
    s = int(slack[0])
    rpe = static.spectral_rpe.clone()
    rpe[s, :, :] = 0.0
    rpe[:, s, :] = 0.0
    base = eval_batch_pbl(
        model, cache, idx, eval_batch=eval_batch, lambda_physics=lambda_physics, scales=scales
    )
    ab = eval_batch_pbl(
        model,
        cache,
        idx,
        spectral_rpe=rpe,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    return {
        "probe": "fixed_slack_conditioned_rpe",
        "slack_bus": s,
        "baseline": base,
        "slack_rpe_zeroed": ab,
        "delta_pbl_mean": ab["pbl_mean"] - base["pbl_mean"],
        "delta_state_mse": ab["state_mse"] - base["state_mse"],
    }


def run_model_issue_probes(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
    sample_n: int = 32,
) -> dict[str, Any]:
    """Run all seven model-issue probes; returns a nested JSON-serializable dict."""
    from piggn_grit_v10.rpe_ablation import debug_sample_index, dominant_network_id

    net_id = dominant_network_id(cache)
    idx = debug_sample_index(cache, network_id=net_id, count=sample_n)
    report: dict[str, Any] = {
        "network_id": int(net_id),
        "n_cases": int(idx.size),
        "rpe_variant": getattr(cache, "rpe_variant", None),
    }
    try:
        report["1_a5_channel_std"] = probe_a5_channel_standardization(
            model, cache, idx, scales=scales, lambda_physics=lambda_physics
        )
    except Exception as exc:  # noqa: BLE001
        report["1_a5_channel_std"] = {"error": str(exc)}
    try:
        report["2_duplicated_ii_vv"] = probe_duplicated_ii_vv(
            model, cache, idx, scales=scales, lambda_physics=lambda_physics
        )
    except Exception as exc:  # noqa: BLE001
        report["2_duplicated_ii_vv"] = {"error": str(exc)}
    try:
        report["3_voltage_phasor"] = probe_voltage_phasor_errors(model, cache, n=min(64, int(cache.split.count)))
    except Exception as exc:  # noqa: BLE001
        report["3_voltage_phasor"] = {"error": str(exc)}
    try:
        report["4_physics_grads_by_type"] = probe_physics_grads_by_bustype(model, cache, index=int(idx[0]) if idx.size else 0)
    except Exception as exc:  # noqa: BLE001
        report["4_physics_grads_by_type"] = {"error": str(exc)}
    try:
        report["5_local_edge"] = probe_local_edge_feature_utilization(
            model, cache, index=int(idx[0]) if idx.size else 0
        )
    except Exception as exc:  # noqa: BLE001
        report["5_local_edge"] = {"error": str(exc)}
    try:
        report["6_attention_saturation"] = probe_attention_saturation(model, cache, indices=idx[:8])
    except Exception as exc:  # noqa: BLE001
        report["6_attention_saturation"] = {"error": str(exc)}
    try:
        report["7_slack_conditioned_rpe"] = probe_fixed_slack_conditioned_rpe(
            model, cache, idx, scales=scales, lambda_physics=lambda_physics
        )
    except Exception as exc:  # noqa: BLE001
        report["7_slack_conditioned_rpe"] = {"error": str(exc)}
    # Also attach pathway norms (checklist item 7 companion).
    try:
        from piggn_grit_v10.diag_verify import grit_pair_pathway_norms

        report["pair_pathway"] = grit_pair_pathway_norms(
            model, cache, index=int(idx[0]) if idx.size else 0
        )
    except Exception as exc:  # noqa: BLE001
        report["pair_pathway"] = {"error": str(exc)}
    return report
