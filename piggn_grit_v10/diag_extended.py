"""Extended Task 1.1 diagnostics (mean-correction baseline, direct phys opt, etc.).

Complements ``diag_physics_grads.py`` (FD + variability). Architecture / RPE / loss
form are untouched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from piggn_grit_v10.diag_physics_grads import (
    SLOT_NAMES,
    TYPE_NAMES,
    UNKNOWN_SLOTS,
    VARIABILITY_UNKNOWNS,
    known_mask,
    unknown_mask,
)
from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK, PowerFlowGraph
from piggn_grit_v10.losses import (
    angle_wrap_error,
    power_physics_loss,
    power_physics_pbl,
    supervised_loss_components,
)
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritV10


def _summarize(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _pbl_stats(state: torch.Tensor, ybus: torch.Tensor) -> dict[str, float]:
    per = pbl_per_bus(nodal_power_residual(state, ybus))
    flat = per.reshape(-1).detach().float().cpu().numpy()
    return {
        "pbl_mean": float(flat.mean()) if flat.size else float("nan"),
        "pbl_max": float(flat.max()) if flat.size else float("nan"),
        "L_phys_mse": float(power_physics_loss(state, ybus)),
        "train_PBL_mean_L2": float(power_physics_pbl(state, ybus)),
    }


def assemble_from_unknowns(
    x0: torch.Tensor,
    types: torch.Tensor,
    unknowns: torch.Tensor,
) -> torch.Tensor:
    """Write free unknown vector into an assembled (N, 4) state (known slots from x0)."""
    state = x0.detach().clone()
    u_mask = unknown_mask(types)
    state[u_mask] = unknowns
    return state


def extract_unknowns(state: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
    return state.detach()[unknown_mask(types)].clone()


def direct_physics_optimize(
    graph: PowerFlowGraph,
    *,
    steps: int = 400,
    lr: float = 5e-3,
    init: str = "x0",
    seed: int = 0,
) -> dict[str, Any]:
    """Optimize unknown physical slots with L_phys only (no neural net).

    Separates "physics landscape solvable" from "GNN learns it."
    """
    torch.manual_seed(seed)
    types = graph.types
    x0 = graph.x0.detach()
    ybus = graph.ybus
    u_mask = unknown_mask(types)
    if init == "target":
        u0 = extract_unknowns(graph.target, types)
    elif init == "noise":
        u0 = extract_unknowns(x0, types) + 0.01 * torch.randn(
            int(u_mask.sum()), device=x0.device, dtype=x0.dtype
        )
    else:
        u0 = extract_unknowns(x0, types)

    params = nn.Parameter(u0.clone())
    opt = torch.optim.Adam([params], lr=lr)

    def _pack(u: torch.Tensor) -> torch.Tensor:
        return assemble_from_unknowns(x0, types, u)

    state0 = _pack(params.detach())
    before = {
        "L_phys": float(power_physics_loss(state0, ybus)),
        "pbl": float(pbl_per_bus(nodal_power_residual(state0, ybus)).mean()),
        "pbl_x0": float(pbl_per_bus(nodal_power_residual(x0, ybus)).mean()),
        "pbl_gt": float(pbl_per_bus(nodal_power_residual(graph.target, ybus)).mean()),
        "L_phys_gt": float(power_physics_loss(graph.target, ybus)),
        "L_phys_x0": float(power_physics_loss(x0, ybus)),
    }
    history: list[dict[str, float]] = []
    best = {"step": 0, "L_phys": before["L_phys"], "pbl": before["pbl"]}
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        state = _pack(params)
        loss = power_physics_loss(state, ybus)
        loss.backward()
        opt.step()
        # Keep PQ voltages in a sane band, then re-extract free unknowns.
        with torch.no_grad():
            st_c = _pack(params)
            pq = types == TYPE_PQ
            if pq.any():
                st_c = st_c.clone()
                st_c[pq, 2] = st_c[pq, 2].clamp(min=0.5, max=1.5)
                params.copy_(extract_unknowns(st_c, types))
            st = _pack(params)
            pbl = float(pbl_per_bus(nodal_power_residual(st, ybus)).mean())
            lp = float(loss.detach())
        if lp < best["L_phys"]:
            best = {"step": step, "L_phys": lp, "pbl": pbl}
        if step == 1 or step % max(1, steps // 20) == 0 or step == steps:
            history.append({"step": step, "L_phys": lp, "pbl": pbl})
            print(
                f"  direct_phys_opt step {step}/{steps}  L_phys={lp:.4g} pbl={pbl:.4g}",
                flush=True,
            )

    after_state = _pack(params.detach())
    after = {
        "L_phys": float(power_physics_loss(after_state, ybus)),
        "pbl": float(pbl_per_bus(nodal_power_residual(after_state, ybus)).mean()),
    }
    beat_x0 = after["pbl"] < 0.9 * before["pbl_x0"]
    near_gt = after["pbl"] < max(10.0 * before["pbl_gt"], 1e-3)
    return {
        "scenario_note": "single graph; free unknowns only; no NN",
        "steps": steps,
        "lr": lr,
        "init": init,
        "n_unknowns": int(u_mask.sum()),
        "before": before,
        "after": after,
        "best": best,
        "history": history,
        "beat_x0_pbl": beat_x0,
        "near_gt_pbl": near_gt,
        "improved_L_phys": after["L_phys"] < 0.5 * before["L_phys"],
        "interpretation": (
            "If direct opt beats x0 PBL / approaches GT, the physics landscape is solvable "
            "and a PBL floor under the GNN is a learning/balancing issue, not an unsat PF."
        ),
    }


@torch.no_grad()
def mean_correction_baseline(
    train_cache,
    val_cache,
    *,
    eval_batch: int = 64,
    max_train: int | None = None,
    max_val: int | None = None,
) -> dict[str, Any]:
    """Fixed-topology mean (target-x0) correction from train, evaluated on valid.

    Non-learned baseline matching suspicion B (average operating-point correction).
    """
    n_tr = int(train_cache.split.count)
    if max_train is not None:
        n_tr = min(n_tr, int(max_train))
    order_tr = np.arange(n_tr)

    # Accumulate mean delta on unknown slots; require a single shared topology in the pool.
    sum_delta = None
    n_scen = 0
    types_ref = None
    for static, x0, target in train_cache.iter_same_topo_batches(order_tr, eval_batch):
        if types_ref is None:
            types_ref = static.types
            sum_delta = torch.zeros_like(x0[0])
        # Same topology expected for Task 1.1 N; if multiple, still pool within each batch topo.
        if static.types.shape != types_ref.shape or not torch.equal(static.types, types_ref):
            # Skip mismatched topologies for the single-topology baseline.
            continue
        u_mask = unknown_mask(static.types)
        # Scenario-weighted sum (not mean-of-batch-means) so last micro-batch is fair.
        delta_sum = (target - x0).sum(dim=0)
        d = torch.zeros_like(delta_sum)
        d[u_mask] = delta_sum[u_mask]
        sum_delta = sum_delta + d
        n_scen += int(x0.shape[0])
    if n_scen == 0 or sum_delta is None or types_ref is None:
        return {"skipped": True, "reason": "no train batches for mean correction"}

    mean_delta = sum_delta / float(n_scen)
    u_mask = unknown_mask(types_ref)

    def _eval_cache(cache, max_scen: int | None, label: str) -> dict[str, Any]:
        n = int(cache.split.count)
        if max_scen is not None:
            n = min(n, int(max_scen))
        scen_mean_mc: list[float] = []
        scen_mean_x0: list[float] = []
        scen_mean_gt: list[float] = []
        n_applied = 0
        for static, x0, target in cache.iter_same_topo_batches(np.arange(n), eval_batch):
            if static.types.shape != types_ref.shape or not torch.equal(static.types, types_ref):
                continue
            # Broadcast mean correction onto each scenario's x0.
            md = mean_delta.to(device=x0.device, dtype=x0.dtype)
            pred = x0 + md.unsqueeze(0)
            # Force known slots exactly to x0.
            km = known_mask(static.types)
            pred = pred.clone()
            pred[:, km] = x0[:, km]
            per_mc = pbl_per_bus(nodal_power_residual(pred, static.ybus))
            per_x0 = pbl_per_bus(nodal_power_residual(x0, static.ybus))
            per_gt = pbl_per_bus(nodal_power_residual(target, static.ybus))
            scen_mean_mc.extend(per_mc.mean(dim=-1).tolist())
            scen_mean_x0.extend(per_x0.mean(dim=-1).tolist())
            scen_mean_gt.extend(per_gt.mean(dim=-1).tolist())
            n_applied += int(x0.shape[0])
        return {
            "split": label,
            "n_scenarios_applied": n_applied,
            "mean_correction_pbl_mean": float(np.mean(scen_mean_mc)) if scen_mean_mc else float("nan"),
            "x0_pbl_mean": float(np.mean(scen_mean_x0)) if scen_mean_x0 else float("nan"),
            "gt_pbl_mean": float(np.mean(scen_mean_gt)) if scen_mean_gt else float("nan"),
        }

    train_eval = _eval_cache(train_cache, max_train, "train_N")
    val_eval = _eval_cache(val_cache, max_val, "valid_N")
    md_np = mean_delta.detach().cpu().numpy()
    per_unk: dict[str, Any] = {}
    for key, tcode, col in VARIABILITY_UNKNOWNS:
        rows = (types_ref == tcode).cpu().numpy()
        if not rows.any():
            continue
        vals = md_np[rows, col]
        per_unk[key] = _summarize(vals)

    return {
        "skipped": False,
        "definition": "mean_delta = mean_train(target-x0) on unknown slots; pred = x0 + mean_delta",
        "n_train_scenarios_pooled": n_scen,
        "n_unknown_slots": int(u_mask.sum()),
        "mean_delta_unknown_l2": float(mean_delta[u_mask].norm()),
        "mean_delta_by_unknown": per_unk,
        "train_N": train_eval,
        "valid_N": val_eval,
        "suspicion_matches_average_solution": bool(
            val_eval.get("mean_correction_pbl_mean", 1e9)
            <= val_eval.get("x0_pbl_mean", 0.0) * 1.05
            if np.isfinite(val_eval.get("mean_correction_pbl_mean", float("nan")))
            else False
        ),
        "interpretation": (
            "If mean-correction PBL on valid is near x0 / near the trained GNN floor, "
            "the network may be learning an average OP correction (suspicion B), not scenario-wise PF."
        ),
    }


@torch.no_grad()
def correction_magnitudes(
    model: PiGnnGritV10,
    cache,
    *,
    eval_batch: int = 64,
    max_scenarios: int | None = None,
) -> dict[str, Any]:
    """||pred-x0|| vs ||target-x0|| (and ||pred-target||) by bus type / quantity."""
    model.eval()
    n = int(cache.split.count)
    if max_scenarios is not None:
        n = min(n, int(max_scenarios))
    buckets: dict[str, list[float]] = {
        "pred_minus_x0_l2_unknown": [],
        "target_minus_x0_l2_unknown": [],
        "pred_minus_target_l2_unknown": [],
        "ratio_pred_over_true_l2": [],
    }
    by_key: dict[str, dict[str, list[float]]] = {
        k: {"abs_pred_corr": [], "abs_true_corr": [], "abs_err": []} for k, _, _ in VARIABILITY_UNKNOWNS
    }
    for static, x0, target in cache.iter_same_topo_batches(np.arange(n), eval_batch):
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
        u_mask = unknown_mask(static.types)
        for b in range(pred.shape[0]):
            dp = pred[b][u_mask] - x0[b][u_mask]
            dt = target[b][u_mask] - x0[b][u_mask]
            de = pred[b][u_mask] - target[b][u_mask]
            np_ = float(dp.norm())
            nt = float(dt.norm())
            buckets["pred_minus_x0_l2_unknown"].append(np_)
            buckets["target_minus_x0_l2_unknown"].append(nt)
            buckets["pred_minus_target_l2_unknown"].append(float(de.norm()))
            buckets["ratio_pred_over_true_l2"].append(np_ / max(nt, 1e-12))
        types = static.types
        for key, tcode, col in VARIABILITY_UNKNOWNS:
            rows = types == tcode
            if not rows.any():
                continue
            by_key[key]["abs_pred_corr"].extend(
                (pred[:, rows, col] - x0[:, rows, col]).abs().reshape(-1).tolist()
            )
            by_key[key]["abs_true_corr"].extend(
                (target[:, rows, col] - x0[:, rows, col]).abs().reshape(-1).tolist()
            )
            err = pred[:, rows, col] - target[:, rows, col]
            if col == 3:
                err = angle_wrap_error(pred[:, rows, col], target[:, rows, col])
            by_key[key]["abs_err"].extend(err.abs().reshape(-1).tolist())

    per_unknown = {}
    for key, payload in by_key.items():
        ap = np.asarray(payload["abs_pred_corr"], dtype=np.float64)
        at = np.asarray(payload["abs_true_corr"], dtype=np.float64)
        ae = np.asarray(payload["abs_err"], dtype=np.float64)
        per_unknown[key] = {
            "mean_abs_pred_correction": float(ap.mean()) if ap.size else float("nan"),
            "mean_abs_true_correction": float(at.mean()) if at.size else float("nan"),
            "mean_abs_pred_minus_target": float(ae.mean()) if ae.size else float("nan"),
            "ratio_mean_abs_pred_over_true": float(ap.mean() / max(float(at.mean()), 1e-12))
            if ap.size and at.size
            else float("nan"),
        }
    overall = {k: _summarize(np.asarray(v, dtype=np.float64)) for k, v in buckets.items()}
    ratio_med = overall["ratio_pred_over_true_l2"]["median"]
    return {
        "n_scenarios": n,
        "overall_unknown_l2": overall,
        "per_unknown": per_unknown,
        "under_correction_suspicion": bool(
            np.isfinite(ratio_med) and ratio_med < 0.5
        ),
        "interpretation": (
            "ratio_pred_over_true_l2 << 1 => under-correction toward an average OP; "
            "~1 with low error => tracking true corrections."
        ),
    }


def per_type_variable_breakdowns(
    model: PiGnnGritV10,
    cache,
    *,
    scales: dict[str, float],
    batch_size: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Grad norms / supervised losses / PBL broken down by bus type and variable family."""
    torch.manual_seed(seed)
    model.train()
    n = int(cache.split.count)
    order = np.arange(n)
    np.random.shuffle(order)
    static, x0, target = next(cache.iter_same_topo_batches(order, batch_size))
    params = [p for p in model.parameters() if p.requires_grad]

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
    l_phys = power_physics_loss(pred, static.ybus)
    l_pbl = power_physics_pbl(pred, static.ybus)

    def _flat(grads):
        chunks = []
        for p, g in zip(params, grads):
            if g is None:
                chunks.append(p.detach().new_zeros(p.numel()))
            else:
                chunks.append(g.detach().reshape(-1))
        return torch.cat(chunks)

    grad_norms: dict[str, float] = {}
    for name, loss in (
        ("L_PQ", parts["PQ"]),
        ("L_PV", parts["PV"]),
        ("L_Slack", parts["Slack"]),
        ("L_sup", parts["sup"]),
        ("L_phys", l_phys),
    ):
        model.zero_grad(set_to_none=True)
        # Fresh graph each time via retain on first only — recompute for safety.
        pred_i = model.forward_batch(
            x0=x0,
            types=static.types,
            edge_attr=static.edge_attr,
            edge_index=static.edge_index,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
            num_buses=static.num_buses,
        )
        parts_i = supervised_loss_components(pred_i, target, static.types, scales)
        l_phys_i = power_physics_loss(pred_i, static.ybus)
        loss_map = {
            "L_PQ": parts_i["PQ"],
            "L_PV": parts_i["PV"],
            "L_Slack": parts_i["Slack"],
            "L_sup": parts_i["sup"],
            "L_phys": l_phys_i,
        }
        g = _flat(torch.autograd.grad(loss_map[name], params, allow_unused=True))
        grad_norms[name] = float(g.norm())

    # Per-bus-type PBL on this batch prediction (eval path).
    with torch.no_grad():
        pred_e = model.forward_batch(
            x0=x0,
            types=static.types,
            edge_attr=static.edge_attr,
            edge_index=static.edge_index,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
            num_buses=static.num_buses,
        )
        per_bus = pbl_per_bus(nodal_power_residual(pred_e, static.ybus))
        types = static.types.cpu().numpy()
        pbl_by_type: dict[str, float] = {}
        for t, name in TYPE_NAMES.items():
            m = types == t
            if m.any():
                pbl_by_type[name] = float(per_bus[:, m].mean())
        pbl_by_type["all"] = float(per_bus.mean())

        # Per-variable MAE on unknowns for this batch.
        err_by_var: dict[str, float] = {}
        for key, tcode, col in VARIABILITY_UNKNOWNS:
            rows = static.types == tcode
            if not rows.any():
                continue
            e = pred_e[:, rows, col] - target[:, rows, col]
            if col == 3:
                e = angle_wrap_error(pred_e[:, rows, col], target[:, rows, col])
            err_by_var[key] = float(e.abs().mean())

    return {
        "batch_scenarios": int(x0.shape[0]),
        "loss_values": {
            "L_PQ": float(parts["PQ"].detach()),
            "L_PV": float(parts["PV"].detach()),
            "L_Slack": float(parts["Slack"].detach()),
            "L_sup": float(parts["sup"].detach()),
            "L_phys_mse": float(l_phys.detach()),
            "train_PBL_mean_L2": float(l_pbl.detach()),
        },
        "grad_norms": grad_norms,
        "grad_norm_ratios": {
            "phys_over_sup": grad_norms["L_phys"] / max(grad_norms["L_sup"], 1e-12),
            "PQ_over_sup": grad_norms["L_PQ"] / max(grad_norms["L_sup"], 1e-12),
            "PV_over_sup": grad_norms["L_PV"] / max(grad_norms["L_sup"], 1e-12),
            "Slack_over_sup": grad_norms["L_Slack"] / max(grad_norms["L_sup"], 1e-12),
        },
        "pbl_by_bus_type": pbl_by_type,
        "mae_by_unknown_variable": err_by_var,
        "scales": dict(scales),
    }


def microbatch_grad_full_precision(
    model: PiGnnGritV10,
    cache,
    *,
    lambda_physics: float,
    scales: dict[str, float],
    batch_size: int,
    micro_batch: int,
    dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.float64),
    seed: int = 0,
) -> dict[str, Any]:
    """Micro-accum vs full-batch grad check with NO autocast / GradScaler.

    Reports rel L2 in float32 and float64. Training path already has no AMP;
    this makes the no-mixed-precision contract explicit and tests FP64.
    """
    torch.manual_seed(seed)
    n = int(cache.split.count)
    order = np.arange(n)
    np.random.shuffle(order)
    static, x0, target = next(cache.iter_same_topo_batches(order, batch_size))
    bs_total = int(x0.shape[0])
    micro_batch = max(1, min(int(micro_batch), bs_total))
    reports: dict[str, Any] = {
        "no_autocast": True,
        "no_grad_scaler": True,
        "batch_scenarios": bs_total,
        "micro_batch": micro_batch,
        "lambda_physics": float(lambda_physics),
        "by_dtype": {},
    }

    # Snapshot weights once.
    state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for dtype in dtypes:
        tag = str(dtype).replace("torch.", "")
        # Rebuild a fresh model copy at the requested dtype.
        from piggn_grit_v10.model import PiGnnGritConfig

        m = PiGnnGritV10(PiGnnGritConfig())
        m.load_state_dict(state_cpu)
        m = m.to(device=x0.device, dtype=dtype)
        m.train()
        params = [p for p in m.parameters() if p.requires_grad]

        x0_d = x0.to(dtype=dtype)
        tgt_d = target.to(dtype=dtype)
        # Topology tensors: keep index/bool; cast float attrs.
        edge_attr = static.edge_attr.to(dtype=dtype)
        spectral_rpe = static.spectral_rpe.to(dtype=dtype)
        ybus = static.ybus  # complex — leave; residuals cast internally
        types = static.types

        def forward_loss(xb, tb):
            pred = m.forward_batch(
                x0=xb,
                types=types,
                edge_attr=edge_attr,
                edge_index=static.edge_index,
                spectral_rpe=spectral_rpe,
                island_mask=static.island_mask,
                ground_index=static.ground_index,
                num_buses=static.num_buses,
            )
            parts = supervised_loss_components(pred, tb, types, scales)
            l_phys = power_physics_loss(pred, ybus)
            return parts["sup"] + float(lambda_physics) * l_phys

        def flat_grad():
            chunks = []
            for p in params:
                if p.grad is None:
                    chunks.append(p.detach().new_zeros(p.numel()))
                else:
                    chunks.append(p.grad.detach().reshape(-1))
            return torch.cat(chunks)

        # Disable any ambient autocast if present.
        amp_ctx = (
            torch.autocast(device_type=x0.device.type, enabled=False)
            if x0.device.type in ("cuda", "cpu")
            else torch.nullcontext()
        )
        with amp_ctx:
            m.zero_grad(set_to_none=True)
            for start in range(0, bs_total, micro_batch):
                xb = x0_d[start : start + micro_batch]
                tb = tgt_d[start : start + micro_batch]
                (forward_loss(xb, tb) * (xb.shape[0] / bs_total)).backward()
            g_micro = flat_grad()

            m.zero_grad(set_to_none=True)
            forward_loss(x0_d, tgt_d).backward()
            g_full = flat_grad()

        rel = float((g_micro - g_full).norm() / g_full.norm().clamp_min(1e-12))
        # FP32 soft gate matches existing diag; FP64 should be much tighter.
        tol = 5e-3 if dtype == torch.float32 else 1e-6
        reports["by_dtype"][tag] = {
            "rel_l2_micro_vs_full": rel,
            "tol": tol,
            "pass": rel < tol,
            "g_micro_norm": float(g_micro.norm()),
            "g_full_norm": float(g_full.norm()),
        }
        print(
            f"  microbatch full-precision {tag}: rel_l2={rel:.4g} tol={tol:g} pass={rel < tol}",
            flush=True,
        )

    fp32 = reports["by_dtype"].get("float32", {})
    fp64 = reports["by_dtype"].get("float64", {})
    reports["verdict"] = {
        "fp32_pass": bool(fp32.get("pass")),
        "fp64_pass": bool(fp64.get("pass")),
        "discrepancy_vanishes_in_fp64": bool(
            fp32 and fp64 and (not fp32.get("pass")) and fp64.get("pass")
        )
        or bool(
            fp32
            and fp64
            and float(fp64.get("rel_l2_micro_vs_full", 1.0))
            < 0.1 * float(fp32.get("rel_l2_micro_vs_full", 1.0))
        ),
        "note": (
            "No autocast/GradScaler. If FP32 rel~1e-3 but FP64 passes tightly, "
            "the micro-accum formula is correct and float32 roundoff explains the soft gate."
        ),
    }
    return reports
