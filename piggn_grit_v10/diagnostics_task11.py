"""PFΔ Task 1.1 diagnostics for PI-GNN–GRIT (no architecture / RPE changes).

Reports:
  1. Ground-truth solution PBL (mean / max / p95) per split category
  2. Initial-state (x0) PBL before the network
  3. Supervised components + unnormalized prediction errors
  4. Supervised vs physics gradient norms and cosine similarity
  4c. Physics autograd vs finite-difference (dL_phys/dXhat, dL_phys/dTheta)
  5. Micro-batch accumulation vs full-batch gradient check
  5b. Micro-batch check in full precision (no autocast; FP32 + FP64)
  6. Single-scenario overfitting (sup-only / phys-only / combined) — full curves
  7. Per-type (PQ/PV/Slack) PBL and worst buses
  8. Checkpoint / run_config compatibility
  9. Average-solution / variability (gamma, Pearson corr across operating points)
  10. Fixed-topology mean-correction baseline (train → eval valid PBL)
  11. Direct no-NN physics optimization of unknowns (one scenario)
  12. Per-variable / per-bus-type grad norms, supervised errors, PBL

Uses the same ``metrics.nodal_power_residual`` / ``pbl_per_bus`` path as reported
``val_PBL`` / test PBL. Model selection guidance: prefer **validation** PBL.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from piggn_grit_v10.diag_extended import (
    correction_magnitudes,
    direct_physics_optimize,
    mean_correction_baseline,
    microbatch_grad_full_precision,
    per_type_variable_breakdowns,
)
from piggn_grit_v10.diag_physics_grads import (
    matpower_case57_graph,
    print_physics_grad_report,
    print_variability_report,
    run_physics_gradient_verification,
    variability_diagnostic,
)
from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK
from piggn_grit_v10.losses import (
    DEFAULT_SUPERVISED_SCALES,
    angle_wrap_error,
    fit_supervised_scales,
    power_physics_loss,
    power_physics_pbl,
    power_residuals as train_power_residuals,
    supervised_loss_components,
)
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10
from piggn_grit_v10.task11_data import (
    GraphTopologyCache,
    TEST_CATEGORIES,
    load_test_category,
    load_train_split,
    load_valid_split,
    parse_data_fraction,
    resolve_data_root,
)
from piggn_grit_v10.train_pfdelta_task11 import (
    candidate_resume_dirs,
    is_persistent_drive_path,
    resolve_out_dir,
    resolve_resume_checkpoint,
    set_seed,
)


TYPE_NAMES = {TYPE_PQ: "PQ", TYPE_PV: "PV", TYPE_SLACK: "Slack"}


def _resolve_diag_scales(
    out_dir: Path,
    train_cache: GraphTopologyCache,
) -> tuple[dict[str, float], str]:
    """Prefer run ``supervised_scales.json``, else fit from train pool, else defaults."""
    path = out_dir / "supervised_scales.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            scales = payload.get("scales") or payload
            if all(k in scales for k in ("P", "Q", "V", "theta")):
                return {k: float(scales[k]) for k in ("P", "Q", "V", "theta")}, "from_supervised_scales_json"
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    try:
        assert train_cache._target is not None
        types0 = train_cache.static_at(0).types
        fitted = fit_supervised_scales(train_cache._target, types0)
        return fitted, "fit_from_train_cache"
    except Exception:  # noqa: BLE001
        return dict(DEFAULT_SUPERVISED_SCALES), "default_hardcoded"


def _pbl_pool(per_bus: torch.Tensor) -> dict[str, float]:
    flat = per_bus.reshape(-1).detach().float().cpu().numpy()
    if flat.size == 0:
        return {"pbl_mean": float("nan"), "pbl_max": float("nan"), "pbl_p95": float("nan")}
    return {
        "pbl_mean": float(flat.mean()),
        "pbl_max": float(flat.max()),
        "pbl_p95": float(np.quantile(flat, 0.95)),
    }


def _scenario_mean_then_pool(scenario_means: list[float], bus_chunks: list[np.ndarray]) -> dict[str, float]:
    """Match train_pfdelta ``split_pbl_report``: mean of per-scenario means + max/p95 over buses."""
    flat = np.concatenate(bus_chunks) if bus_chunks else np.array([], dtype=np.float64)
    return {
        "pbl_mean": float(np.mean(scenario_means)) if scenario_means else float("nan"),
        "pbl_max": float(flat.max()) if flat.size else float("nan"),
        "pbl_p95": float(np.quantile(flat, 0.95)) if flat.size else float("nan"),
        "n_scenarios": float(len(scenario_means)),
    }


@torch.no_grad()
def evaluate_state_pbl(
    cache: GraphTopologyCache,
    *,
    which: str,
    eval_batch: int = 64,
    max_scenarios: int | None = None,
) -> dict[str, float]:
    """PBL of ``target`` (ground truth) or ``x0`` (init) with the reported residual definition."""
    if which not in ("target", "x0"):
        raise ValueError(which)
    n = int(cache.split.count)
    if max_scenarios is not None:
        n = min(n, int(max_scenarios))
    order = np.arange(n)
    scenario_means: list[float] = []
    bus_chunks: list[np.ndarray] = []
    for static, x0, target in cache.iter_same_topo_batches(order, eval_batch):
        state = target if which == "target" else x0
        residual = nodal_power_residual(state, static.ybus)
        per_bus = pbl_per_bus(residual)
        scenario_means.extend(per_bus.mean(dim=-1).tolist())
        bus_chunks.append(per_bus.reshape(-1).cpu().numpy())
    return _scenario_mean_then_pool(scenario_means, bus_chunks)


@torch.no_grad()
def evaluate_pred_pbl_by_type(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    eval_batch: int = 64,
    max_scenarios: int | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Per-type PBL on predictions + worst physical buses (global indices within a scenario)."""
    model.eval()
    n = int(cache.split.count)
    if max_scenarios is not None:
        n = min(n, int(max_scenarios))
    order = np.arange(n)
    type_vals: dict[str, list[float]] = {k: [] for k in ("PQ", "PV", "Slack", "all")}
    worst: list[dict[str, float | int | str]] = []
    scenario_means: list[float] = []
    bus_chunks: list[np.ndarray] = []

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
        per_bus = pbl_per_bus(residual)  # (B, N)
        types = static.types.cpu().numpy()
        scenario_means.extend(per_bus.mean(dim=-1).tolist())
        bus_chunks.append(per_bus.reshape(-1).cpu().numpy())
        for b in range(per_bus.shape[0]):
            row = per_bus[b].cpu().numpy()
            type_vals["all"].extend(row.tolist())
            for t, name in TYPE_NAMES.items():
                mask = types == t
                if mask.any():
                    type_vals[name].extend(row[mask].tolist())
            # Track worst buses in this scenario.
            for bus_i in np.argsort(-row)[: max(1, top_k)]:
                worst.append(
                    {
                        "bus": int(bus_i),
                        "type": TYPE_NAMES.get(int(types[bus_i]), str(int(types[bus_i]))),
                        "pbl": float(row[bus_i]),
                        "dP": float(residual[b, bus_i, 0].cpu()),
                        "dQ": float(residual[b, bus_i, 1].cpu()),
                    }
                )

    worst_sorted = sorted(worst, key=lambda r: -float(r["pbl"]))[:top_k]
    by_type = {name: _pbl_pool(torch.tensor(vals)) for name, vals in type_vals.items() if vals}
    overall = _scenario_mean_then_pool(scenario_means, bus_chunks)
    return {"overall": overall, "by_type": by_type, "worst_buses": worst_sorted}


@torch.no_grad()
def supervised_and_raw_errors(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scales: dict[str, float],
    eval_batch: int = 64,
    max_scenarios: int | None = None,
) -> dict[str, Any]:
    """Scaled supervised components + unnormalized MAE/RMSE on unknowns."""
    model.eval()
    n = int(cache.split.count)
    if max_scenarios is not None:
        n = min(n, int(max_scenarios))
    order = np.arange(n)
    sum_parts = {"PQ": 0.0, "PV": 0.0, "Slack": 0.0, "sup": 0.0}
    n_steps = 0
    # Unnormalized absolute errors collected as lists for mean/rms.
    buckets: dict[str, list[float]] = {
        "PQ_dV": [],
        "PQ_dtheta": [],
        "PV_dQ": [],
        "PV_dtheta": [],
        "Slack_dP": [],
        "Slack_dQ": [],
    }
    for static, x0, target in cache.iter_same_topo_batches(order, eval_batch):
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
        for k in sum_parts:
            sum_parts[k] += float(parts[k].detach())
        n_steps += 1
        types = static.types
        pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
        if pq.any():
            buckets["PQ_dV"].extend((pred[:, pq, 2] - target[:, pq, 2]).abs().reshape(-1).tolist())
            buckets["PQ_dtheta"].extend(
                angle_wrap_error(pred[:, pq, 3], target[:, pq, 3]).abs().reshape(-1).tolist()
            )
        if pv.any():
            buckets["PV_dQ"].extend((pred[:, pv, 1] - target[:, pv, 1]).abs().reshape(-1).tolist())
            buckets["PV_dtheta"].extend(
                angle_wrap_error(pred[:, pv, 3], target[:, pv, 3]).abs().reshape(-1).tolist()
            )
        if slack.any():
            buckets["Slack_dP"].extend(
                (pred[:, slack, 0] - target[:, slack, 0]).abs().reshape(-1).tolist()
            )
            buckets["Slack_dQ"].extend(
                (pred[:, slack, 1] - target[:, slack, 1]).abs().reshape(-1).tolist()
            )

    inv = 1.0 / max(n_steps, 1)
    raw = {}
    for key, vals in buckets.items():
        arr = np.asarray(vals, dtype=np.float64)
        raw[key] = {
            "mae": float(arr.mean()) if arr.size else float("nan"),
            "rmse": float(np.sqrt((arr**2).mean())) if arr.size else float("nan"),
            "max": float(arr.max()) if arr.size else float("nan"),
            "n": int(arr.size),
        }
    return {
        "supervised_scaled_mean_over_batches": {k: v * inv for k, v in sum_parts.items()},
        "scales": dict(scales),
        "unnormalized_abs_errors": raw,
    }


def _flat_grads(params: list[torch.nn.Parameter], grads: tuple[torch.Tensor | None, ...]) -> torch.Tensor:
    chunks = []
    for p, g in zip(params, grads):
        if g is None:
            chunks.append(p.detach().new_zeros(p.numel()))
        else:
            chunks.append(g.detach().reshape(-1))
    return torch.cat(chunks)


def gradient_diagnostics(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    lambda_physics: float,
    scales: dict[str, float],
    batch_size: int,
    micro_batch: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Supervised / physics grad norms, cosine, and micro-batch vs full-batch check."""
    set_seed(seed)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n = int(cache.split.count)
    order = np.arange(n)
    np.random.shuffle(order)
    static, x0, target = next(cache.iter_same_topo_batches(order, batch_size))
    bs_total = int(x0.shape[0])
    micro_batch = max(1, min(int(micro_batch), bs_total))

    def forward_loss(xb, tb):
        pred = model.forward_batch(
            x0=xb,
            types=static.types,
            edge_attr=static.edge_attr,
            edge_index=static.edge_index,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
            num_buses=static.num_buses,
        )
        parts = supervised_loss_components(pred, tb, static.types, scales)
        l_phys = power_physics_loss(pred, static.ybus)
        l_pbl = power_physics_pbl(pred, static.ybus)
        return parts["sup"], l_phys, l_pbl, parts

    # --- Gradients of mean loss over the full optimizer batch (via micro-accumulation) ---
    model.zero_grad(set_to_none=True)
    sup_acc = phys_acc = pbl_acc = 0.0
    for start in range(0, bs_total, micro_batch):
        xb = x0[start : start + micro_batch]
        tb = target[start : start + micro_batch]
        l_sup, l_phys, l_pbl, _ = forward_loss(xb, tb)
        w = xb.shape[0] / bs_total
        # Same weighting as train_pfdelta_task11: accumulate (loss * w).backward()
        ((l_sup + lambda_physics * l_phys) * w).backward()
        sup_acc += float(l_sup.detach()) * xb.shape[0]
        phys_acc += float(l_phys.detach()) * xb.shape[0]
        pbl_acc += float(l_pbl.detach()) * xb.shape[0]
    g_combined = torch.cat(
        [(p.grad.detach().reshape(-1) if p.grad is not None else p.new_zeros(p.numel())) for p in params]
    )

    # Separate grads w.r.t. mean L_sup and mean L_phys on the same batch (one forward).
    model.zero_grad(set_to_none=True)
    l_sup_f, l_phys_f, l_pbl_f, parts = forward_loss(x0, target)
    g_sup = _flat_grads(
        params, torch.autograd.grad(l_sup_f, params, retain_graph=True, allow_unused=True)
    )
    g_phys = _flat_grads(
        params, torch.autograd.grad(l_phys_f, params, retain_graph=True, allow_unused=True)
    )
    cos = float(
        torch.nn.functional.cosine_similarity(g_sup.unsqueeze(0), g_phys.unsqueeze(0)).item()
    )
    # Combined analytic: g_sup + lambda g_phys should match full-batch combined grad.
    g_analytic = g_sup + float(lambda_physics) * g_phys

    # Fresh forward for full-batch backward (avoids freed-graph errors after autograd.grad).
    model.zero_grad(set_to_none=True)
    l_sup_b, l_phys_b, _, _ = forward_loss(x0, target)
    (l_sup_b + lambda_physics * l_phys_b).backward()
    g_full = torch.cat(
        [(p.grad.detach().reshape(-1) if p.grad is not None else p.new_zeros(p.numel())) for p in params]
    )
    # Micro-accumulation used ((loss)*w).backward per chunk; full uses mean over batch once.
    # Train loop: each micro gets (loss * n_micro/n_total).backward → equals mean over scenarios
    # when loss itself is a mean over the micro-batch. Compare micro-accumulated vs full mean.
    denom = float(g_full.norm().clamp_min(1e-12))
    rel_micro_vs_full = float((g_combined - g_full).norm() / denom)
    rel_analytic_vs_full = float((g_analytic - g_full).norm() / denom)
    # Soft gate: float32 + complex residual path often lands ~1e-3 on large PFΔ batches.
    # This is non-blocking; physics_only overfit / FD checks are the real grad proofs.
    micro_tol = 5e-3
    analytic_tol = 1e-4

    return {
        "batch_scenarios": bs_total,
        "micro_batch": micro_batch,
        "lambda_physics": float(lambda_physics),
        "loss_batch_mean": {
            "L_sup": float(l_sup_f.detach()),
            "L_phys_mse": float(l_phys_f.detach()),
            "train_PBL_mean_L2": float(l_pbl_f.detach()),
            "L_PQ": float(parts["PQ"].detach()),
            "L_PV": float(parts["PV"].detach()),
            "L_Slack": float(parts["Slack"].detach()),
            "micro_weighted_avg_sup": sup_acc / max(bs_total, 1),
            "micro_weighted_avg_phys": phys_acc / max(bs_total, 1),
            "micro_weighted_avg_pbl": pbl_acc / max(bs_total, 1),
        },
        "grad_norms": {
            "supervised": float(g_sup.norm()),
            "physics_mse": float(g_phys.norm()),
            "combined_full_batch": float(g_full.norm()),
            "combined_micro_accum": float(g_combined.norm()),
            "ratio_phys_over_sup": float(g_phys.norm() / g_sup.norm().clamp_min(1e-12)),
        },
        "grad_cosine_sup_vs_phys": cos,
        "accumulation_check": {
            "rel_l2_micro_accum_vs_full_mean": rel_micro_vs_full,
            "rel_l2_analytic_sup_plus_lambda_phys_vs_full": rel_analytic_vs_full,
            "micro_tol": micro_tol,
            "analytic_tol": analytic_tol,
            "pass_micro": rel_micro_vs_full < micro_tol,
            "pass_analytic": rel_analytic_vs_full < analytic_tol,
            "blocking": False,
            "note": (
                "Train uses (micro_mean_loss * n_micro/n_batch).backward per chunk, "
                "which equals the full-batch mean loss gradient when each micro loss is a mean. "
                f"pass_micro uses tol={micro_tol:g} (non-blocking): ~1e-3 drift on PFΔ float32 "
                "batches is expected and not evidence of a wrong accumulation formula. "
                "Trust physics_only overfit + section (4c) FD for grad correctness."
            ),
        },
    }


def single_scenario_overfit(
    cache: GraphTopologyCache,
    *,
    device: torch.device,
    scales: dict[str, float],
    lambda_physics: float,
    steps: int = 300,
    lr: float = 3e-3,
    scenario_index: int = 0,
    log_every: int = 1,
) -> dict[str, Any]:
    """Overfit one scenario under supervised-only, physics-only, and combined objectives.

    ``history`` stores a full convergence curve (every ``log_every`` steps; default 1).
    Console still prints sparsely.
    """
    g = cache.graph_at(scenario_index)
    modes = {
        "supervised_only": (1.0, 0.0),
        "physics_only": (0.0, 1.0),
        "combined": (1.0, float(lambda_physics)),
    }
    log_every = max(1, int(log_every))
    print_every = max(1, steps // 10)
    out: dict[str, Any] = {
        "scenario_index": scenario_index,
        "steps": steps,
        "lr": lr,
        "log_every": log_every,
        "modes": {},
    }
    for name, (w_sup, w_phys) in modes.items():
        set_seed(0)
        model = PiGnnGritV10(PiGnnGritConfig()).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr)
        hist = []
        for step in range(1, steps + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            pred = model(g)
            parts = supervised_loss_components(pred, g.target, g.types, scales)
            l_phys = power_physics_loss(pred, g.ybus)
            loss = w_sup * parts["sup"] + w_phys * l_phys
            loss.backward()
            opt.step()
            record = step == 1 or step % log_every == 0 or step == steps
            if record:
                with torch.no_grad():
                    pbl = pbl_per_bus(nodal_power_residual(pred, g.ybus)).mean().item()
                    pbl_tgt = pbl_per_bus(nodal_power_residual(g.target, g.ybus)).mean().item()
                    pbl_x0 = pbl_per_bus(nodal_power_residual(g.x0, g.ybus)).mean().item()
                row = {
                    "step": step,
                    "loss": float(loss.detach()),
                    "L_sup": float(parts["sup"].detach()),
                    "L_phys_mse": float(l_phys.detach()),
                    "pred_pbl": float(pbl),
                    "target_pbl": float(pbl_tgt),
                    "x0_pbl": float(pbl_x0),
                }
                hist.append(row)
                if step == 1 or step % print_every == 0 or step == steps:
                    print(
                        f"  overfit {name} step {step}/{steps}  "
                        f"loss={loss.item():.4g} L_sup={parts['sup'].item():.4g} "
                        f"L_phys={l_phys.item():.4g} pred_pbl={pbl:.4g}",
                        flush=True,
                    )
        out["modes"][name] = {
            "w_sup": w_sup,
            "w_phys": w_phys,
            "history": hist,
            "final": hist[-1] if hist else {},
        }
    return out


def _candidate_ckpt_dirs(out_dir: Path, fraction: float) -> list[Path]:
    """Prefer fraction-tagged out_dir; also try legacy / sibling fraction folders."""
    return candidate_resume_dirs(out_dir, fraction)


def resolve_checkpoint_path(out_dir: Path, *, fraction: float, seed: int = 0) -> Path | None:
    path, _searched = resolve_resume_checkpoint(out_dir, fraction=fraction, seed=seed)
    return path


def checkpoint_compatibility(
    out_dir: Path,
    *,
    fraction: float,
    batch_size: int,
    micro_batch: int,
    lambda_physics: float,
    device: torch.device,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify run_config + last.pt load under the current implementation."""
    report: dict[str, Any] = {"out_dir": str(out_dir.resolve()), "seed": seed}
    cfg_path = out_dir / "run_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        report["run_config"] = cfg
        mismatches = []
        for key, val in (
            ("data_fraction", fraction),
            ("batch_size", batch_size),
            ("micro_batch", micro_batch),
            ("lambda_physics", lambda_physics),
        ):
            if key in cfg and abs(float(cfg[key]) - float(val)) > 1e-9:
                mismatches.append(f"{key}: ckpt={cfg[key]!r} now={val!r}")
        report["run_config_mismatches"] = mismatches
        report["run_config_compatible"] = not mismatches
    else:
        report["run_config"] = None
        report["run_config_compatible"] = None
        report["run_config_note"] = "no run_config.json (older run folder)"

    last = resolve_checkpoint_path(out_dir, fraction=fraction, seed=seed)
    report["searched_dirs"] = [str(p) for p in _candidate_ckpt_dirs(out_dir, fraction)]
    report["last_pt"] = str(last) if last is not None else None
    report["last_pt_exists"] = last is not None and last.is_file()
    if last is None:
        report["load_ok"] = False
        report["load_error"] = (
            "missing last.pt (checked fraction-tagged out_dir and legacy "
            "results/piggn_grit_v10_case57_pfdelta/seed_*/)"
        )
        return report
    try:
        payload = torch.load(last, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(last, map_location=device)
    report["checkpoint_keys"] = sorted(payload.keys()) if isinstance(payload, dict) else []
    report["checkpoint_epoch"] = int(payload.get("epoch", -1)) if isinstance(payload, dict) else None
    report["has_optimizer"] = bool(isinstance(payload, dict) and "optimizer" in payload)
    report["has_val_pbl"] = bool(isinstance(payload, dict) and "val_pbl_mean" in payload)
    model = PiGnnGritV10(PiGnnGritConfig()).to(device)
    try:
        missing, unexpected = model.load_state_dict(payload["model"], strict=False)
        report["load_ok"] = True
        report["missing_keys"] = list(missing)
        report["unexpected_keys"] = list(unexpected)
        report["strict_compatible"] = (len(missing) == 0 and len(unexpected) == 0)
        report["loaded_from"] = str(last.resolve())
    except Exception as exc:  # noqa: BLE001
        report["load_ok"] = False
        report["load_error"] = str(exc)
    return report


@torch.no_grad()
def train_eval_physics_consistency(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scenario_index: int = 0,
) -> dict[str, Any]:
    """Identical frozen prediction: training L_phys vs eval mean(PBL_i^2); pred vs x0."""
    model.eval()
    g = cache.graph_at(scenario_index)
    pred = model(g)
    # Training implementations (float residual path in losses.py).
    l_phys_train = float(power_physics_loss(pred, g.ybus))
    l_pbl_train = float(power_physics_pbl(pred, g.ybus))
    r_train = train_power_residuals(pred, g.ybus)
    pbl_train = torch.sqrt(r_train[..., 0].pow(2) + r_train[..., 1].pow(2))
    # Evaluation / reported PBL path (metrics.py, float64 residual).
    r_eval = nodal_power_residual(pred, g.ybus)
    pbl_eval = pbl_per_bus(r_eval)
    l_phys_eval = float(pbl_eval.pow(2).mean())
    l_pbl_eval = float(pbl_eval.mean())
    # Same formulas on x0 and target.
    l_phys_x0 = float(power_physics_loss(g.x0, g.ybus))
    l_pbl_x0 = float(power_physics_pbl(g.x0, g.ybus))
    l_pbl_x0_eval = float(pbl_per_bus(nodal_power_residual(g.x0, g.ybus)).mean())
    l_pbl_tgt_eval = float(pbl_per_bus(nodal_power_residual(g.target, g.ybus)).mean())
    delta = (pred - g.x0).abs()
    return {
        "scenario_index": scenario_index,
        "pred_vs_x0": {
            "mae_all": float(delta.mean()),
            "mae_P": float(delta[..., 0].mean()),
            "mae_Q": float(delta[..., 1].mean()),
            "mae_V": float(delta[..., 2].mean()),
            "mae_theta": float(delta[..., 3].mean()),
            "max_abs": float(delta.max()),
            "frac_changed_gt_1e-6": float((delta > 1e-6).float().mean()),
        },
        "on_prediction": {
            "L_phys_training_mse": l_phys_train,
            "L_phys_eval_mean_pbl_sq": l_phys_eval,
            "abs_diff_L_phys": abs(l_phys_train - l_phys_eval),
            "rel_diff_L_phys": abs(l_phys_train - l_phys_eval) / max(abs(l_phys_eval), 1e-12),
            "train_PBL_mean_L2": l_pbl_train,
            "eval_PBL_mean_L2": l_pbl_eval,
            "abs_diff_PBL": abs(l_pbl_train - l_pbl_eval),
            "pass_L_phys_match": abs(l_phys_train - l_phys_eval) / max(abs(l_phys_eval), 1e-12) < 1e-4,
            "pass_PBL_match": abs(l_pbl_train - l_pbl_eval) / max(abs(l_pbl_eval), 1e-12) < 1e-4,
            "pbl_var_implied": float(pbl_eval.pow(2).mean() - pbl_eval.mean().pow(2)),
            "train_residual_path": "losses.power_residuals (complex64)",
            "eval_residual_path": "metrics.nodal_power_residual (complex128)",
        },
        "on_x0": {
            "L_phys_training_mse": l_phys_x0,
            "train_PBL_mean_L2": l_pbl_x0,
            "eval_PBL_mean_L2": l_pbl_x0_eval,
        },
        "on_target": {"eval_PBL_mean_L2": l_pbl_tgt_eval},
        "suspicion_checks": {
            "pred_pbl_near_x0_pbl": abs(l_pbl_eval - l_pbl_x0_eval) < 0.05,
            "pred_almost_equals_x0": float(delta.mean()) < 1e-4,
            "note": (
                "If pred PBL ~= x0 PBL while pred!=x0, physics improved little. "
                "If pred almost equals x0, decode/forward is not changing the state."
            ),
        },
    }


def _print_pbl_block(title: str, stats: dict[str, float]) -> None:
    print(
        f"{title}: mean={stats.get('pbl_mean', float('nan')):.6g}  "
        f"max={stats.get('pbl_max', float('nan')):.6g}  "
        f"p95={stats.get('pbl_p95', float('nan')):.6g}"
        + (f"  n={int(stats['n_scenarios'])}" if "n_scenarios" in stats else ""),
        flush=True,
    )


def run_diagnostics(
    *,
    out_dir: Path | None = None,
    fraction: float | None = None,
    device: str | None = None,
    batch_size: int = 128,
    micro_batch: int = 64,
    lambda_physics: float = 1.0,
    eval_batch: int = 64,
    max_eval: int | None = None,
    overfit_steps: int = 300,
    overfit_log_every: int = 1,
    seed: int = 0,
    skip_overfit: bool = False,
    skip_test: bool = False,
    skip_extended: bool = False,
    direct_phys_steps: int = 400,
) -> dict[str, Any]:
    fraction = parse_data_fraction() if fraction is None else float(fraction)
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = resolve_out_dir(
        out_dir,
        fraction,
        purpose="PI-GNN–GRIT diagnostics",
    )
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    print("[piggn-diag] starting...", flush=True)
    print(
        f"[piggn-diag] fraction={fraction} device={device_t} "
        f"batch={batch_size} micro={micro_batch} lambda_phys={lambda_physics}",
        flush=True,
    )
    out_note = "Drive" if is_persistent_drive_path(out_dir) else "local"
    print(f"[piggn-diag] out -> {out_dir.resolve()}  ({out_note})", flush=True)

    data_root = resolve_data_root()
    train_split = load_train_split(data_root, fraction)
    val_split = load_valid_split(data_root, fraction)
    train_cache = GraphTopologyCache(train_split, device_t)
    val_cache = GraphTopologyCache(val_split, device_t)
    scales, scales_source = _resolve_diag_scales(out_dir, train_cache)
    print(
        f"[piggn-diag] supervised scales ({scales_source}): "
        f"P={scales['P']:.4g} Q={scales['Q']:.4g} V={scales['V']:.4g} theta={scales['theta']:.4g}",
        flush=True,
    )

    categories: list[tuple[str, GraphTopologyCache]] = [
        ("train_N", train_cache),
        ("valid_N", val_cache),
    ]
    if not skip_test:
        for label, split_name, topo, cond in TEST_CATEGORIES:
            try:
                split = load_test_category(
                    data_root, split_name, topo, cond, label.replace("-", "_")
                )
            except FileNotFoundError as exc:
                print(f"[piggn-diag] skip test {label}: {exc}", flush=True)
                continue
            categories.append((f"test_{label}", GraphTopologyCache(split, device_t)))

    results: dict[str, Any] = {
        "fraction": fraction,
        "device": str(device_t),
        "batch_size": batch_size,
        "micro_batch": micro_batch,
        "lambda_physics": lambda_physics,
        "scales": scales,
        "scales_source": scales_source,
        "note": (
            "Reported PBL uses metrics.nodal_power_residual (float64) — same as val/test logs. "
            "Training L_phys is MSE of residuals (losses.power_physics_loss); "
            "train_PBL is mean L2 (losses.power_physics_pbl). Prefer valid_N for selection."
        ),
        "colab_note": (
            "Fresh train after f1b989a: zero-init decoder + train-fitted scales. "
            "Resuming a legacy last.pt (e.g. ep24) loads old decoder weights (init fix N/A) "
            "but newly fitted scales still apply on the next train from this code."
        ),
    }

    # ---- 1 + 2: GT and x0 PBL ----
    print("\n=== (1) Ground-truth solution PBL ===", flush=True)
    print("=== (2) Initial-state x0 PBL ===", flush=True)
    gt_x0: dict[str, Any] = {}
    for name, cache in categories:
        gt = evaluate_state_pbl(cache, which="target", eval_batch=eval_batch, max_scenarios=max_eval)
        x0s = evaluate_state_pbl(cache, which="x0", eval_batch=eval_batch, max_scenarios=max_eval)
        gt_x0[name] = {"ground_truth": gt, "x0_init": x0s}
        _print_pbl_block(f"  {name}  GT ", gt)
        _print_pbl_block(f"  {name}  x0 ", x0s)
    results["gt_and_x0_pbl"] = gt_x0
    train_x0 = gt_x0.get("train_N", {}).get("x0_init", {})
    print(
        f"[piggn-diag] NOTE: train_N x0 PBL mean={train_x0.get('pbl_mean', float('nan')):.6g} "
        f"(logged train_PBL often stagnates near ~0.76 — compare to this)",
        flush=True,
    )

    # Load model (checkpoint if present, else random - still useful for grad/accum/overfit).
    model = PiGnnGritV10(PiGnnGritConfig()).to(device_t)
    ckpt_info = checkpoint_compatibility(
        out_dir,
        fraction=fraction,
        batch_size=batch_size,
        micro_batch=micro_batch,
        lambda_physics=lambda_physics,
        device=device_t,
        seed=seed,
    )
    print("\n=== (8) Checkpoint compatibility ===", flush=True)
    print(json.dumps(ckpt_info, indent=2), flush=True)
    results["checkpoint"] = ckpt_info
    if ckpt_info.get("load_ok") and ckpt_info.get("last_pt"):
        last_path = Path(ckpt_info["last_pt"])
        try:
            payload = torch.load(last_path, map_location=device_t, weights_only=False)
        except TypeError:
            payload = torch.load(last_path, map_location=device_t)
        model.load_state_dict(payload["model"])
        print(
            f"[piggn-diag] loaded {last_path} epoch={payload.get('epoch')} "
            f"val_pbl={payload.get('val_pbl_mean')}",
            flush=True,
        )
    else:
        print(
            "[piggn-diag] no compatible checkpoint - using freshly initialized weights "
            "(pred metrics will NOT match your trained epoch-21 run)",
            flush=True,
        )

    # ---- 3: supervised + raw errors on validation (selection split) ----
    print("\n=== (3) Supervised losses + unnormalized errors (valid_N) ===", flush=True)
    err_val = supervised_and_raw_errors(
        model, val_cache, scales=scales, eval_batch=eval_batch, max_scenarios=max_eval
    )
    print(json.dumps(err_val, indent=2), flush=True)
    results["supervised_valid"] = err_val

    # ---- 7: per-type PBL on validation predictions ----
    print("\n=== (7) Pred PBL by bus type + worst buses (valid_N) ===", flush=True)
    by_type = evaluate_pred_pbl_by_type(
        model, val_cache, eval_batch=eval_batch, max_scenarios=max_eval, top_k=15
    )
    _print_pbl_block("  overall", by_type["overall"])
    for tname, st in by_type["by_type"].items():
        _print_pbl_block(f"  {tname:5s}", st)
    print("  worst buses:", flush=True)
    for row in by_type["worst_buses"][:10]:
        print(
            f"    bus={row['bus']:3d} type={row['type']:5s} "
            f"pbl={row['pbl']:.6g} dP={row['dP']:.4g} dQ={row['dQ']:.4g}",
            flush=True,
        )
    results["pred_pbl_by_type_valid"] = by_type

    # Also GT per-type on one valid batch for reference (physics of solution by type).
    print("\n=== (7b) Ground-truth PBL by bus type (valid_N, pooled buses) ===", flush=True)
    gt_type_vals: dict[str, list[float]] = {k: [] for k in ("PQ", "PV", "Slack")}
    n_gt = int(val_cache.split.count) if max_eval is None else min(int(val_cache.split.count), max_eval)
    with torch.no_grad():
        for static, _x0, target in val_cache.iter_same_topo_batches(np.arange(n_gt), eval_batch):
            per_bus = pbl_per_bus(nodal_power_residual(target, static.ybus))
            types = static.types.cpu().numpy()
            for b in range(per_bus.shape[0]):
                row = per_bus[b].cpu().numpy()
                for t, name in TYPE_NAMES.items():
                    m = types == t
                    if m.any():
                        gt_type_vals[name].extend(row[m].tolist())
    gt_by_type = {k: _pbl_pool(torch.tensor(v)) for k, v in gt_type_vals.items() if v}
    for tname, st in gt_by_type.items():
        _print_pbl_block(f"  GT {tname:5s}", st)
    results["gt_pbl_by_type_valid"] = gt_by_type

    # ---- 4b: train vs eval physics on identical frozen prediction ----
    print("\n=== (4b) Train-vs-eval physics consistency (frozen prediction) ===", flush=True)
    consistency = train_eval_physics_consistency(model, train_cache, scenario_index=0)
    print(json.dumps(consistency, indent=2), flush=True)
    results["train_eval_physics_consistency"] = consistency

    # ---- 4c: physics autograd vs finite-difference (state + params) ----
    # Prefer a MATPOWER case57 graph so this runs even if PFΔ parquet is flaky;
    # also re-check on the first train scenario when available.
    print("\n=== (4c) Physics gradient FD verification (A) ===", flush=True)
    print(
        "  Context: if section (6) physics_only overfit drives L_phys/pred_pbl down, "
        "physics grads are already usable; FD below is confirmatory.",
        flush=True,
    )
    phys_grad_reports: dict[str, Any] = {
        "prior_evidence_note": (
            "physics_only single-scenario overfit that lowers L_phys and pred_pbl "
            "strongly supports usable dL_phys/dTheta (no silent detach). "
            "FD checks confirm autograd vs finite differences on state and params."
        ),
    }
    try:
        mpc_graph = matpower_case57_graph(device=device_t)
        print("  -- MATPOWER case57 (solved) --", flush=True)
        phys_grad_reports["matpower_case57"] = run_physics_gradient_verification(model, mpc_graph)
        print_physics_grad_report(phys_grad_reports["matpower_case57"])
    except Exception as exc:  # noqa: BLE001
        phys_grad_reports["matpower_case57"] = {"error": str(exc), "overall_pass": False}
        print(f"  MATPOWER case57 FD check failed: {exc}", flush=True)
    try:
        g_train0 = train_cache.graph_at(0)
        print("  -- train scenario 0 --", flush=True)
        phys_grad_reports["train_scenario_0"] = run_physics_gradient_verification(model, g_train0)
        print_physics_grad_report(phys_grad_reports["train_scenario_0"])
    except Exception as exc:  # noqa: BLE001
        phys_grad_reports["train_scenario_0"] = {"error": str(exc), "overall_pass": False}
        print(f"  train scenario-0 FD check failed: {exc}", flush=True)
    results["physics_gradient_fd"] = phys_grad_reports

    # ---- 4 + 5: gradients + accumulation ----
    print("\n=== (4)+(5) Gradient norms / cosine / micro-batch check (train batch) ===", flush=True)
    grads = gradient_diagnostics(
        model,
        train_cache,
        lambda_physics=lambda_physics,
        scales=scales,
        batch_size=batch_size,
        micro_batch=micro_batch,
        seed=seed,
    )
    print(json.dumps(grads, indent=2), flush=True)
    results["gradients"] = grads

    # ---- 5b: micro-batch in full precision (no autocast) ----
    print("\n=== (5b) Micro-batch grad check full precision (no autocast) ===", flush=True)
    try:
        mb_fp = microbatch_grad_full_precision(
            model,
            train_cache,
            lambda_physics=lambda_physics,
            scales=scales,
            batch_size=min(batch_size, 16),
            micro_batch=min(micro_batch, 8),
            dtypes=(torch.float32, torch.float64),
            seed=seed,
        )
        results["microbatch_full_precision"] = mb_fp
        print(json.dumps(mb_fp.get("verdict", {}), indent=2), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"  microbatch full-precision check failed: {exc}", flush=True)
        results["microbatch_full_precision"] = {"error": str(exc)}

    # ---- 6: single-scenario overfit (full convergence curves) ----
    if not skip_overfit:
        print("\n=== (6) Single-scenario overfitting (full curves → JSON) ===", flush=True)
        overfit = single_scenario_overfit(
            train_cache,
            device=device_t,
            scales=scales,
            lambda_physics=lambda_physics,
            steps=overfit_steps,
            scenario_index=0,
            log_every=overfit_log_every,
        )
        results["overfit"] = overfit
        overfit_path = diag_dir / "overfit_curves.json"
        overfit_path.write_text(json.dumps(overfit, indent=2), encoding="utf-8")
        print(f"  wrote {overfit_path.resolve()}", flush=True)
        for mode, payload in overfit["modes"].items():
            fin = payload["final"]
            print(
                f"  {mode}: final L_sup={fin.get('L_sup')} L_phys={fin.get('L_phys_mse')} "
                f"pred_pbl={fin.get('pred_pbl')} (target_pbl={fin.get('target_pbl')})",
                flush=True,
            )
        phys_hist = overfit.get("modes", {}).get("physics_only", {}).get("history", [])
        if phys_hist:
            p0, p1 = phys_hist[0], phys_hist[-1]
            improved = float(p1.get("L_phys_mse", 1e9)) < 0.5 * float(p0.get("L_phys_mse", 0.0) + 1e-12)
            print(
                f"  physics_only grad usability: "
                f"L_phys {p0.get('L_phys_mse'):.4g}->{p1.get('L_phys_mse'):.4g}  "
                f"pred_pbl {p0.get('pred_pbl'):.4g}->{p1.get('pred_pbl'):.4g}  "
                f"usable_grads={improved}",
                flush=True,
            )
            results["physics_only_grads_usable"] = improved
    else:
        results["overfit"] = None

    # ---- 9: average-solution / variability across operating points ----
    print("\n=== (9) Average-solution / variability (gamma, corr) on valid_N ===", flush=True)
    print(
        "  gamma = Std_m(pred) / (Std_m(target)+eps) per (bus, unknown). "
        "Low gamma + low corr with pred_pbl~x0_pbl while pred!=x0 => average/collapsed solution "
        "(not broken physics grads).",
        flush=True,
    )
    try:
        var_report = variability_diagnostic(
            model, val_cache, eval_batch=eval_batch, max_scenarios=max_eval
        )
        print_variability_report(var_report)
        results["variability_valid"] = var_report
    except Exception as exc:  # noqa: BLE001
        print(f"  variability diagnostic failed / skipped: {exc}", flush=True)
        results["variability_valid"] = {"skipped": True, "reason": str(exc)}

    if not skip_extended:
        # ---- 10: mean-correction baseline ----
        print("\n=== (10) Fixed-topology mean-correction baseline ===", flush=True)
        try:
            mc = mean_correction_baseline(
                train_cache,
                val_cache,
                eval_batch=eval_batch,
                max_train=max_eval,
                max_val=max_eval,
            )
            results["mean_correction_baseline"] = mc
            if not mc.get("skipped"):
                val_mc = mc.get("valid_N", {})
                print(
                    f"  valid mean_corr PBL={val_mc.get('mean_correction_pbl_mean'):.6g}  "
                    f"x0={val_mc.get('x0_pbl_mean'):.6g}  gt={val_mc.get('gt_pbl_mean'):.6g}",
                    flush=True,
                )
                print(f"  {mc.get('interpretation')}", flush=True)
            else:
                print(f"  skipped: {mc.get('reason')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  mean-correction failed: {exc}", flush=True)
            results["mean_correction_baseline"] = {"error": str(exc)}

        # Correction magnitudes (pred-x0 vs target-x0) on valid.
        print("\n=== (10b) Correction magnitudes (valid_N) ===", flush=True)
        try:
            cm = correction_magnitudes(
                model, val_cache, eval_batch=eval_batch, max_scenarios=max_eval
            )
            results["correction_magnitudes_valid"] = cm
            print(
                f"  median ||pred-x0||/||target-x0|| = "
                f"{cm['overall_unknown_l2']['ratio_pred_over_true_l2']['median']:.4g}  "
                f"under_correction={cm.get('under_correction_suspicion')}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  correction magnitudes failed: {exc}", flush=True)
            results["correction_magnitudes_valid"] = {"error": str(exc)}

        # ---- 11: direct no-NN physics opt ----
        print("\n=== (11) Direct no-NN physics optimization (train scenario 0) ===", flush=True)
        try:
            g0 = train_cache.graph_at(0)
            dpo = direct_physics_optimize(
                g0, steps=direct_phys_steps, lr=5e-3, init="x0", seed=seed
            )
            results["direct_physics_opt"] = dpo
            dpo_path = diag_dir / "direct_physics_opt.json"
            dpo_path.write_text(json.dumps(dpo, indent=2), encoding="utf-8")
            print(
                f"  L_phys {dpo['before']['L_phys']:.4g}->{dpo['after']['L_phys']:.4g}  "
                f"pbl {dpo['before']['pbl']:.4g}->{dpo['after']['pbl']:.4g}  "
                f"beat_x0={dpo.get('beat_x0_pbl')} near_gt={dpo.get('near_gt_pbl')}",
                flush=True,
            )
            print(f"  wrote {dpo_path.resolve()}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  direct physics opt failed: {exc}", flush=True)
            results["direct_physics_opt"] = {"error": str(exc)}

        # ---- 12: per-variable / per-bus-type breakdowns ----
        print("\n=== (12) Per-variable / per-bus-type grad norms + errors + PBL ===", flush=True)
        try:
            br = per_type_variable_breakdowns(
                model,
                train_cache,
                scales=scales,
                batch_size=min(batch_size, 32),
                seed=seed,
            )
            results["per_type_variable_breakdown"] = br
            print(json.dumps(br.get("grad_norm_ratios", {}), indent=2), flush=True)
            print(f"  pbl_by_bus_type: {br.get('pbl_by_bus_type')}", flush=True)
            print(f"  mae_by_unknown_variable: {br.get('mae_by_unknown_variable')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  per-type breakdown failed: {exc}", flush=True)
            results["per_type_variable_breakdown"] = {"error": str(exc)}
    else:
        results["mean_correction_baseline"] = None
        results["direct_physics_opt"] = None
        results["per_type_variable_breakdown"] = None

    path = diag_dir / "diagnostics_report.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[piggn-diag] wrote {path.resolve()}", flush=True)
    print(
        "[piggn-diag] selection reminder: use valid_N PBL / supervised metrics, not test.",
        flush=True,
    )
    print(
        "[piggn-diag] collapse read: if (9) median gamma<<1 and median corr~0 while "
        "(4c)/(6) say physics grads OK, training is fitting an average OP-insensitive state "
        "(PBL floor near x0), not a graph-break in L_phys.",
        flush=True,
    )
    print(
        "[piggn-diag] JSON keys: gt_and_x0_pbl, supervised_valid, gradients, "
        "microbatch_full_precision, overfit, variability_valid, mean_correction_baseline, "
        "correction_magnitudes_valid, direct_physics_opt, per_type_variable_breakdown, "
        "physics_gradient_fd, pred_pbl_by_type_valid, checkpoint.",
        flush=True,
    )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="PI-GNN–GRIT Task 1.1 diagnostics (no arch changes)")
    p.add_argument("--data-fraction", type=float, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("PIGGN_BATCH_SIZE", "128")))
    p.add_argument("--micro-batch", type=int, default=int(os.environ.get("PIGGN_MICRO_BATCH", "64")))
    p.add_argument(
        "--lambda-physics",
        type=float,
        default=float(os.environ.get("PIGGN_LAMBDA_PHYS", "1.0")),
    )
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--max-eval", type=int, default=None, help="Cap scenarios per split (smoke)")
    p.add_argument("--overfit-steps", type=int, default=300)
    p.add_argument(
        "--overfit-log-every",
        type=int,
        default=1,
        help="Record every N steps into overfit history (1 = full curve)",
    )
    p.add_argument("--direct-phys-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-overfit", action="store_true")
    p.add_argument("--skip-extended", action="store_true", help="Skip mean-corr / direct-opt / per-type")
    p.add_argument("--skip-test", action="store_true", help="Skip N/N-1/N-2/C2I GT/x0 PBL")
    args = p.parse_args()
    if args.data_fraction is not None:
        os.environ["PIGGN_DATA_FRACTION"] = str(args.data_fraction)
    run_diagnostics(
        out_dir=args.out,
        fraction=args.data_fraction,
        device=args.device,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        lambda_physics=args.lambda_physics,
        eval_batch=args.eval_batch,
        max_eval=args.max_eval,
        overfit_steps=args.overfit_steps,
        overfit_log_every=args.overfit_log_every,
        seed=args.seed,
        skip_overfit=args.skip_overfit,
        skip_extended=args.skip_extended,
        skip_test=args.skip_test,
        direct_phys_steps=args.direct_phys_steps,
    )


if __name__ == "__main__":
    main()
