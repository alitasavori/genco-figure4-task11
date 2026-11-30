"""Physics-gradient and average-solution diagnostics for PI-GNN Task 1.1.

Architecture / RPE / training hyperparameters are untouched. These helpers only
verify:
  A) autograd vs finite-difference for ``power_physics_loss`` w.r.t. state and
     parameters (encode -> layers -> decode -> assembled pred)
  B) prediction variability across operating points (collapse / average solution)
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK, PowerFlowGraph
from piggn_grit_v10.losses import power_physics_loss, power_residuals
from piggn_grit_v10.metrics import nodal_power_residual
from piggn_grit_v10.model import PiGnnGritV10

# Unknown slots the decoder is allowed to change (and that affect physics).
UNKNOWN_SLOTS: dict[int, tuple[int, ...]] = {
    TYPE_PQ: (2, 3),  # V, theta
    TYPE_PV: (1, 3),  # Q, theta
    TYPE_SLACK: (0, 1),  # P, Q
}
# Specified / known slots copied from x0 (decoder must not overwrite).
KNOWN_SLOTS: dict[int, tuple[int, ...]] = {
    TYPE_PQ: (0, 1),  # P, Q
    TYPE_PV: (0, 2),  # P, V
    TYPE_SLACK: (2, 3),  # V, theta
}
SLOT_NAMES = {0: "P", 1: "Q", 2: "V", 3: "theta"}
TYPE_NAMES = {TYPE_PQ: "PQ", TYPE_PV: "PV", TYPE_SLACK: "Slack"}

# Variability unknowns reported for B.
VARIABILITY_UNKNOWNS: list[tuple[str, int, int]] = [
    ("PQ_V", TYPE_PQ, 2),
    ("PQ_theta", TYPE_PQ, 3),
    ("PV_Q", TYPE_PV, 1),
    ("PV_theta", TYPE_PV, 3),
    ("Slack_P", TYPE_SLACK, 0),
    ("Slack_Q", TYPE_SLACK, 1),
]


def unknown_mask(types: torch.Tensor) -> torch.Tensor:
    """Boolean mask ``(N, 4)`` True on decoder unknowns."""
    n = types.shape[0]
    mask = torch.zeros((n, 4), dtype=torch.bool, device=types.device)
    for t, cols in UNKNOWN_SLOTS.items():
        rows = types == t
        for c in cols:
            mask[rows, c] = True
    return mask


def known_mask(types: torch.Tensor) -> torch.Tensor:
    n = types.shape[0]
    mask = torch.zeros((n, 4), dtype=torch.bool, device=types.device)
    for t, cols in KNOWN_SLOTS.items():
        rows = types == t
        for c in cols:
            mask[rows, c] = True
    return mask


def _rel_err(a: float, b: float, *, atol: float = 1e-8) -> float:
    denom = max(abs(a), abs(b), atol)
    return abs(a - b) / denom


def _summarize_arr(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "median": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "frac_lt_0p1": float("nan"),
            "frac_lt_0p5": float("nan"),
            "frac_gt_0p9": float("nan"),
        }
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "frac_lt_0p1": float(np.mean(arr < 0.1)),
        "frac_lt_0p5": float(np.mean(arr < 0.5)),
        "frac_gt_0p9": float(np.mean(arr > 0.9)),
    }


def inspect_physics_graph_code() -> dict[str, Any]:
    """Static notes on residual / decode paths (no detach found in training path)."""
    findings: list[str] = []
    residual_src = inspect.getsource(power_residuals)
    if ".detach(" in residual_src:
        findings.append("BUG: losses.power_residuals contains .detach()")
    else:
        findings.append("OK: losses.power_residuals has no .detach()")
    if "complex64" in residual_src or "torch.complex" in residual_src:
        findings.append(
            "NOTE: training residuals use complex64 + torch.polar / conj; "
            "autograd through complex is expected to be active"
        )
    eval_src = inspect.getsource(nodal_power_residual)
    if ".detach(" in eval_src:
        findings.append("NOTE: metrics.nodal_power_residual has .detach() (eval-only path)")
    else:
        findings.append("OK: metrics.nodal_power_residual has no .detach()")
    if ".double()" in eval_src or "complex128" in eval_src:
        findings.append(
            "NOTE: eval residual casts to float64/complex128 then back to float32; "
            "training L_phys does NOT use this path"
        )
    decode_src = inspect.getsource(PiGnnGritV10.decode)
    if ".detach(" in decode_src:
        findings.append("BUG: model.decode contains .detach()")
    else:
        findings.append("OK: model.decode has no .detach()")
    if "clone()" in decode_src:
        findings.append(
            "OK: decode uses x0.clone() + masked assignment (known slots stay from x0; "
            "unknowns overwritten with decoder outputs - graph should remain connected)"
        )
    encode_src = inspect.getsource(PiGnnGritV10.encode_nodes)
    if ".detach(" in encode_src:
        findings.append("BUG: encode_nodes contains .detach()")
    else:
        findings.append("OK: encode_nodes has no .detach()")
    return {
        "findings": findings,
        "graph_break_detected": any(f.startswith("BUG:") for f in findings),
    }


def fd_grad_component(
    loss_fn,
    x: torch.Tensor,
    index: tuple[int, ...],
    *,
    eps: float,
) -> float:
    """Central finite difference of scalar ``loss_fn(x)`` w.r.t. one entry of ``x``."""
    # Work on a detached copy so we do not disturb the caller's graph.
    base = x.detach().clone()
    idx = index
    plus = base.clone()
    minus = base.clone()
    plus[idx] = plus[idx] + eps
    minus[idx] = minus[idx] - eps
    with torch.no_grad():
        lp = float(loss_fn(plus))
        lm = float(loss_fn(minus))
    return (lp - lm) / (2.0 * eps)


def check_physics_grad_wrt_state(
    x_hat: torch.Tensor,
    ybus: torch.Tensor,
    types: torch.Tensor,
    *,
    eps: float = 1e-3,
    max_unknown_checks: int = 48,
    max_known_checks: int = 16,
    rel_tol: float = 5e-2,
    abs_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare autograd vs FD for ``∂L_phys / ∂X̂`` on unknown (and sample known) slots."""
    if x_hat.dim() != 2:
        raise ValueError("expect single-scenario state (N, 4)")
    x = x_hat.detach().float().clone().requires_grad_(True)
    loss = power_physics_loss(x, ybus)
    (g_auto,) = torch.autograd.grad(loss, x, retain_graph=False, create_graph=False)

    def loss_fn(state: torch.Tensor) -> torch.Tensor:
        return power_physics_loss(state, ybus)

    u_mask = unknown_mask(types)
    k_mask = known_mask(types)
    unknown_idx = list(zip(*torch.nonzero(u_mask, as_tuple=True)))
    known_idx = list(zip(*torch.nonzero(k_mask, as_tuple=True)))
    # Prefer diverse buses: shuffle deterministically by flat index order then subsample.
    unknown_idx = unknown_idx[: max(1, int(max_unknown_checks))]
    known_idx = known_idx[: max(1, int(max_known_checks))]

    def _check_list(indices: list[tuple[torch.Tensor, ...]], label: str) -> dict[str, Any]:
        rows = []
        n_pass = 0
        max_rel = 0.0
        for bus_t, col_t in indices:
            bus, col = int(bus_t), int(col_t)
            auto_v = float(g_auto[bus, col])
            fd_v = fd_grad_component(loss_fn, x, (bus, col), eps=eps)
            rel = _rel_err(auto_v, fd_v, atol=abs_tol)
            ok = (abs(auto_v - fd_v) <= abs_tol) or (rel <= rel_tol)
            n_pass += int(ok)
            max_rel = max(max_rel, rel)
            rows.append(
                {
                    "bus": bus,
                    "slot": SLOT_NAMES[col],
                    "type": TYPE_NAMES.get(int(types[bus]), str(int(types[bus]))),
                    "autograd": auto_v,
                    "fd": fd_v,
                    "rel_err": rel,
                    "pass": ok,
                }
            )
        return {
            "label": label,
            "n_checked": len(rows),
            "n_pass": n_pass,
            "pass_rate": float(n_pass) / max(len(rows), 1),
            "max_rel_err": max_rel,
            "pass": n_pass == len(rows) and len(rows) > 0,
            "samples": rows[:8],  # keep report small
        }

    unk = _check_list(unknown_idx, "unknowns (PQ V/th, PV Q/th, Slack P/Q)")
    kn = _check_list(known_idx, "known/specified slots (physics still depends on them)")
    # Known slots should typically have non-zero physics grads (except pathological cases).
    known_grad_norm = float(g_auto[k_mask].norm()) if k_mask.any() else 0.0
    unknown_grad_norm = float(g_auto[u_mask].norm()) if u_mask.any() else 0.0
    return {
        "L_phys": float(loss.detach()),
        "eps": eps,
        "rel_tol": rel_tol,
        "abs_tol": abs_tol,
        "grad_norm_unknown": unknown_grad_norm,
        "grad_norm_known": known_grad_norm,
        "unknown_fd_check": unk,
        "known_fd_check": kn,
        "pass": bool(unk["pass"] and kn["pass"]),
        "note": (
            "Known-slot grads are expected non-zero for L_phys(X); decoder must still "
            "leave those slots equal to x0 (checked separately)."
        ),
    }


def check_decode_known_slots(
    model: PiGnnGritV10,
    graph: PowerFlowGraph,
) -> dict[str, Any]:
    """Confirm assembled pred keeps specified slots identical to x0 (no overwrite)."""
    model.eval()
    with torch.no_grad():
        pred = model(graph)
    types = graph.types
    x0 = graph.x0
    checks = []
    all_ok = True
    for t, cols in KNOWN_SLOTS.items():
        rows = types == t
        if not rows.any():
            continue
        for c in cols:
            max_abs = float((pred[rows, c] - x0[rows, c]).abs().max())
            ok = max_abs < 1e-7
            all_ok = all_ok and ok
            checks.append(
                {
                    "type": TYPE_NAMES[t],
                    "slot": SLOT_NAMES[c],
                    "max_abs_diff_vs_x0": max_abs,
                    "pass": ok,
                }
            )
    return {"pass": all_ok, "checks": checks}


def _inflate_near_zero_decoder_heads(model: PiGnnGritV10, *, target_std: float = 1e-2) -> dict[str, Any]:
    """Temporarily inflate near-zero final decoder Linears for FD conditioning.

    Zero-init (std~1e-4) is correct for training (pred≈x0) but makes
    ``∂L/∂h ≈ Wᵀ ∂L/∂out`` tiny, so central FD on early params is ill-conditioned.
    Inflating only for the FD probe does not change the training init contract.
    """
    info: dict[str, Any] = {"inflated": False, "modules": []}
    backups: list[tuple[nn.Parameter, torch.Tensor]] = []
    for name in ("dec_pq", "dec_pv", "dec_slack"):
        mod = getattr(model, name, None)
        if mod is None or not hasattr(mod, "net"):
            continue
        last = mod.net[-1] if hasattr(mod.net, "__getitem__") else None
        if not isinstance(last, nn.Linear):
            continue
        w = last.weight
        cur = float(w.detach().std())
        if cur < 0.5 * target_std:
            backups.append((w, w.detach().clone()))
            with torch.no_grad():
                scale = target_std / max(cur, 1e-12)
                w.mul_(scale)
            info["modules"].append({"name": name, "std_before": cur, "scale": scale})
            info["inflated"] = True
    info["_backups"] = backups
    return info


def _restore_decoder_head_backups(info: dict[str, Any]) -> None:
    for param, data in info.get("_backups") or []:
        with torch.no_grad():
            param.copy_(data)


def check_physics_grad_wrt_params(
    model: PiGnnGritV10,
    graph: PowerFlowGraph,
    *,
    eps: float = 1e-4,
    n_param_fd: int = 6,
    rel_tol: float = 8e-2,
    abs_tol: float = 1e-4,
    inflate_near_zero_decoder: bool = True,
) -> dict[str, Any]:
    """Autograd ``∂L_phys/∂Θ`` through full model + FD spot-check on a few parameters."""
    inflate_info = (
        _inflate_near_zero_decoder_heads(model) if inflate_near_zero_decoder else {"inflated": False}
    )
    model.train()
    model.zero_grad(set_to_none=True)
    pred = model(graph)
    # Ensure decode did not break the graph for unknowns.
    try:
        if not pred.requires_grad:
            return {
                "pass": False,
                "graph_break": True,
                "error": "pred.requires_grad is False after forward - silent detach in encode/decode",
                "decoder_heads_inflated_for_fd": bool(inflate_info.get("inflated")),
            }
        l_phys = power_physics_loss(pred, graph.ybus)
        l_phys.backward()

        module_norms: dict[str, float] = {}
        nonzero_params = 0
        total_params = 0
        named: list[tuple[str, nn.Parameter]] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            total_params += 1
            named.append((name, p))
            g = p.grad
            nrm = float(g.detach().norm()) if g is not None else 0.0
            # Aggregate by top-level module.
            top = name.split(".")[0]
            module_norms[top] = module_norms.get(top, 0.0) + nrm
            if g is not None and float(g.abs().sum()) > 0.0:
                nonzero_params += 1

        # FD spot-check: prefer large-|grad| entries in decode / encode / first layer.
        fd_rows = []
        candidates: list[tuple[float, str, nn.Parameter, int]] = []
        for name, p in named:
            if p.grad is None or float(p.grad.abs().sum()) == 0.0:
                continue
            if not any(k in name for k in ("dec_", "enc_", "layers.0")):
                continue
            flat_g = p.grad.detach().reshape(-1)
            flat_idx = int(torch.argmax(flat_g.abs()).item())
            candidates.append((float(flat_g[flat_idx].abs()), name, p, flat_idx))
        candidates.sort(key=lambda t: t[0], reverse=True)
        if not candidates:
            for name, p in named:
                if p.grad is None:
                    continue
                flat_g = p.grad.detach().reshape(-1)
                if float(flat_g.abs().max()) == 0.0:
                    continue
                flat_idx = int(torch.argmax(flat_g.abs()).item())
                candidates.append((float(flat_g[flat_idx].abs()), name, p, flat_idx))
            candidates.sort(key=lambda t: t[0], reverse=True)
        picked = candidates[:n_param_fd]

        for _mag, name, p, flat_idx in picked:
            auto_v = float(p.grad.detach().reshape(-1)[flat_idx])
            # Central FD on that scalar parameter (float64 loss for stability).
            with torch.no_grad():
                flat = p.data.reshape(-1)
                orig = float(flat[flat_idx])
                flat[flat_idx] = orig + eps
                lp = float(power_physics_loss(model(graph), graph.ybus).double())
                flat[flat_idx] = orig - eps
                lm = float(power_physics_loss(model(graph), graph.ybus).double())
                flat[flat_idx] = orig
            fd_v = (lp - lm) / (2.0 * eps)
            rel = _rel_err(auto_v, fd_v, atol=abs_tol)
            ok = (abs(auto_v - fd_v) <= abs_tol) or (rel <= rel_tol)
            fd_rows.append(
                {
                    "param": name,
                    "flat_index": flat_idx,
                    "autograd": auto_v,
                    "fd": fd_v,
                    "rel_err": rel,
                    "pass": ok,
                }
            )

        n_fd_pass = sum(1 for r in fd_rows if r["pass"])
        params_nonzero = nonzero_params > 0
        dec_ok = all(module_norms.get(k, 0.0) > 0.0 for k in ("dec_pq", "dec_pv", "dec_slack"))
        enc_ok = all(module_norms.get(k, 0.0) > 0.0 for k in ("enc_pq", "enc_pv", "enc_slack"))
        layers_ok = module_norms.get("layers", 0.0) > 0.0
        fd_pass = (n_fd_pass == len(fd_rows)) and len(fd_rows) > 0
        return {
            "L_phys": float(l_phys.detach()),
            "pred_requires_grad": True,
            "n_params_with_grad": nonzero_params,
            "n_params_total": total_params,
            "physics_param_grads_nonzero": params_nonzero,
            "module_grad_norms": module_norms,
            "decoder_grads_nonzero": dec_ok,
            "encoder_grads_nonzero": enc_ok,
            "layer_grads_nonzero": layers_ok,
            "param_fd_checks": fd_rows,
            "param_fd_pass_rate": float(n_fd_pass) / max(len(fd_rows), 1),
            "eps": eps,
            "rel_tol": rel_tol,
            "decoder_heads_inflated_for_fd": bool(inflate_info.get("inflated")),
            "decoder_inflate_detail": {
                k: v for k, v in inflate_info.items() if k != "_backups"
            },
            "pass": bool(params_nonzero and dec_ok and enc_ok and layers_ok and fd_pass),
            "graph_break": False,
        }
    finally:
        _restore_decoder_head_backups(inflate_info)


def run_physics_gradient_verification(
    model: PiGnnGritV10,
    graph: PowerFlowGraph,
    *,
    state_eps: float = 1e-3,
    param_eps: float = 1e-4,
) -> dict[str, Any]:
    """Full A-suite: code inspect + ∂L/∂X̂ FD + decode knowns + ∂L/∂Θ FD."""
    code = inspect_physics_graph_code()
    # Use a non-solution state so gradients are well-conditioned (x0 or model pred).
    model.eval()
    with torch.no_grad():
        pred0 = model(graph).detach()
    # Mix x0 and pred so we are away from both flat minima and exact PF solution.
    state = 0.5 * graph.x0.detach() + 0.5 * pred0
    # Keep known slots exactly as in x0 (matches assembled-pred convention).
    km = known_mask(graph.types)
    state = state.clone()
    state[km] = graph.x0.detach()[km]

    state_check = check_physics_grad_wrt_state(
        state, graph.ybus, graph.types, eps=state_eps
    )
    known_decode = check_decode_known_slots(model, graph)
    param_check = check_physics_grad_wrt_params(model, graph, eps=param_eps)

    overall = bool(
        (not code["graph_break_detected"])
        and state_check["pass"]
        and known_decode["pass"]
        and param_check["pass"]
    )
    return {
        "overall_pass": overall,
        "code_inspect": code,
        "dLphys_dXhat": state_check,
        "decode_known_slots": known_decode,
        "dLphys_dTheta": param_check,
        "verdict": (
            "Physics autograd matches FD and flows into parameters"
            if overall
            else "Physics gradient verification FAILED - see component pass flags"
        ),
    }


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def variability_diagnostic(
    model: PiGnnGritV10,
    cache,
    *,
    eval_batch: int = 64,
    max_scenarios: int | None = None,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """γ = Std_m(pred) / (Std_m(true)+eps) and Pearson corr per (bus, unknown).

    Low γ and corr near 0 indicate an average / collapsed solution across operating points.
    """
    model.eval()
    n = int(cache.split.count)
    if max_scenarios is not None:
        n = min(n, int(max_scenarios))
    if n < 2:
        return {
            "skipped": True,
            "reason": f"need >=2 scenarios for Std/corr, got n={n}",
        }

    # Collect pred/target stacks per unknown family: list of (n_scen, n_bus_of_type).
    # We discover bus indices from the first batch's shared topology.
    first_static = None
    pred_chunks: dict[str, list[np.ndarray]] = {k: [] for k, _, _ in VARIABILITY_UNKNOWNS}
    true_chunks: dict[str, list[np.ndarray]] = {k: [] for k, _, _ in VARIABILITY_UNKNOWNS}

    order = np.arange(n)
    for static, x0, target in cache.iter_same_topo_batches(order, eval_batch):
        if first_static is None:
            first_static = static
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
        for key, tcode, col in VARIABILITY_UNKNOWNS:
            rows = types == tcode
            if not rows.any():
                continue
            # (B, n_type)
            pred_chunks[key].append(pred[:, rows, col].detach().cpu().numpy())
            true_chunks[key].append(target[:, rows, col].detach().cpu().numpy())

    if first_static is None:
        return {"skipped": True, "reason": "empty cache"}

    types_np = first_static.types.cpu().numpy()
    per_unknown: dict[str, Any] = {}
    all_gamma: list[float] = []
    all_corr: list[float] = []

    for key, tcode, col in VARIABILITY_UNKNOWNS:
        if not pred_chunks[key]:
            per_unknown[key] = {"skipped": True, "reason": "no buses of this type"}
            continue
        pred_m = np.concatenate(pred_chunks[key], axis=0)  # (M, n_type)
        true_m = np.concatenate(true_chunks[key], axis=0)
        if pred_m.shape[0] < 2:
            per_unknown[key] = {"skipped": True, "reason": "need >=2 scenarios"}
            continue
        std_pred = pred_m.std(axis=0)
        std_true = true_m.std(axis=0)
        gamma = std_pred / (std_true + eps)
        corrs = np.array(
            [_pearson(pred_m[:, j], true_m[:, j]) for j in range(pred_m.shape[1])],
            dtype=np.float64,
        )
        bus_ids = np.where(types_np == tcode)[0]
        all_gamma.extend(gamma.tolist())
        finite_corr = corrs[np.isfinite(corrs)]
        all_corr.extend(finite_corr.tolist())
        # Worst collapse: smallest gamma
        order_g = np.argsort(gamma)
        worst = [
            {
                "bus": int(bus_ids[j]),
                "gamma": float(gamma[j]),
                "corr": float(corrs[j]) if np.isfinite(corrs[j]) else None,
                "std_pred": float(std_pred[j]),
                "std_true": float(std_true[j]),
            }
            for j in order_g[:5]
        ]
        per_unknown[key] = {
            "n_buses": int(pred_m.shape[1]),
            "n_scenarios": int(pred_m.shape[0]),
            "slot": SLOT_NAMES[col],
            "gamma": _summarize_arr(gamma),
            "pearson_corr": _summarize_arr(finite_corr),
            "frac_corr_nan": float(np.mean(~np.isfinite(corrs))),
            "worst_collapse_buses": worst,
        }

    gamma_all = np.asarray(all_gamma, dtype=np.float64)
    corr_all = np.asarray(all_corr, dtype=np.float64)
    interpretation = (
        "gamma << 1 => predictions less variable than truth (collapse / average solution). "
        "corr near 0 => not tracking operating-point changes; corr near 1 => tracks well. "
        "Given Colab: pred!=x0 but pred_pbl~x0_pbl, physics_only overfit works, and "
        "||g_phys||/||g_sup||<<1 with mild negative cosine -- low gamma+low corr on "
        "valid_N implicates an OP-insensitive average solution (not broken physics grads)."
    )
    return {
        "skipped": False,
        "eps": eps,
        "n_scenarios": n,
        "per_unknown": per_unknown,
        "gamma_all_unknowns": _summarize_arr(gamma_all),
        "pearson_corr_all_unknowns": _summarize_arr(corr_all),
        "suspicion_average_solution": bool(
            gamma_all.size > 0
            and float(np.median(gamma_all)) < 0.3
            and (corr_all.size == 0 or float(np.nanmedian(corr_all)) < 0.3)
        ),
        "interpretation": interpretation,
    }


def print_physics_grad_report(report: dict[str, Any]) -> None:
    print(f"  verdict: {report.get('verdict')}", flush=True)
    print(f"  overall_pass: {report.get('overall_pass')}", flush=True)
    code = report.get("code_inspect", {})
    for line in code.get("findings", []):
        print(f"  [code] {line}", flush=True)
    st = report.get("dLphys_dXhat", {})
    unk = st.get("unknown_fd_check", {})
    kn = st.get("known_fd_check", {})
    print(
        f"  dL_phys/dXhat: L_phys={st.get('L_phys')}  "
        f"unknown_pass={unk.get('pass')} ({unk.get('n_pass')}/{unk.get('n_checked')}, "
        f"max_rel={unk.get('max_rel_err')})  "
        f"known_pass={kn.get('pass')} ({kn.get('n_pass')}/{kn.get('n_checked')})",
        flush=True,
    )
    dec = report.get("decode_known_slots", {})
    print(f"  decode known slots preserved: {dec.get('pass')}", flush=True)
    th = report.get("dLphys_dTheta", {})
    print(
        f"  dL_phys/dTheta: nonzero_params={th.get('n_params_with_grad')}/{th.get('n_params_total')}  "
        f"dec={th.get('decoder_grads_nonzero')} enc={th.get('encoder_grads_nonzero')} "
        f"layers={th.get('layer_grads_nonzero')}  "
        f"fd_pass_rate={th.get('param_fd_pass_rate')}  pass={th.get('pass')}",
        flush=True,
    )
    for row in th.get("param_fd_checks", [])[:6]:
        print(
            f"    FD {row['param']}[{row['flat_index']}]: "
            f"auto={row['autograd']:.6g} fd={row['fd']:.6g} "
            f"rel={row['rel_err']:.3g} pass={row['pass']}",
            flush=True,
        )


def print_variability_report(report: dict[str, Any]) -> None:
    if report.get("skipped"):
        print(f"  skipped: {report.get('reason')}", flush=True)
        return
    g = report.get("gamma_all_unknowns", {})
    c = report.get("pearson_corr_all_unknowns", {})
    print(
        f"  scenarios={report.get('n_scenarios')}  "
        f"gamma mean/median/p10/p90="
        f"{g.get('mean'):.4g}/{g.get('median'):.4g}/{g.get('p10'):.4g}/{g.get('p90'):.4g}  "
        f"frac(gamma<0.1)={g.get('frac_lt_0p1'):.3g}  frac(gamma<0.5)={g.get('frac_lt_0p5'):.3g}",
        flush=True,
    )
    print(
        f"  corr  mean/median/p10/p90="
        f"{c.get('mean'):.4g}/{c.get('median'):.4g}/{c.get('p10'):.4g}/{c.get('p90'):.4g}  "
        f"frac(corr>0.9)={c.get('frac_gt_0p9'):.3g}",
        flush=True,
    )
    print(
        f"  suspicion_average_solution: {report.get('suspicion_average_solution')}",
        flush=True,
    )
    print(f"  note: {report.get('interpretation')}", flush=True)
    for key, payload in report.get("per_unknown", {}).items():
        if payload.get("skipped"):
            print(f"  {key}: skipped ({payload.get('reason')})", flush=True)
            continue
        gg = payload["gamma"]
        cc = payload["pearson_corr"]
        print(
            f"  {key}: n_bus={int(payload['n_buses'])}  "
            f"gamma med={gg['median']:.4g}  corr med={cc['median']:.4g}  "
            f"frac(gamma<0.1)={gg['frac_lt_0p1']:.3g}",
            flush=True,
        )


def matpower_case57_graph(device: torch.device | None = None) -> PowerFlowGraph:
    """Solved MATPOWER case57 graph for local FD checks (no PFΔ pack)."""
    from pypower.case57 import case57
    from pypower.runpf import runpf

    from piggn_grit_v10.graph import graph_from_matpower_case

    mpc, ok = runpf(case57())
    if not ok:
        raise RuntimeError("PYPOWER runpf failed on case57")
    return graph_from_matpower_case(mpc, device=device or torch.device("cpu"))
