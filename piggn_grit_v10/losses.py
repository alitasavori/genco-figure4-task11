"""Supervised and physics-informed losses (Version 1.0)."""

from __future__ import annotations

import numpy as np
import torch

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK

# Spec §13 starting guess when train stats are unavailable.
DEFAULT_SUPERVISED_SCALES = {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1}


def angle_wrap_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    d = pred - target
    return torch.atan2(torch.sin(d), torch.cos(d))


def fit_supervised_scales(
    targets: torch.Tensor | np.ndarray,
    types: torch.Tensor | np.ndarray,
    *,
    min_scale: float = 1e-3,
    fallback: dict[str, float] | None = None,
) -> dict[str, float]:
    """Spec §12: ``s_P,s_Q,s_V,s_theta`` from training-data std of unknown slots.

    ``targets`` is ``(N, 4)`` or ``(M, N, 4)`` solved states; ``types`` is ``(N,)``.
    Falls back per-key when a category is missing or std is degenerate.
    """
    fb = dict(fallback or DEFAULT_SUPERVISED_SCALES)
    if isinstance(targets, np.ndarray):
        tgt = torch.as_tensor(targets, dtype=torch.float64)
    else:
        tgt = targets.detach().float().cpu()
    if isinstance(types, np.ndarray):
        typ = torch.as_tensor(types, dtype=torch.long)
    else:
        typ = types.detach().long().cpu()
    if tgt.dim() == 2:
        tgt = tgt.unsqueeze(0)
    # (M, N, 4) → pool over scenarios and buses of each type.
    pq, pv, slack = typ == TYPE_PQ, typ == TYPE_PV, typ == TYPE_SLACK

    def _std(vals: torch.Tensor) -> float:
        if vals.numel() < 2:
            return float("nan")
        return float(vals.std(unbiased=False).clamp_min(0.0))

    s_v = _std(tgt[:, pq, 2].reshape(-1)) if pq.any() else float("nan")
    s_th_parts = []
    if pq.any():
        s_th_parts.append(tgt[:, pq, 3].reshape(-1))
    if pv.any():
        s_th_parts.append(tgt[:, pv, 3].reshape(-1))
    s_th = _std(torch.cat(s_th_parts)) if s_th_parts else float("nan")
    s_q_parts = []
    if pv.any():
        s_q_parts.append(tgt[:, pv, 1].reshape(-1))
    if slack.any():
        s_q_parts.append(tgt[:, slack, 1].reshape(-1))
    s_q = _std(torch.cat(s_q_parts)) if s_q_parts else float("nan")
    s_p = _std(tgt[:, slack, 0].reshape(-1)) if slack.any() else float("nan")

    def _pick(raw: float, key: str) -> float:
        if not (raw == raw) or raw < min_scale:
            return float(fb[key])
        return float(max(raw, min_scale))

    return {
        "P": _pick(s_p, "P"),
        "Q": _pick(s_q, "Q"),
        "V": _pick(s_v, "V"),
        "theta": _pick(s_th, "theta"),
    }


def supervised_loss_components(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    types: torch.Tensor,
    scales: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-type supervised MSE on the two unknowns each decoder predicts.

    Accepts ``(N, 4)`` or same-topology batched ``(B, N, 4)``.
    """
    scales = scales or dict(DEFAULT_SUPERVISED_SCALES)
    s_p, s_q, s_v, s_th = scales["P"], scales["Q"], scales["V"], scales["theta"]
    zero = x_hat.new_tensor(0.0)
    parts: dict[str, torch.Tensor] = {}
    if x_hat.dim() == 3:
        # Flatten batch×bus for type masks (types are shared across the batch).
        b, n, _ = x_hat.shape
        x_hat = x_hat.reshape(b * n, 4)
        x_star = x_star.reshape(b * n, 4)
        types = types.unsqueeze(0).expand(b, n).reshape(b * n)
    pq = types == TYPE_PQ
    pv = types == TYPE_PV
    slack = types == TYPE_SLACK
    if pq.any():
        dv = (x_hat[pq, 2] - x_star[pq, 2]) / s_v
        de = angle_wrap_error(x_hat[pq, 3], x_star[pq, 3]) / s_th
        parts["PQ"] = (dv.pow(2) + de.pow(2)).mean()
    else:
        parts["PQ"] = zero
    if pv.any():
        dq = (x_hat[pv, 1] - x_star[pv, 1]) / s_q
        de = angle_wrap_error(x_hat[pv, 3], x_star[pv, 3]) / s_th
        parts["PV"] = (dq.pow(2) + de.pow(2)).mean()
    else:
        parts["PV"] = zero
    if slack.any():
        dp = (x_hat[slack, 0] - x_star[slack, 0]) / s_p
        dq = (x_hat[slack, 1] - x_star[slack, 1]) / s_q
        parts["Slack"] = (dp.pow(2) + dq.pow(2)).mean()
    else:
        parts["Slack"] = zero
    parts["sup"] = parts["PQ"] + parts["PV"] + parts["Slack"]
    return parts


def supervised_loss(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    types: torch.Tensor,
    scales: dict[str, float] | None = None,
) -> torch.Tensor:
    return supervised_loss_components(x_hat, x_star, types, scales)["sup"]


def power_residuals(x_hat: torch.Tensor, ybus: torch.Tensor) -> torch.Tensor:
    """Per-bus ``[ΔP, ΔQ]`` (same complex power balance as PBL). Shape ``(N, 2)`` or ``(B, N, 2)``.

    Complex voltage uses both magnitude and angle: ``V = |V|∠θ`` via ``torch.polar``.
    Batched injects must be ``I = Y V`` (einsum ``nm,bm->bn``). The previous
    ``nm,bn->bn`` string reuses ``n`` in the output, which is *not* a matmul — it
    computes ``I[b,n] = V[b,n] * sum_m Y[n,m]`` and made batched ``L_phys`` disagree
    with PBL / the single-graph ``Y @ V`` path (D13 GT ``L_phys`` ≫ 0 while PBL → 0).
    """
    y = ybus.to(torch.complex64)
    if x_hat.dim() == 2:
        v = torch.polar(x_hat[:, 2], x_hat[:, 3]).to(torch.complex64)
        i_calc = y @ v
        s_calc = v * i_calc.conj()
        s_hat = torch.complex(x_hat[:, 0], x_hat[:, 1])
        r = s_hat - s_calc
        return torch.stack((r.real, r.imag), dim=-1)
    v = torch.polar(x_hat[..., 2], x_hat[..., 3]).to(torch.complex64)
    # I[b,n] = sum_m Y[n,m] V[b,m]  — same contraction as metrics.nodal_power_residual.
    i_calc = torch.einsum("nm,bm->bn", y, v)
    s_calc = v * i_calc.conj()
    s_hat = torch.complex(x_hat[..., 0], x_hat[..., 1])
    r = s_hat - s_calc
    return torch.stack((r.real, r.imag), dim=-1)


def power_physics_loss(x_hat: torch.Tensor, ybus: torch.Tensor) -> torch.Tensor:
    """Mean squared power residual at every bus (§11.3) — training penalty (MSE).

    Not the same as reported PBL (mean of ``sqrt(ΔP²+ΔQ²)``). Use
    ``power_physics_pbl`` to log the TPGT-comparable quantity.
    """
    r = power_residuals(x_hat, ybus)
    return (r[..., 0].pow(2) + r[..., 1].pow(2)).mean()


def power_physics_pbl(x_hat: torch.Tensor, ybus: torch.Tensor) -> torch.Tensor:
    """Mean per-bus ``sqrt(ΔP²+ΔQ²)`` — same aggregation as reported ``val_PBL``."""
    r = power_residuals(x_hat, ybus)
    return torch.sqrt(r[..., 0].pow(2) + r[..., 1].pow(2)).mean()


def power_physics_loss_balanced(
    x_hat: torch.Tensor,
    ybus: torch.Tensor,
    types: torch.Tensor,
) -> torch.Tensor:
    """A13 — bus-type-balanced ``L_phys`` with equal ω for present types.

    Per-type mean of ``ΔP²+ΔQ²``, then average over types that appear in the
    batch (no div-by-zero). Eval PBL stays the unweighted ``power_physics_pbl``.
    """
    r = power_residuals(x_hat, ybus)
    sq = r[..., 0].pow(2) + r[..., 1].pow(2)
    if x_hat.dim() == 3:
        b, n = x_hat.shape[:2]
        sq = sq.reshape(b * n)
        typ = types.unsqueeze(0).expand(b, n).reshape(b * n)
    else:
        typ = types
    parts: list[torch.Tensor] = []
    for t in (TYPE_PQ, TYPE_PV, TYPE_SLACK):
        m = typ == t
        if m.any():
            parts.append(sq[m].mean())
    if not parts:
        return x_hat.new_tensor(0.0)
    return torch.stack(parts).mean()


def fit_branch_dtheta_scale(
    targets: torch.Tensor | np.ndarray,
    edge_index: torch.Tensor | np.ndarray,
    num_buses: int,
    *,
    min_scale: float = 1e-3,
    fallback: float = 0.1,
) -> float:
    """Train-set std of wrapped branch angle differences (active physical edges)."""
    if isinstance(targets, np.ndarray):
        tgt = torch.as_tensor(targets, dtype=torch.float64)
    else:
        tgt = targets.detach().float().cpu()
    if isinstance(edge_index, np.ndarray):
        ei = torch.as_tensor(edge_index, dtype=torch.long)
    else:
        ei = edge_index.detach().long().cpu()
    if tgt.dim() == 2:
        tgt = tgt.unsqueeze(0)
    recv, send = ei[0], ei[1]
    phys = (recv < num_buses) & (send < num_buses)
    if not phys.any():
        return float(fallback)
    r, s = recv[phys], send[phys]
    dth = angle_wrap_error(tgt[:, r, 3], tgt[:, s, 3]).reshape(-1)
    if dth.numel() < 2:
        return float(fallback)
    raw = float(dth.std(unbiased=False).clamp_min(0.0))
    if not (raw == raw) or raw < min_scale:
        return float(fallback)
    return float(max(raw, min_scale))


def branch_dtheta_loss(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    edge_index: torch.Tensor,
    num_buses: int,
    *,
    scale: float = 0.1,
    gamma: float = 0.1,
) -> torch.Tensor:
    """A12 — branch Δθ supervision with wrap + train scale.

    Active physical branches only (both ends < num_buses); includes
    slack-connected; excludes virtual-ground. ``gamma`` in {0.01, 0.1, 1.0}.
    """
    recv, send = edge_index[0], edge_index[1]
    phys = (recv < num_buses) & (send < num_buses)
    if not phys.any():
        return x_hat.new_tensor(0.0)
    r, s = recv[phys], send[phys]
    if x_hat.dim() == 3:
        d_hat = angle_wrap_error(x_hat[:, r, 3], x_hat[:, s, 3])
        d_star = angle_wrap_error(x_star[:, r, 3], x_star[:, s, 3])
    else:
        d_hat = angle_wrap_error(x_hat[r, 3], x_hat[s, 3])
        d_star = angle_wrap_error(x_star[r, 3], x_star[s, 3])
    err = angle_wrap_error(d_hat, d_star) / max(float(scale), 1e-8)
    return float(gamma) * err.pow(2).mean()


def total_train_loss(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    types: torch.Tensor,
    ybus: torch.Tensor,
    *,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
    balanced_phys: bool = False,
    edge_index: torch.Tensor | None = None,
    num_buses: int | None = None,
    branch_dtheta: bool = False,
    dtheta_scale: float = 0.1,
    gamma_theta: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Compose supervised + physics (+ optional A12/A13) for one named experiment."""
    parts = supervised_loss_components(x_hat, x_star, types, scales)
    if balanced_phys:
        l_phys = power_physics_loss_balanced(x_hat, ybus, types)
    else:
        l_phys = power_physics_loss(x_hat, ybus)
    parts["phys"] = l_phys
    total = parts["sup"] + float(lambda_physics) * l_phys
    if branch_dtheta:
        if edge_index is None or num_buses is None:
            raise ValueError("branch_dtheta requires edge_index and num_buses")
        l_th = branch_dtheta_loss(
            x_hat,
            x_star,
            edge_index,
            int(num_buses),
            scale=float(dtheta_scale),
            gamma=float(gamma_theta),
        )
        parts["dtheta"] = l_th
        total = total + l_th
    else:
        parts["dtheta"] = x_hat.new_tensor(0.0)
    parts["total"] = total
    return parts