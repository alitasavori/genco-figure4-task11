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