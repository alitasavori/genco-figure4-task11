"""Supervised and physics-informed losses (Version 1.0)."""

from __future__ import annotations

import torch

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK


def angle_wrap_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    d = pred - target
    return torch.atan2(torch.sin(d), torch.cos(d))


def supervised_loss_components(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    types: torch.Tensor,
    scales: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Per-type supervised MSE on the two unknowns each decoder predicts.

    Accepts ``(N, 4)`` or same-topology batched ``(B, N, 4)``.
    """
    scales = scales or {"P": 1.0, "Q": 1.0, "V": 1.0, "theta": 1.0}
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
    """Per-bus ``[ΔP, ΔQ]`` (same complex power balance as PBL). Shape ``(N, 2)`` or ``(B, N, 2)``."""
    y = ybus.to(torch.complex64)
    if x_hat.dim() == 2:
        v = torch.polar(x_hat[:, 2], x_hat[:, 3]).to(torch.complex64)
        i_calc = y @ v
        s_calc = v * i_calc.conj()
        s_hat = torch.complex(x_hat[:, 0], x_hat[:, 1])
        r = s_hat - s_calc
        return torch.stack((r.real, r.imag), dim=-1)
    v = torch.polar(x_hat[..., 2], x_hat[..., 3]).to(torch.complex64)
    i_calc = torch.einsum("nm,bn->bn", y, v)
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