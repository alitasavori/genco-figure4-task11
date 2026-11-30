"""Supervised and physics-informed losses (Version 1.0)."""

from __future__ import annotations

import torch

from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK


def angle_wrap_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    d = pred - target
    return torch.atan2(torch.sin(d), torch.cos(d))


def supervised_loss(
    x_hat: torch.Tensor,
    x_star: torch.Tensor,
    types: torch.Tensor,
    scales: dict[str, float] | None = None,
) -> torch.Tensor:
    """Type-specific supervision on the two unknowns per bus (§12)."""
    scales = scales or {"P": 1.0, "Q": 1.0, "V": 1.0, "theta": 1.0}
    s_p, s_q, s_v, s_th = scales["P"], scales["Q"], scales["V"], scales["theta"]
    loss = x_hat.new_tensor(0.0)
    pq = types == TYPE_PQ
    pv = types == TYPE_PV
    slack = types == TYPE_SLACK
    if pq.any():
        dv = (x_hat[pq, 2] - x_star[pq, 2]) / s_v
        de = angle_wrap_error(x_hat[pq, 3], x_star[pq, 3]) / s_th
        loss = loss + (dv.pow(2) + de.pow(2)).mean()
    if pv.any():
        dq = (x_hat[pv, 1] - x_star[pv, 1]) / s_q
        de = angle_wrap_error(x_hat[pv, 3], x_star[pv, 3]) / s_th
        loss = loss + (dq.pow(2) + de.pow(2)).mean()
    if slack.any():
        dp = (x_hat[slack, 0] - x_star[slack, 0]) / s_p
        dq = (x_hat[slack, 1] - x_star[slack, 1]) / s_q
        loss = loss + (dp.pow(2) + dq.pow(2)).mean()
    return loss


def power_physics_loss(x_hat: torch.Tensor, ybus: torch.Tensor) -> torch.Tensor:
    """Mean squared power residual at every bus (§11.3)."""
    v = torch.polar(x_hat[:, 2], x_hat[:, 3]).to(torch.complex64)
    y = ybus.to(torch.complex64)
    i_calc = y @ v
    s_calc = v * i_calc.conj()
    s_hat = torch.complex(x_hat[:, 0], x_hat[:, 1])
    r = s_hat - s_calc
    return (r.real.pow(2) + r.imag.pow(2)).mean()