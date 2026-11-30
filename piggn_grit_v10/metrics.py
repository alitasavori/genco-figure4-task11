"""Power balance loss (PBL) — same definition as ``train_tpgt_task11`` (Task 1.1 reporting)."""

from __future__ import annotations

import torch


def nodal_power_residual(x_hat: torch.Tensor, ybus: torch.Tensor) -> torch.Tensor:
    """Per-bus ``[ΔP, ΔQ]`` in p.u. Shape ``(N, 2)`` or ``(B, N, 2)``."""
    single = x_hat.dim() == 2
    if single:
        x_hat = x_hat.unsqueeze(0)
    v = x_hat[..., 2].double() * torch.exp(1j * x_hat[..., 3].double())
    y = ybus.to(torch.complex128)
    if y.dim() != 2:
        raise ValueError("Ybus must be (N, N) for PBL")
    i_calc = torch.einsum("nm,bm->bn", y, v)
    s_calc = v * i_calc.conj()
    s_hat = torch.complex(x_hat[..., 0].double(), x_hat[..., 1].double())
    residual = torch.stack((s_hat.real - s_calc.real, s_hat.imag - s_calc.imag), dim=-1)
    return residual.squeeze(0).to(torch.float32) if single else residual.to(torch.float32)


def pbl_per_bus(residual: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(residual[..., 0].pow(2) + residual[..., 1].pow(2))


def pbl_stats(x_hat: torch.Tensor, ybus: torch.Tensor) -> dict[str, float]:
    """Mean / max / p95 of per-bus ``sqrt(ΔP²+ΔQ²)`` — matches TPGT ``pbl_stats``."""
    residual = nodal_power_residual(x_hat, ybus)
    per_bus = pbl_per_bus(residual)
    flat = per_bus.reshape(-1)
    return {
        "pbl_mean": float(flat.mean()),
        "pbl_max": float(flat.max()),
        "pbl_p95": float(torch.quantile(flat, 0.95)),
    }


def format_pbl_report(stats: dict[str, float], *, prefix: str = "") -> str:
    p = f"{prefix} " if prefix else ""
    return (
        f"{p}PBL (p.u.): mean={stats['pbl_mean']:.6g}  "
        f"max={stats['pbl_max']:.6g}  p95={stats['pbl_p95']:.6g}"
    )