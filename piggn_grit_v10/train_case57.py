"""Minimal IEEE-57 training loop for PI-GNN–GRIT v1.0 (load scenarios + synthetic OPs)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from pypower.case57 import case57
from pypower.ext2int import ext2int
from pypower.makeYbus import makeYbus
from pypower.runpf import runpf

from piggn_grit_v10 import (
    PiGnnGritConfig,
    PiGnnGritV10,
    graph_from_matpower_case,
    power_physics_loss,
    supervised_loss,
    supervised_loss_components,
    fit_rpe_norm_stats,
    format_pbl_report,
    pbl_stats,
)


def load_solved_case57() -> list:
    """Reference OP plus small Gaussian load perturbations."""
    samples = []
    base = case57()
    samples.append(("base", base))
    rng = np.random.default_rng(0)
    for k in range(8):
        mpc = case57()
        scale_p = 1.0 + 0.05 * rng.standard_normal()
        scale_q = 1.0 + 0.05 * rng.standard_normal()
        mpc["bus"][:, 2] *= scale_p
        mpc["bus"][:, 3] *= scale_q
        samples.append((f"pert_{k}", mpc))
    out = []
    for name, mpc in samples:
        res, success = runpf(mpc.copy())
        if not success:
            continue
        out.append((name, res))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Train PI-GNN–GRIT v1.0 on IEEE 57")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-physics", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=Path, default=Path("results/piggn_grit_v10_case57"))
    p.add_argument("--rpe-norm", action="store_true", help="Channel-wise normalize RPE from training graphs")
    args = p.parse_args()

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    rpe_norm = None
    if args.rpe_norm:
        from piggn_grit_v10.rpe import compute_spectral_rpe as _rpe

        rpes = []
        for _, mpc in load_solved_case57():
            int_mpc = ext2int(mpc)
            ybus, _, _ = makeYbus(float(int_mpc["baseMVA"]), int_mpc["bus"], int_mpc["branch"])
            rpes.append(_rpe(np.asarray(ybus.todense())))
        rpe_norm = fit_rpe_norm_stats(rpes)

    graphs = []
    for name, mpc in load_solved_case57():
        g = graph_from_matpower_case(mpc, device=device, rpe_norm=rpe_norm)
        int_mpc = ext2int(mpc)
        bus = int_mpc["bus"]
        base_mva = float(int_mpc["baseMVA"])
        from pypower.idx_gen import GEN_BUS, GEN_STATUS, PG, QG

        pg = np.zeros(g.num_buses)
        qg = np.zeros(g.num_buses)
        for row in int_mpc["gen"]:
            if int(row[GEN_STATUS]) <= 0:
                continue
            b = int(row[GEN_BUS])
            pg[b] += row[PG] / base_mva
            qg[b] += row[QG] / base_mva
        pd = bus[:, 2] / base_mva
        qd = bus[:, 3] / base_mva
        g.target[:, 0] = torch.tensor(pg - pd, device=device, dtype=g.target.dtype)
        g.target[:, 1] = torch.tensor(qg - qd, device=device, dtype=g.target.dtype)
        g.target[:, 2] = torch.tensor(bus[:, 7], device=device, dtype=g.target.dtype)
        g.target[:, 3] = torch.tensor(np.deg2rad(bus[:, 8]), device=device, dtype=g.target.dtype)
        graphs.append((name, g))
        print(f"loaded {name}", flush=True)

    cfg = PiGnnGritConfig()
    model = PiGnnGritV10(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scales = {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1}

    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for name, g in graphs:
            opt.zero_grad(set_to_none=True)
            x_hat = model(g)
            parts = supervised_loss_components(x_hat, g.target, g.types, scales)
            l_phys = power_physics_loss(x_hat, g.ybus)
            loss = parts["sup"] + args.lambda_physics * l_phys
            loss.backward()
            opt.step()
            epoch_loss += float(loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            _, g_eval = graphs[0]
            with torch.no_grad():
                pbl = pbl_stats(model(g_eval), g_eval.ybus)
            print(
                f"epoch {epoch}/{args.epochs}  total={epoch_loss / len(graphs):.6g}  "
                f"L_PQ={float(parts['PQ']):.4g} L_PV={float(parts['PV']):.4g} "
                f"L_slack={float(parts['Slack']):.4g} L_phys={float(l_phys):.4g}  "
                f"PBL_mean={pbl['pbl_mean']:.6g}",
                flush=True,
            )

    name0, g0 = graphs[0]
    with torch.no_grad():
        pbl_ref = pbl_stats(g0.target, g0.ybus)
        pbl_hat = pbl_stats(model(g0), g0.ybus)
    print(format_pbl_report(pbl_ref, prefix=f"reference ({name0})"), flush=True)
    print(format_pbl_report(pbl_hat, prefix=f"model ({name0})"), flush=True)

    ckpt = args.out / "last.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt)
    print(f"wrote {ckpt}", flush=True)


if __name__ == "__main__":
    main()