"""Train PI-GNN–GRIT v1.0 on PFΔ Task 1.1 IEEE 57 (TPGT-aligned splits and PBL reporting)."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from piggn_grit_v10 import (
    PiGnnGritConfig,
    PiGnnGritV10,
    format_pbl_report,
    power_physics_loss,
    supervised_loss_components,
)
from piggn_grit_v10.task11_data import (
    DEFAULT_LR,
    GraphTopologyCache,
    TEST_CATEGORIES,
    fit_rpe_norm_from_split,
    load_folder_split,
    load_test_category,
    load_training_union,
    parse_data_fraction,
    parse_epochs,
    parse_seeds,
    resolve_data_root,
    split_pbl_report,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_seed(
    *,
    seed: int,
    train_cache: GraphTopologyCache,
    val_cache: GraphTopologyCache | None,
    device: torch.device,
    epochs: int,
    lr: float,
    lambda_physics: float,
    batch_size: int,
    out_dir: Path,
    scales: dict[str, float],
) -> PiGnnGritV10:
    set_seed(seed)
    cfg = PiGnnGritConfig()
    model = PiGnnGritV10(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n_train = int(train_cache.split.count)
    order = np.arange(n_train)
    batch_size = max(1, int(batch_size))

    for epoch in range(1, epochs + 1):
        np.random.shuffle(order)
        running = 0.0
        parts_last = None
        l_phys_last = 0.0
        # Single-graph forward; batch_size = gradient accumulation over scenarios.
        for start in range(0, n_train, batch_size):
            batch_idx = order[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for idx in batch_idx:
                g = train_cache.graph_at(int(idx))
                pred = model(g)
                parts = supervised_loss_components(pred, g.target, g.types, scales)
                l_phys = power_physics_loss(pred, g.ybus)
                loss = parts["sup"] + lambda_physics * l_phys
                (loss / len(batch_idx)).backward()
                batch_loss += loss.detach().item()
                parts_last = parts
                l_phys_last = float(l_phys)
            opt.step()
            running += batch_loss

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            mean_loss = running / max(n_train, 1)
            if val_cache is not None:
                val_pbl = split_pbl_report(model, val_cache)["pbl_mean"]
                pbl_note = f"val_PBL_mean={val_pbl:.6g}"
            else:
                pbl_note = "val_PBL_mean=n/a"
            print(
                f"seed {seed}  epoch {epoch:3d}/{epochs}  loss={mean_loss:.6g}  "
                f"{pbl_note}  PQ={float(parts_last['PQ']):.4g} phys={l_phys_last:.4g}",
                flush=True,
            )

    ckpt = out_dir / f"seed_{seed}_last.pt"
    torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "epochs": epochs}, ckpt)
    print(f"wrote {ckpt}", flush=True)
    return model


def evaluate_test_categories(
    model: PiGnnGritV10,
    data_root: Path,
    device: torch.device,
    rpe_norm,
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for label, split_name, topo, cond in TEST_CATEGORIES:
        print(f"\n=== test {label} ({split_name}/{topo}/{cond}) ===", flush=True)
        split = load_test_category(data_root, split_name, topo, cond, label.replace("-", "_"))
        cache = GraphTopologyCache(split, device, rpe_norm=rpe_norm)
        stats = split_pbl_report(model, cache)
        rows[label] = stats
        print(format_pbl_report(stats, prefix=f"PI-GNN–GRIT {label}"), flush=True)
        print(f"  scenarios={split.count}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="PI-GNN–GRIT v1.0 on PFΔ Task 1.1 case57")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--lambda-physics", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/piggn_grit_v10_case57_pfdelta"))
    p.add_argument("--data-fraction", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="Gradient-accumulation batch size")
    p.add_argument("--seeds", type=str, default="", help="Comma-separated seeds (default 0,1,2)")
    p.add_argument("--rpe-norm", action="store_true", help="Normalize RPE from train topologies")
    args = p.parse_args()

    if args.data_fraction is not None:
        os.environ["PIGGN_DATA_FRACTION"] = str(args.data_fraction)
    if args.seeds:
        os.environ["PIGGN_SEEDS"] = args.seeds
    if args.epochs is not None:
        os.environ["PIGGN_EPOCHS"] = str(args.epochs)
    if args.batch_size is not None:
        os.environ["PIGGN_BATCH_SIZE"] = str(args.batch_size)

    fraction = parse_data_fraction()
    epochs = args.epochs if args.epochs is not None else parse_epochs()
    seeds = parse_seeds()
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(os.environ.get("PIGGN_BATCH_SIZE", "32"))
    )
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    scales = {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1}

    print(
        f"device={device}  epochs={epochs}  seeds={seeds}  "
        f"data_fraction={fraction}  batch_size={batch_size}  "
        f"lambda_physics={args.lambda_physics}",
        flush=True,
    )

    data_root = resolve_data_root()
    print(f"PFΔ data: {data_root}", flush=True)

    train_split = load_training_union(data_root, fraction)
    print(f"train union: {train_split.count} scenarios ({int(len(train_split.networks))} topologies)", flush=True)

    rpe_norm = fit_rpe_norm_from_split(train_split) if args.rpe_norm else None
    train_cache = GraphTopologyCache(train_split, device, rpe_norm=rpe_norm)
    val_split = load_folder_split(
        data_root, "valid", "n", "feasible", name="valid_n", fraction=fraction
    )
    val_cache = GraphTopologyCache(val_split, device, rpe_norm=rpe_norm)
    print(f"valid N: {val_split.count} scenarios", flush=True)

    all_test_reports: dict[str, dict[str, dict[str, float]]] = {}
    for seed in seeds:
        print(f"\n=== training seed {seed} ===", flush=True)
        model = train_one_seed(
            seed=seed,
            train_cache=train_cache,
            val_cache=val_cache,
            device=device,
            epochs=epochs,
            lr=args.lr,
            lambda_physics=args.lambda_physics,
            batch_size=batch_size,
            out_dir=args.out,
            scales=scales,
        )
        all_test_reports[str(seed)] = evaluate_test_categories(model, data_root, device, rpe_norm)

    summary_path = args.out / "pbl_test_summary.json"
    summary_path.write_text(json.dumps(all_test_reports, indent=2), encoding="utf-8")
    print(f"\n=== PBL summary (p.u. on {100} MVA base) ===", flush=True)
    print(f"wrote {summary_path}", flush=True)
    header = f"{'category':<8}  " + "  ".join(f"seed{s}_mean" for s in seeds)
    print(header, flush=True)
    for label, _, _, _ in TEST_CATEGORIES:
        cells = []
        for seed in seeds:
            val = all_test_reports.get(str(seed), {}).get(label, {}).get("pbl_mean", float("nan"))
            cells.append(f"{val:.6g}")
        print(f"{label:<8}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()