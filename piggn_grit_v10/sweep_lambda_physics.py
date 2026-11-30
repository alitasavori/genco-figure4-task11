"""Controlled lambda_physics sweep for PI-GNN Task 1.1 (validation-PBL selection).

Grid default: {0, 1, 3, 10, 15, 30}.
  - Under FO approx, lambda >= ~2.84 needed for local physics decrease
    (from Colab: ||g_phys||/||g_sup||~0.067, cos~-0.19).
  - Equal grad-norm heuristic => lambda ~ 1/0.067 ~ 15.

Architecture / 6-channel RPE / loss form L = L_sup + lambda * L_phys unchanged.
Model selection: best epoch by **valid PBL** only (never test).

Colab example (fraction 0.1, short epochs, seed 0)::

    !cd /content/genco-figure4-task11 && git fetch && git reset --hard origin/main
    !python -m piggn_grit_v10.sweep_lambda_physics \\
        --lambdas 0,1,3,10,15,30 --epochs 30 --data-fraction 0.1 \\
        --seeds 0 --batch-size 128 --micro-batch 64 --skip-test

Full fraction / 100 epochs is Colab-scale; use --smoke for a local 1-epoch check.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from piggn_grit_v10.losses import DEFAULT_SUPERVISED_SCALES, fit_supervised_scales
from piggn_grit_v10.task11_data import (
    DEFAULT_LR,
    GraphTopologyCache,
    load_train_split,
    load_valid_split,
    parse_data_fraction,
    resolve_data_root,
)
from piggn_grit_v10.train_pfdelta_task11 import (
    fraction_slug,
    set_seed,
    train_one_seed,
)


DEFAULT_LAMBDAS = (0.0, 1.0, 3.0, 10.0, 15.0, 30.0)


def sweep_out_root(fraction: float) -> Path:
    return Path(f"results/piggn_lambda_sweep_{fraction_slug(fraction)}")


def _read_best_val_pbl(seed_dir: Path) -> dict[str, Any]:
    """Best validation PBL from seed history / last checkpoint metadata."""
    hist_path = seed_dir / "val_pbl_history.json"
    best: dict[str, Any] = {
        "best_val_pbl": float("nan"),
        "best_epoch": -1,
        "last_val_pbl": float("nan"),
        "history_len": 0,
    }
    if hist_path.is_file():
        try:
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            hist = []
        if isinstance(hist, list) and hist:
            best["history_len"] = len(hist)
            vals = []
            for row in hist:
                if isinstance(row, dict) and row.get("val_pbl") is not None:
                    vals.append((float(row["val_pbl"]), int(row.get("epoch", -1))))
            if vals:
                v, e = min(vals, key=lambda t: t[0])
                best["best_val_pbl"] = v
                best["best_epoch"] = e
                best["last_val_pbl"] = vals[-1][0]
                best["history"] = hist
    last = seed_dir / "last.pt"
    if last.is_file():
        try:
            payload = torch.load(last, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(last, map_location="cpu")
        if isinstance(payload, dict) and payload.get("val_pbl_mean") is not None:
            best["last_ckpt_val_pbl"] = float(payload["val_pbl_mean"])
            best["last_ckpt_epoch"] = int(payload.get("epoch", -1))
            if not (best["best_val_pbl"] == best["best_val_pbl"]):  # NaN
                best["best_val_pbl"] = float(payload["val_pbl_mean"])
                best["best_epoch"] = int(payload.get("epoch", -1))
    return best


def run_lambda_sweep(
    *,
    lambdas: list[float],
    fraction: float,
    epochs: int,
    seeds: tuple[int, ...],
    batch_size: int,
    micro_batch: int,
    lr: float,
    device: str | None,
    skip_test: bool = True,
    no_resume: bool = False,
    out_root: Path | None = None,
) -> dict[str, Any]:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_root = Path(out_root) if out_root is not None else sweep_out_root(fraction)
    out_root.mkdir(parents=True, exist_ok=True)

    print(
        f"[lambda-sweep] fraction={fraction} epochs={epochs} seeds={seeds} "
        f"batch={batch_size} micro={micro_batch} device={device_t}",
        flush=True,
    )
    print(f"[lambda-sweep] lambdas={lambdas}", flush=True)
    print(
        "[lambda-sweep] heuristic: equal-grad => lambda~15; FO physics decrease => lambda>~2.84",
        flush=True,
    )
    print(f"[lambda-sweep] out -> {out_root.resolve()}", flush=True)
    print(
        "[lambda-sweep] NOTE: fresh train per lambda uses zero-init decoder + train-fitted "
        "supervised scales (f1b989a). Do not resume a legacy ep24 ckpt if you want the "
        "decoder-init fix; FRESH_START / --no-resume recommended for fair λ comparison.",
        flush=True,
    )

    data_root = resolve_data_root()
    train_split = load_train_split(data_root, fraction)
    val_split = load_valid_split(data_root, fraction)
    train_cache = GraphTopologyCache(train_split, device_t)
    val_cache = GraphTopologyCache(val_split, device_t)
    # Same §12 scale fitting as train_pfdelta_task11 (do not hardcode V=0.01).
    assert train_cache._target is not None
    types0 = train_cache.static_at(int(train_split.network_index[0].item())).types
    scales = fit_supervised_scales(train_cache._target, types0)
    (out_root / "supervised_scales.json").write_text(
        json.dumps({"scales": scales, "source": "train_target_unknown_std"}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[lambda-sweep] supervised scales (train std): "
        f"P={scales['P']:.4g} Q={scales['Q']:.4g} V={scales['V']:.4g} "
        f"theta={scales['theta']:.4g} "
        f"(defaults were {DEFAULT_SUPERVISED_SCALES})",
        flush=True,
    )
    test_caches: dict = {}
    if not skip_test:
        from piggn_grit_v10.train_pfdelta_task11 import load_test_caches

        test_caches = load_test_caches(data_root, device_t, rpe_norm=None)

    summary: dict[str, Any] = {
        "fraction": fraction,
        "epochs": epochs,
        "seeds": list(seeds),
        "batch_size": batch_size,
        "micro_batch": micro_batch,
        "lr": lr,
        "lambdas": lambdas,
        "scales": scales,
        "selection": "best epoch by valid PBL (never test)",
        "architecture_unchanged": True,
        "rpe_channels": 6,
        "heuristic_note": (
            "Colab grads: ||g_phys||/||g_sup||~0.067, cos~-0.19. "
            "Equal-norm balancing => lambda~15; FO local physics decrease => lambda>~2.84. "
            "Sweep grid brackets those values."
        ),
        "colab_note": (
            "After git reset --hard origin/main: fresh train benefits from zero-init "
            "decoder + fitted scales. Resuming a legacy last.pt (e.g. ep24) keeps old "
            "decoder weights (init fix N/A) but still uses newly fitted scales going forward."
        ),
        "runs": {},
    }

    for lam in lambdas:
        lam_tag = f"lam_{str(lam).replace('.', 'p')}"
        run_dir = out_root / lam_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        # Mirror train_pfdelta run_config so resume safety applies per lambda folder.
        (run_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "data_fraction": float(fraction),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "micro_batch": int(micro_batch),
                    "lambda_physics": float(lam),
                    "seeds": list(seeds),
                    "sweep": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n=== lambda_physics={lam} -> {run_dir} ===", flush=True)
        lam_rows: dict[str, Any] = {"lambda_physics": float(lam), "seeds": {}}
        t0 = time.perf_counter()
        for seed in seeds:
            set_seed(int(seed))
            _model, _test = train_one_seed(
                seed=int(seed),
                train_cache=train_cache,
                val_cache=val_cache,
                test_caches=test_caches,
                device=device_t,
                epochs=epochs,
                lr=lr,
                lambda_physics=float(lam),
                batch_size=batch_size,
                micro_batch=micro_batch,
                out_dir=run_dir,
                scales=scales,
                rpe_norm=None,
                allow_resume=not no_resume,
                data_fraction=fraction,
            )
            seed_dir = run_dir / f"seed_{seed}"
            metrics = _read_best_val_pbl(seed_dir)
            lam_rows["seeds"][str(seed)] = metrics
            print(
                f"  lambda={lam} seed={seed}: best_val_pbl={metrics.get('best_val_pbl')} "
                f"@ epoch {metrics.get('best_epoch')}",
                flush=True,
            )
        lam_rows["wall_s"] = time.perf_counter() - t0
        # Aggregate across seeds: mean of best_val_pbl.
        bests = [
            float(v["best_val_pbl"])
            for v in lam_rows["seeds"].values()
            if v.get("best_val_pbl") == v.get("best_val_pbl")
        ]
        lam_rows["mean_best_val_pbl"] = float(sum(bests) / len(bests)) if bests else float("nan")
        summary["runs"][lam_tag] = lam_rows

    # Rank by mean best valid PBL.
    ranked = sorted(
        (
            (tag, row.get("mean_best_val_pbl", float("nan")), row.get("lambda_physics"))
            for tag, row in summary["runs"].items()
        ),
        key=lambda t: (t[1] if t[1] == t[1] else 1e99),
    )
    summary["ranking_by_valid_pbl"] = [
        {"out_tag": tag, "lambda_physics": lam, "mean_best_val_pbl": score}
        for tag, score, lam in ranked
    ]
    if ranked and ranked[0][1] == ranked[0][1]:
        summary["selected"] = {
            "out_tag": ranked[0][0],
            "lambda_physics": ranked[0][2],
            "mean_best_val_pbl": ranked[0][1],
            "rule": "argmin mean best valid PBL across seeds",
        }

    out_json = out_root / "lambda_sweep_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[lambda-sweep] wrote {out_json.resolve()}", flush=True)
    if summary.get("selected"):
        sel = summary["selected"]
        print(
            f"[lambda-sweep] SELECTED lambda={sel['lambda_physics']} "
            f"mean_best_val_pbl={sel['mean_best_val_pbl']:.6g} ({sel['out_tag']})",
            flush=True,
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="PI-GNN lambda_physics sweep (valid-PBL selection)")
    p.add_argument(
        "--lambdas",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LAMBDAS),
        help="Comma-separated lambda_physics values",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--data-fraction", type=float, default=None)
    p.add_argument("--seeds", type=str, default="0")
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("PIGGN_BATCH_SIZE", "128")))
    p.add_argument("--micro-batch", type=int, default=int(os.environ.get("PIGGN_MICRO_BATCH", "64")))
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out-root", type=Path, default=None)
    p.add_argument("--skip-test", action="store_true", default=True)
    p.add_argument("--with-test", action="store_true", help="Evaluate test categories during sweep")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="1 epoch, lambda={0,1}, seed 0 — local harness check (needs PFDelta data)",
    )
    args = p.parse_args()
    if args.data_fraction is not None:
        os.environ["PIGGN_DATA_FRACTION"] = str(args.data_fraction)
    fraction = parse_data_fraction() if args.data_fraction is None else float(args.data_fraction)
    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    epochs = args.epochs
    if args.smoke:
        lambdas = [0.0, 1.0]
        epochs = 1
        seeds = (0,)
        print("[lambda-sweep] SMOKE: epochs=1 lambdas=[0,1] seed=0", flush=True)
    skip_test = not args.with_test
    run_lambda_sweep(
        lambdas=lambdas,
        fraction=fraction,
        epochs=epochs,
        seeds=seeds,
        batch_size=args.batch_size,
        micro_batch=max(1, min(args.micro_batch, args.batch_size)),
        lr=args.lr,
        device=args.device,
        skip_test=skip_test,
        no_resume=args.no_resume,
        out_root=args.out_root,
    )


if __name__ == "__main__":
    main()
