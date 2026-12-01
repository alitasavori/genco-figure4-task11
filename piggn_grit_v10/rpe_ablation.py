"""TPGT-parity edge/RPE channel zero-ablation for PI-GNN–GRIT (eval-time only).

Same semantics as ``train_tpgt_task11.collect_rpe_channel_ablation`` /
``run_checkpoint_edge_feature_ablation``: on a fixed validation batch, score PBL
with full RPE, then zero each spectral channel one-by-one and report ΔPBL.
Ablates all active channels (6 for A0/A1/A3/A4/A5, 12 for A2).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritV10
from piggn_grit_v10.rpe import active_rpe_feature_names, rpe_feature_names_for_variant
from piggn_grit_v10.task11_data import GraphTopologyCache


def _feature_names_for_cache(cache: GraphTopologyCache | None, n_channels: int) -> tuple[str, ...]:
    variant = getattr(cache, "rpe_variant", None) if cache is not None else None
    if variant is not None:
        names = rpe_feature_names_for_variant(variant)
        if len(names) == n_channels:
            return names
    names = active_rpe_feature_names()
    if len(names) == n_channels:
        return names
    return tuple(f"ch{i}" for i in range(n_channels))

ABLATION_SAMPLE_COUNT = 32


def wants_rpe_ablation(*, default: bool = True) -> bool:
    """Match TPGT: ``--no-rpe-ablation`` / ``--rpe-ablation`` / env override."""
    if "--no-rpe-ablation" in sys.argv:
        return False
    if "--rpe-ablation" in sys.argv:
        return True
    for key in ("PIGGN_RPE_ABLATION", "GENCO_PIGGN_RPE_ABLATION"):
        flag = os.environ.get(key, "").strip().lower()
        if flag in ("0", "false", "no", "off"):
            return False
        if flag in ("1", "true", "yes", "on"):
            return True
    return bool(default)


def dominant_network_id(cache: GraphTopologyCache) -> int:
    counts = torch.bincount(
        cache.split.network_index, minlength=len(cache.split.networks)
    )
    return int(torch.argmax(counts))


def debug_sample_index(
    cache: GraphTopologyCache, network_id: int = 0, count: int = ABLATION_SAMPLE_COUNT
) -> np.ndarray:
    """First ``count`` cases on ``network_id`` (same idea as TPGT)."""
    index = torch.nonzero(cache.split.network_index == network_id, as_tuple=False).flatten()
    take = min(int(count), int(index.numel()))
    return index[:take].cpu().numpy().astype(np.int64)


def pair_encoder_input_weight_norms(
    model: PiGnnGritV10,
    *,
    cache: GraphTopologyCache | None = None,
) -> list[dict[str, float]]:
    """L2 of each input column of ``enc_pair`` first Linear (structural, not causal)."""
    first = model.enc_pair.net[0]
    if not isinstance(first, nn.Linear):
        raise TypeError("enc_pair first layer must be Linear")
    norms = torch.linalg.vector_norm(first.weight.detach(), dim=0)
    n_ch = int(norms.numel())
    want = int(getattr(model.cfg, "rpe_dim", n_ch))
    if n_ch != want:
        raise RuntimeError(f"enc_pair expects {want} RPE inputs, got weight cols={n_ch}")
    names = _feature_names_for_cache(cache, n_ch)
    return [
        {"name": names[channel], "weight_l2": float(norms[channel])}
        for channel in range(n_ch)
    ]


def eval_batch_pbl(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    spectral_rpe: torch.Tensor | None = None,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
) -> dict[str, float]:
    """Mean / max / p95 PBL on ``indices``; optional RPE override (ablation).

    ``state_mse`` is supervised L_sup only. ``total_loss`` is the training objective
    stand-in ``L_sup + λ L_phys`` (not a synonym for state_mse).
    """
    from piggn_grit_v10.losses import power_physics_loss, supervised_loss

    model.eval()
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {
            "pbl_mean": float("nan"),
            "pbl_max": float("nan"),
            "pbl_p95": float("nan"),
            "state_mse": float("nan"),
            "L_phys_mse": float("nan"),
            "total_loss": float("nan"),
            "lambda_physics": float(lambda_physics),
            "n_cases": 0.0,
        }
    scenario_means: list[float] = []
    bus_chunks: list[np.ndarray] = []
    state_acc = 0.0
    phys_acc = 0.0
    with torch.no_grad():
        for start in range(0, idx.size, max(1, int(eval_batch))):
            chunk = idx[start : start + int(eval_batch)]
            static, x0, target = cache.batch_tensors(chunk)
            rpe = spectral_rpe if spectral_rpe is not None else static.spectral_rpe
            pred = model.forward_batch(
                x0=x0,
                types=static.types,
                edge_attr=static.edge_attr,
                edge_index=static.edge_index,
                spectral_rpe=rpe,
                island_mask=static.island_mask,
                ground_index=static.ground_index,
                num_buses=static.num_buses,
            )
            residual = nodal_power_residual(pred, static.ybus)
            per_bus = pbl_per_bus(residual)
            scenario_means.extend(per_bus.mean(dim=-1).tolist())
            bus_chunks.append(per_bus.reshape(-1).cpu().numpy())
            w = int(chunk.size)
            state_acc += float(supervised_loss(pred, target, static.types).detach()) * w
            phys_acc += float(power_physics_loss(pred, static.ybus).detach()) * w
    model.train()
    flat = np.concatenate(bus_chunks) if bus_chunks else np.array([], dtype=np.float64)
    n = float(idx.size)
    pbl_mean = float(np.mean(scenario_means)) if scenario_means else float("nan")
    state_mse = state_acc / max(n, 1.0)
    l_phys = phys_acc / max(n, 1.0)
    total_loss = state_mse + float(lambda_physics) * l_phys
    return {
        "pbl_mean": pbl_mean,
        "pbl_max": float(flat.max()) if flat.size else float("nan"),
        "pbl_p95": float(np.quantile(flat, 0.95)) if flat.size else float("nan"),
        "state_mse": float(state_mse),
        "L_phys_mse": float(l_phys),
        "total_loss": float(total_loss),
        "lambda_physics": float(lambda_physics),
        "n_cases": n,
    }


def collect_rpe_channel_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Zero each spectral RPE channel one-by-one; compare to the full-RPE baseline.

    Covers every active RPE channel (6 or 12 depending on ``rpe_variant``).
    ``delta_total_loss`` uses ``L = L_sup + λ L_phys`` (not state_mse alone).
    Also reports ``channel_l2`` of the zeroed RPE input plane (perturbation-magnitude confound).
    """
    idx = np.asarray(indices, dtype=np.int64)
    # Resolve channel count from model / cache when possible.
    n_model = int(getattr(model.cfg, "rpe_dim", 0) or 0)
    if idx.size == 0:
        n_ch = n_model or len(active_rpe_feature_names())
        names = _feature_names_for_cache(cache, n_ch)
        empty = {
            "pbl_mean": float("nan"),
            "pbl_max": float("nan"),
            "pbl_p95": float("nan"),
            "state_mse": float("nan"),
            "L_phys_mse": float("nan"),
            "total_loss": float("nan"),
            "lambda_physics": float(lambda_physics),
            "n_cases": 0.0,
        }
        rows = [
            {
                "name": name,
                "channel": int(channel),
                "delta_pbl_mean": float("nan"),
                "delta_state_mse": float("nan"),
                "delta_L_phys_mse": float("nan"),
                "delta_total_loss": float("nan"),
                "channel_l2": float("nan"),
                "pbl_mean": float("nan"),
                "state_mse": float("nan"),
                "L_phys_mse": float("nan"),
                "total_loss": float("nan"),
            }
            for channel, name in enumerate(names)
        ]
        return empty, rows
    # Ablation batch must share one topology so a single RPE tensor is valid.
    nids = cache.split.network_index[idx].cpu().numpy()
    if not np.all(nids == nids[0]):
        raise ValueError("collect_rpe_channel_ablation requires a single topology")
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    n_ch = int(static.spectral_rpe.shape[-1])
    if n_model and n_model != n_ch:
        raise RuntimeError(
            f"model rpe_dim={n_model} != cache spectral_rpe channels={n_ch}"
        )
    names = _feature_names_for_cache(cache, n_ch)
    baseline = eval_batch_pbl(
        model, cache, idx, eval_batch=eval_batch, lambda_physics=lambda_physics
    )
    rows: list[dict[str, float]] = []
    for channel, name in enumerate(names):
        rpe_ablated = static.spectral_rpe.clone()
        plane = rpe_ablated[..., channel]
        channel_l2 = float(plane.detach().norm())
        rpe_ablated[..., channel] = 0.0
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
        )
        rows.append(
            {
                "name": name,
                "channel": int(channel),
                "delta_pbl_mean": metrics["pbl_mean"] - baseline["pbl_mean"],
                "delta_state_mse": metrics["state_mse"] - baseline["state_mse"],
                "delta_L_phys_mse": metrics["L_phys_mse"] - baseline["L_phys_mse"],
                "delta_total_loss": metrics["total_loss"] - baseline["total_loss"],
                "channel_l2": channel_l2,
                "pbl_mean": metrics["pbl_mean"],
                "state_mse": metrics["state_mse"],
                "L_phys_mse": metrics["L_phys_mse"],
                "total_loss": metrics["total_loss"],
            }
        )
    if len(rows) != n_ch:
        raise RuntimeError(
            f"edge/RPE ablation covered {len(rows)} channels, expected {n_ch}"
        )
    return baseline, rows


def format_rpe_effectiveness_diagnostics(
    weight_rows: list[dict[str, float]],
    baseline: dict[str, float] | None,
    ablation_rows: list[dict[str, float]] | None,
) -> str:
    """Same console layout as TPGT ``format_rpe_effectiveness_diagnostics``."""
    lines = ["Pair-encoder input weight L2 per RPE channel (structural; not causal):"]
    for row in sorted(weight_rows, key=lambda item: item["weight_l2"], reverse=True):
        lines.append(f"  {row['name']:12s} weight_l2 {row['weight_l2']:.4g}")
    if baseline is None or ablation_rows is None:
        lines.append(
            "Pair/RPE channel ablation: not run "
            "(use --rpe-ablation or PIGGN_RPE_ABLATION=1; disable with --no-rpe-ablation)."
        )
        return "\n".join(lines)
    n_ch = len(ablation_rows)
    lam = baseline.get("lambda_physics", float("nan"))
    lines.append(
        f"Edge/RPE zero-ablation ({n_ch} channels, one-by-one) on same batch "
        f"(baseline PBL mean {baseline['pbl_mean']:.6g}, "
        f"state_mse={baseline['state_mse']:.6g}, "
        f"L_phys={baseline.get('L_phys_mse', float('nan')):.6g}, "
        f"L=L_sup+λL_phys λ={lam:g}):"
    )
    lines.append(
        "  Positive ΔPBL after zeroing => channel helped; negative ΔPBL => zeroing improved metrics (hurting/noisy)."
    )
    lines.append(
        "  Δloss = Δ(L_sup + λ L_phys); Δstate_mse = ΔL_sup only; channel_l2 = ||RPE[:,:,ch]|| before zeroing."
    )
    for row in sorted(ablation_rows, key=lambda item: item["delta_pbl_mean"], reverse=True):
        lines.append(
            f"  {row['name']:12s} ΔPBL {row['delta_pbl_mean']:+.4g}  "
            f"Δstate_mse {row['delta_state_mse']:+.4g}  "
            f"ΔL_phys {row.get('delta_L_phys_mse', float('nan')):+.4g}  "
            f"Δloss {row['delta_total_loss']:+.4g}  "
            f"ch_L2 {row.get('channel_l2', float('nan')):.4g}"
        )
    return "\n".join(lines)


def _append_seed_metrics(seed_dir: Path, payload: dict[str, Any]) -> None:
    path = seed_dir / "metrics.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _append_seed_log(seed_dir: Path, text: str) -> None:
    path = seed_dir / "training_log.txt"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text if text.endswith("\n") else text + "\n")
        handle.write("\n")


def _write_seed_report(seed_dir: Path, epoch: int, filename: str, text: str) -> Path:
    report_dir = seed_dir / "reports" / f"epoch_{epoch:03d}"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / filename
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return path


def _write_seed_json(seed_dir: Path, epoch: int, filename: str, payload: dict[str, Any]) -> Path:
    report_dir = seed_dir / "reports" / f"epoch_{epoch:03d}"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / filename
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_checkpoint_edge_feature_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    seed_dir: Path | None = None,
    epoch: int | None = None,
    tag: str = "",
    sample_count: int = ABLATION_SAMPLE_COUNT,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
) -> str:
    """Zero-ablate every spectral RPE channel; print and archive on checkpoint epochs.

    Intended for every ``CHECKPOINT_EVERY`` (=3) epoch, matching TPGT Task 1.1.
    """
    net_id = dominant_network_id(cache)
    indices = debug_sample_index(cache, network_id=net_id, count=sample_count)
    weight_rows = pair_encoder_input_weight_norms(model, cache=cache)
    baseline, ablation_rows = collect_rpe_channel_ablation(
        model, cache, indices, eval_batch=eval_batch, lambda_physics=lambda_physics
    )
    n_channels = len(ablation_rows)
    feature_names = [row["name"] for row in ablation_rows]
    header = "=== Edge/RPE channel zero-ablation (all channels, one-by-one)"
    if tag:
        header += f" — {tag}"
    elif indices.size:
        header += (
            f" — network {net_id}, {int(indices.size)} valid cases"
        )
    header += f" [{n_channels}-ch] ==="
    body = format_rpe_effectiveness_diagnostics(weight_rows, baseline, ablation_rows)
    text = header + "\n" + body
    if seed_dir is None:
        print(text, flush=True)
    else:
        _append_seed_log(seed_dir, text)
        print(text, flush=True)
        if epoch is not None:
            _write_seed_report(seed_dir, int(epoch), "edge_feature_ablation.txt", text)
            _write_seed_json(
                seed_dir,
                int(epoch),
                "edge_feature_ablation.json",
                {
                    "epoch": int(epoch),
                    "tag": tag,
                    "attention_kind": "grit",
                    "rpe_variant": getattr(cache, "rpe_variant", None),
                    "feature_names": feature_names,
                    "n_channels": n_channels,
                    "network_id": int(net_id),
                    "n_cases": int(indices.size),
                    "baseline": baseline,
                    "rows": ablation_rows,
                },
            )
            _append_seed_metrics(
                seed_dir,
                {
                    "event": "edge_feature_ablation",
                    "epoch": int(epoch),
                    "n_channels": n_channels,
                    "baseline_pbl_mean": baseline["pbl_mean"],
                    "delta_pbl_by_channel": {
                        row["name"]: row["delta_pbl_mean"] for row in ablation_rows
                    },
                },
            )
    return text
