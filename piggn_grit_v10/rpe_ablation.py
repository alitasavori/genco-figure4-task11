"""RPE channel ablations for PI-GNN–GRIT (eval-time only).

Checkpoint cadence (every 3 epochs) prints **mean-replacement** ablation by default:
replace each channel (and joint groups) with its spatial mean so we distinguish
sensitivity to large static offsets from pair-specific electrical variation.

Zero-ablation remains available for comparison but is scale-confounded and is
not the primary Colab log block.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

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
    scales: dict[str, float] | None = None,
) -> dict[str, float]:
    """Mean / max / p95 PBL on ``indices``; optional RPE override (ablation).

    ``state_mse`` is supervised L_sup only (same ``supervised_loss`` + scales as
    training). ``total_loss`` is the training objective stand-in
    ``L_sup + λ L_phys`` (not a synonym for state_mse).
    """
    from piggn_grit_v10.losses import power_physics_loss, supervised_loss

    model.eval()
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return _empty_metrics(lambda_physics)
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
            state_acc += (
                float(supervised_loss(pred, target, static.types, scales=scales).detach())
                * w
            )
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


def _empty_metrics(lambda_physics: float) -> dict[str, float]:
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


def _channel_stats(plane: torch.Tensor) -> dict[str, float]:
    flat = plane.detach().float().reshape(-1)
    mean = float(flat.mean().item())
    std = float(flat.std(unbiased=False).item()) if flat.numel() > 1 else 0.0
    rms = float(torch.sqrt(torch.mean(flat * flat)).item())
    return {"mean": mean, "std": std, "rms": rms, "l2": float(flat.norm().item())}


def _apply_mean_replace(rpe: torch.Tensor, channels: list[int]) -> torch.Tensor:
    out = rpe.clone()
    for ch in channels:
        plane = out[..., ch]
        out[..., ch] = plane.mean()
    return out


def _apply_zero(rpe: torch.Tensor, channels: list[int]) -> torch.Tensor:
    out = rpe.clone()
    for ch in channels:
        out[..., ch] = 0.0
    return out


def _apply_permute_spatial(rpe: torch.Tensor, channels: list[int], *, seed: int = 0) -> torch.Tensor:
    """Shuffle pair indices within selected channels (destroys electrical geometry)."""
    out = rpe.clone()
    n0, n1 = int(out.shape[0]), int(out.shape[1])
    flat_n = n0 * n1
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(flat_n)
    for ch in channels:
        plane = out[..., ch].reshape(flat_n)
        out[..., ch] = plane[perm].reshape(n0, n1)
    return out


def _apply_alpha_scale(rpe: torch.Tensor, channels: list[int], alpha: float) -> torch.Tensor:
    """Scale selected channels by ``alpha`` (1=identity; 0=zero; mean-center then scale)."""
    out = rpe.clone()
    a = float(alpha)
    for ch in channels:
        plane = out[..., ch]
        mu = plane.mean()
        out[..., ch] = mu + a * (plane - mu)
    return out


def _joint_group_specs(names: tuple[str, ...]) -> list[tuple[str, list[int]]]:
    """Named channel groups for joint mean-replacement / permute / α-scale."""

    def idxs(pred: Callable[[str], bool]) -> list[int]:
        return [i for i, n in enumerate(names) if pred(n)]

    groups: list[tuple[str, list[int]]] = []
    vi = idxs(
        lambda n: n in ("Z_Re", "Z_Im")
        or n.startswith("Z_dom")
        or n.startswith("Z_rem")
    )
    if vi:
        groups.append(("VI_both", vi))
    ii = idxs(lambda n: n.startswith("RII") or "ZHZ" in n)
    if ii:
        groups.append(("II_both", ii))
    vv = idxs(lambda n: n.startswith("RVV") or "ZZH" in n)
    if vv:
        groups.append(("VV_both", vv))
    real_g = idxs(
        lambda n: n.endswith("_Re")
        and (
            "ZHZ" in n
            or "ZZH" in n
            or n.startswith("RII")
            or n.startswith("RVV")
            or n in ("Z_Re",)
            or n.startswith("Z_dom")
            or n.startswith("Z_rem")
        )
    )
    if real_g:
        groups.append(("all_Re", real_g))
    imag_g = idxs(lambda n: n.endswith("_Im"))
    if imag_g:
        groups.append(("all_Im", imag_g))
    real_gram = idxs(
        lambda n: n.endswith("_Re")
        and (
            "ZHZ" in n
            or "ZZH" in n
            or n.startswith("RII")
            or n.startswith("RVV")
        )
    )
    if real_gram:
        groups.append(("real_Gram", real_gram))
    all_g = idxs(
        lambda n: ("ZHZ" in n or "ZZH" in n or n.startswith("RII") or n.startswith("RVV"))
    )
    if all_g:
        groups.append(("all_Gram", all_g))
    all_ch = list(range(len(names)))
    if all_ch:
        groups.append(("all_channels", all_ch))
    return groups


def _delta_row(
    name: str,
    metrics: dict[str, float],
    baseline: dict[str, float],
    *,
    kind: str,
    channel: int | None = None,
    channels: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "delta_pbl_mean": metrics["pbl_mean"] - baseline["pbl_mean"],
        "delta_state_mse": metrics["state_mse"] - baseline["state_mse"],
        "delta_L_phys_mse": metrics["L_phys_mse"] - baseline["L_phys_mse"],
        "delta_total_loss": metrics["total_loss"] - baseline["total_loss"],
        "pbl_mean": metrics["pbl_mean"],
        "state_mse": metrics["state_mse"],
        "L_phys_mse": metrics["L_phys_mse"],
        "total_loss": metrics["total_loss"],
    }
    if channel is not None:
        row["channel"] = int(channel)
    if channels is not None:
        row["channels"] = channels
    if extra:
        row.update(extra)
    return row


def collect_rpe_mean_replacement_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
    scales: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, float]], list[dict[str, float]]]:
    """Mean-replace each channel and joint groups; compare to full-RPE baseline.

    Mean-replacement keeps the channel's static offset and removes pair-specific
    variation — unlike zeroing, which also destroys the offset (scale-confounded).
    """
    idx = np.asarray(indices, dtype=np.int64)
    n_model = int(getattr(model.cfg, "rpe_dim", 0) or 0)
    if idx.size == 0:
        n_ch = n_model or len(active_rpe_feature_names())
        names = _feature_names_for_cache(cache, n_ch)
        empty = _empty_metrics(lambda_physics)
        rows = [
            {
                "name": name,
                "channel": int(channel),
                "kind": "per_channel",
                "delta_pbl_mean": float("nan"),
                "delta_state_mse": float("nan"),
                "delta_L_phys_mse": float("nan"),
                "delta_total_loss": float("nan"),
                "channel_mean": float("nan"),
                "channel_std": float("nan"),
                "channel_rms": float("nan"),
                "pbl_mean": float("nan"),
            }
            for channel, name in enumerate(names)
        ]
        return empty, rows, []

    nids = cache.split.network_index[idx].cpu().numpy()
    if not np.all(nids == nids[0]):
        raise ValueError("collect_rpe_mean_replacement_ablation requires a single topology")
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    n_ch = int(static.spectral_rpe.shape[-1])
    if n_model and n_model != n_ch:
        raise RuntimeError(
            f"model rpe_dim={n_model} != cache spectral_rpe channels={n_ch}"
        )
    names = _feature_names_for_cache(cache, n_ch)
    baseline = eval_batch_pbl(
        model,
        cache,
        idx,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )

    # First-linear contribution RMS ≈ ||W[:,c]|| * RMS(RPE_c)
    weight_rows = {r["name"]: r["weight_l2"] for r in pair_encoder_input_weight_norms(model, cache=cache)}

    rows: list[dict[str, float]] = []
    for channel, name in enumerate(names):
        plane = static.spectral_rpe[..., channel]
        stats = _channel_stats(plane)
        rpe_ablated = _apply_mean_replace(static.spectral_rpe, [channel])
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
        w_l2 = float(weight_rows.get(name, float("nan")))
        rows.append(
            _delta_row(
                name,
                metrics,
                baseline,
                kind="per_channel",
                channel=channel,
                extra={
                    "channel_mean": stats["mean"],
                    "channel_std": stats["std"],
                    "channel_rms": stats["rms"],
                    "channel_l2": stats["l2"],
                    "weight_l2": w_l2,
                    "first_linear_rms_contrib": w_l2 * stats["rms"]
                    if np.isfinite(w_l2)
                    else float("nan"),
                },
            )
        )

    joint_rows: list[dict[str, float]] = []
    for gname, chans in _joint_group_specs(names):
        rpe_ablated = _apply_mean_replace(static.spectral_rpe, chans)
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
        joint_rows.append(
            _delta_row(
                gname,
                metrics,
                baseline,
                kind="joint_mean_replace",
                channels=[names[c] for c in chans],
            )
        )
    return baseline, rows, joint_rows


def collect_rpe_permutation_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
    scales: dict[str, float] | None = None,
    seed: int = 0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Spatially permute channel groups (and all-channels) — geometry destroyed."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return _empty_metrics(lambda_physics), []
    nids = cache.split.network_index[idx].cpu().numpy()
    if not np.all(nids == nids[0]):
        raise ValueError("collect_rpe_permutation_ablation requires a single topology")
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    n_ch = int(static.spectral_rpe.shape[-1])
    names = _feature_names_for_cache(cache, n_ch)
    baseline = eval_batch_pbl(
        model,
        cache,
        idx,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    rows: list[dict[str, Any]] = []
    for gname, chans in _joint_group_specs(names):
        rpe_ablated = _apply_permute_spatial(static.spectral_rpe, chans, seed=seed)
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
        rows.append(
            _delta_row(
                gname,
                metrics,
                baseline,
                kind="permute",
                channels=[names[c] for c in chans],
                extra={"seed": int(seed)},
            )
        )
    return baseline, rows


def collect_rpe_alpha_scale_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    alphas: tuple[float, ...] = (0.0, 0.5, 2.0),
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
    scales: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Mean-center then scale all channels by α (α=0 ≈ mean-replace all)."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return _empty_metrics(lambda_physics), []
    nids = cache.split.network_index[idx].cpu().numpy()
    if not np.all(nids == nids[0]):
        raise ValueError("collect_rpe_alpha_scale_ablation requires a single topology")
    static, _x0, _tgt = cache.batch_tensors(idx[:1])
    n_ch = int(static.spectral_rpe.shape[-1])
    chans = list(range(n_ch))
    baseline = eval_batch_pbl(
        model,
        cache,
        idx,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    rows: list[dict[str, Any]] = []
    for a in alphas:
        rpe_ablated = _apply_alpha_scale(static.spectral_rpe, chans, float(a))
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
        rows.append(
            _delta_row(
                f"alpha_{a:g}",
                metrics,
                baseline,
                kind="alpha_scale",
                extra={"alpha": float(a)},
            )
        )
    return baseline, rows


def collect_rpe_channel_ablation(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    indices: np.ndarray,
    *,
    eval_batch: int = 64,
    lambda_physics: float = 1.0,
    scales: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Zero each spectral RPE channel one-by-one (scale-confounded; secondary)."""
    idx = np.asarray(indices, dtype=np.int64)
    n_model = int(getattr(model.cfg, "rpe_dim", 0) or 0)
    if idx.size == 0:
        n_ch = n_model or len(active_rpe_feature_names())
        names = _feature_names_for_cache(cache, n_ch)
        empty = _empty_metrics(lambda_physics)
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
        model,
        cache,
        idx,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    rows: list[dict[str, float]] = []
    for channel, name in enumerate(names):
        plane = static.spectral_rpe[..., channel]
        channel_l2 = float(plane.detach().norm())
        rpe_ablated = _apply_zero(static.spectral_rpe, [channel])
        metrics = eval_batch_pbl(
            model,
            cache,
            idx,
            spectral_rpe=rpe_ablated,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
        rows.append(
            _delta_row(
                name,
                metrics,
                baseline,
                kind="zero",
                channel=channel,
                extra={"channel_l2": channel_l2},
            )
        )
    return baseline, rows


def format_mean_replacement_diagnostics(
    weight_rows: list[dict[str, float]],
    baseline: dict[str, float] | None,
    ablation_rows: list[dict[str, float]] | None,
    joint_rows: list[dict[str, float]] | None = None,
) -> str:
    """Console layout for mean-replacement ablation (primary checkpoint log)."""
    lines = [
        "Pair-encoder input weight L2 per RPE channel (structural; not causal):",
    ]
    for row in sorted(weight_rows, key=lambda item: item["weight_l2"], reverse=True):
        lines.append(f"  {row['name']:12s} weight_l2 {row['weight_l2']:.4g}")
    if baseline is None or ablation_rows is None:
        lines.append(
            "Mean-replacement RPE ablation: not run "
            "(use --rpe-ablation or PIGGN_RPE_ABLATION=1; disable with --no-rpe-ablation)."
        )
        return "\n".join(lines)
    n_ch = len(ablation_rows)
    lam = baseline.get("lambda_physics", float("nan"))
    lines.append(
        f"Edge/RPE MEAN-REPLACEMENT ablation ({n_ch} channels, one-by-one) "
        f"(baseline PBL mean {baseline['pbl_mean']:.6g}, "
        f"state_mse={baseline['state_mse']:.6g}, "
        f"L_phys={baseline.get('L_phys_mse', float('nan')):.6g}, "
        f"L=L_sup+λL_phys λ={lam:g}):"
    )
    lines.append(
        "  Replace channel c with its spatial mean (keeps offset, removes pair variation)."
    )
    lines.append(
        "  Positive ΔPBL => pair-specific content in that channel helped; "
        "near-zero ΔPBL with large |mean| => mostly a static numerical offset."
    )
    lines.append(
        "  first_lin_rms ≈ weight_l2 * channel_rms (input contribution before nonlinearity)."
    )
    for row in sorted(ablation_rows, key=lambda item: item["delta_pbl_mean"], reverse=True):
        lines.append(
            f"  {row['name']:12s} ΔPBL {row['delta_pbl_mean']:+.4g}  "
            f"Δloss {row['delta_total_loss']:+.4g}  "
            f"mean {row.get('channel_mean', float('nan')):+.4g}  "
            f"std {row.get('channel_std', float('nan')):.4g}  "
            f"rms {row.get('channel_rms', float('nan')):.4g}  "
            f"first_lin_rms {row.get('first_linear_rms_contrib', float('nan')):.4g}"
        )
    if joint_rows:
        lines.append("Joint mean-replacement groups:")
        for row in sorted(joint_rows, key=lambda item: item["delta_pbl_mean"], reverse=True):
            chans = ",".join(row.get("channels", [])) if isinstance(row.get("channels"), list) else ""
            lines.append(
                f"  {row['name']:12s} ΔPBL {row['delta_pbl_mean']:+.4g}  "
                f"Δloss {row['delta_total_loss']:+.4g}  [{chans}]"
            )
    lines.append(
        "Note: zero-ablation is scale-confounded (not printed here); mean-replace is the causal check."
    )
    return "\n".join(lines)


def format_rpe_effectiveness_diagnostics(
    weight_rows: list[dict[str, float]],
    baseline: dict[str, float] | None,
    ablation_rows: list[dict[str, float]] | None,
) -> str:
    """Backward-compatible name: now formats **mean-replacement** diagnostics."""
    return format_mean_replacement_diagnostics(weight_rows, baseline, ablation_rows, None)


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
    scales: dict[str, float] | None = None,
    include_permute: bool = True,
    include_alpha: bool = True,
) -> str:
    """Mean-replace every spectral RPE channel (+ joint groups); print on checkpoint epochs.

    Primary Colab log for every ``CHECKPOINT_EVERY`` (=3) epoch. Also runs grouped
    spatial-permutation and α-scale probes (same unified supervised scales).
    """
    net_id = dominant_network_id(cache)
    indices = debug_sample_index(cache, network_id=net_id, count=sample_count)
    weight_rows = pair_encoder_input_weight_norms(model, cache=cache)
    baseline, ablation_rows, joint_rows = collect_rpe_mean_replacement_ablation(
        model,
        cache,
        indices,
        eval_batch=eval_batch,
        lambda_physics=lambda_physics,
        scales=scales,
    )
    permute_rows: list[dict[str, Any]] = []
    alpha_rows: list[dict[str, Any]] = []
    if include_permute and indices.size:
        _b, permute_rows = collect_rpe_permutation_ablation(
            model,
            cache,
            indices,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
            seed=int(epoch or 0),
        )
    if include_alpha and indices.size:
        _b, alpha_rows = collect_rpe_alpha_scale_ablation(
            model,
            cache,
            indices,
            eval_batch=eval_batch,
            lambda_physics=lambda_physics,
            scales=scales,
        )
    n_channels = len(ablation_rows)
    feature_names = [row["name"] for row in ablation_rows]
    header = "=== Edge/RPE MEAN-REPLACEMENT ablation (per-channel + joint groups)"
    if tag:
        header += f" — {tag}"
    elif indices.size:
        header += f" — network {net_id}, {int(indices.size)} valid cases"
    header += f" [{n_channels}-ch] ==="
    body = format_mean_replacement_diagnostics(
        weight_rows, baseline, ablation_rows, joint_rows
    )
    extra_lines: list[str] = []
    if permute_rows:
        extra_lines.append("Spatial PERMUTATION ablation (grouped; geometry destroyed):")
        for row in sorted(permute_rows, key=lambda item: item["delta_pbl_mean"], reverse=True):
            extra_lines.append(
                f"  {row['name']:16s} ΔPBL {row['delta_pbl_mean']:+.4g}  "
                f"Δloss {row['delta_total_loss']:+.4g}"
            )
    if alpha_rows:
        extra_lines.append("α-SCALE ablation (mean-center then ×α on all channels):")
        for row in alpha_rows:
            extra_lines.append(
                f"  {row['name']:16s} ΔPBL {row['delta_pbl_mean']:+.4g}  "
                f"Δloss {row['delta_total_loss']:+.4g}"
            )
    text = header + "\n" + body
    if extra_lines:
        text = text + "\n" + "\n".join(extra_lines)
    if seed_dir is None:
        print(text, flush=True)
    else:
        _append_seed_log(seed_dir, text)
        print(text, flush=True)
        if epoch is not None:
            _write_seed_report(seed_dir, int(epoch), "edge_feature_mean_ablation.txt", text)
            _write_seed_json(
                seed_dir,
                int(epoch),
                "edge_feature_mean_ablation.json",
                {
                    "epoch": int(epoch),
                    "tag": tag,
                    "ablation_kind": "mean_replacement",
                    "attention_kind": "grit",
                    "rpe_variant": getattr(cache, "rpe_variant", None),
                    "feature_names": feature_names,
                    "n_channels": n_channels,
                    "network_id": int(net_id),
                    "n_cases": int(indices.size),
                    "baseline": baseline,
                    "rows": ablation_rows,
                    "joint_rows": joint_rows,
                    "permute_rows": permute_rows,
                    "alpha_rows": alpha_rows,
                    "scales": scales,
                },
            )
            _append_seed_metrics(
                seed_dir,
                {
                    "event": "edge_feature_mean_ablation",
                    "epoch": int(epoch),
                    "n_channels": n_channels,
                    "baseline_pbl_mean": baseline["pbl_mean"],
                    "delta_pbl_by_channel": {
                        row["name"]: row["delta_pbl_mean"] for row in ablation_rows
                    },
                    "delta_pbl_by_joint": {
                        row["name"]: row["delta_pbl_mean"] for row in joint_rows
                    },
                    "delta_pbl_by_permute": {
                        row["name"]: row["delta_pbl_mean"] for row in permute_rows
                    },
                    "delta_pbl_by_alpha": {
                        row["name"]: row["delta_pbl_mean"] for row in alpha_rows
                    },
                },
            )
    return text
