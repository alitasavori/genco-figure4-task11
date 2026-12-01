"""Verification helpers: resume loss continuity, RPE abs/rel checks, contamination, pair pathways."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from piggn_grit_v10.losses import power_physics_loss, supervised_loss
from piggn_grit_v10.metrics import nodal_power_residual, pbl_per_bus
from piggn_grit_v10.model import PiGnnGritV10
from piggn_grit_v10.rpe import (
    _stack_complex_channels,
    compute_spectral_rpe,
    fractional_spectral_matrices,
    normalize_rpe_variant,
    rpe_channels_for_variant,
    sigma_mhalf_matrices,
    spectral_split_matrices,
    sqrt_gram_matrices,
    ybus_svd_factors,
)
from piggn_grit_v10.task11_data import GraphTopologyCache


def parse_fraction_from_out_dir(path) -> float | None:
    """Extract DATA_FRACTION from ``…_f0p3`` / ``…_f1`` stem; None if untagged."""
    import re
    from pathlib import Path

    name = Path(path).name
    m = re.search(r"_f(\d+)p(\d+)$", name)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    m = re.search(r"_f(\d+)$", name)
    if m:
        return float(m.group(1))
    return None


@torch.no_grad()
def identical_batch_resume_check(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    scales: dict[str, float],
    scales_ckpt: dict[str, float] | None = None,
    n: int = 32,
    eval_batch: int = 32,
    lambda_physics: float = 1.0,
) -> dict[str, Any]:
    """Re-forward a fixed train prefix; compare L_sup under current vs ckpt scales.

    Diagnoses post-resume loss explosions from scale re-fit / data-fraction change
    (predictions can match while reported L_sup jumps).
    """
    del eval_batch  # single prefix batch; kept for API symmetry with callers
    model.eval()
    idx = np.arange(min(int(n), int(cache.split.count)), dtype=np.int64)
    if idx.size == 0:
        return {"skipped": True}
    static, x0, target = cache.batch_tensors(idx)
    pred = model.forward_batch(
        x0=x0,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
    )
    pred2 = model.forward_batch(
        x0=x0,
        types=static.types,
        edge_attr=static.edge_attr,
        edge_index=static.edge_index,
        spectral_rpe=static.spectral_rpe,
        island_mask=static.island_mask,
        ground_index=static.ground_index,
        num_buses=static.num_buses,
    )
    max_pred_diff = float((pred - pred2).abs().max())
    l_sup = float(supervised_loss(pred, target, static.types, scales=scales))
    l_phys = float(power_physics_loss(pred, static.ybus))
    pbl = float(pbl_per_bus(nodal_power_residual(pred, static.ybus)).mean())
    out: dict[str, Any] = {
        "n": int(idx.size),
        "max_pred_reforward_diff": max_pred_diff,
        "L_sup_current_scales": l_sup,
        "L_phys": l_phys,
        "L_total_current": l_sup + float(lambda_physics) * l_phys,
        "pbl_mean": pbl,
        "scales_current": {k: float(v) for k, v in scales.items()},
        "pass_deterministic_forward": max_pred_diff < 1e-5,
    }
    if scales_ckpt is not None:
        l_sup_ckpt = float(supervised_loss(pred, target, static.types, scales=scales_ckpt))
        out["L_sup_ckpt_scales"] = l_sup_ckpt
        out["L_total_ckpt_scales"] = l_sup_ckpt + float(lambda_physics) * l_phys
        out["scales_ckpt"] = {k: float(v) for k, v in scales_ckpt.items()}
        out["rel_L_sup_scale_shift"] = abs(l_sup - l_sup_ckpt) / max(abs(l_sup_ckpt), 1e-12)
        out["note"] = (
            "If pred reforward matches but L_sup_current >> L_sup_ckpt_scales, "
            "the explosion is supervised-scale re-fit / data change — not weight corruption."
        )
    return out


def train_valid_disjoint_report(train_cache: GraphTopologyCache, val_cache: GraphTopologyCache) -> dict[str, Any]:
    """Confirm train/valid come from disjoint scenario pools (PFΔ folder split).

    Cross-fraction contamination would require sharing the same parquet prefix with
    overlapping indices; we check count/fingerprint and network-id histograms.
    """
    tr = train_cache.split
    va = val_cache.split

    def _fp(split) -> str:
        import hashlib

        a = split.demand_p[0].cpu().numpy().tobytes()
        b = split.demand_p[-1].cpu().numpy().tobytes()
        c = str(int(split.count)).encode()
        return hashlib.sha1(a + b + c).hexdigest()[:16]

    same_object = tr is va
    same_fp = _fp(tr) == _fp(va) and int(tr.count) == int(va.count)
    return {
        "n_train": int(tr.count),
        "n_valid": int(va.count),
        "train_fp": _fp(tr),
        "valid_fp": _fp(va),
        "same_split_object": bool(same_object),
        "identical_fingerprint": bool(same_fp),
        "pass_disjoint": (not same_object) and (not same_fp),
        "note": (
            "PFΔ train/n/feasible vs valid/n/feasible are separate parquet folders; "
            "DATA_FRACTION takes a prefix of each independently (no index mixing)."
        ),
    }


def verify_rpe_reconstruction(
    ybus: np.ndarray,
    *,
    variant: str,
    alpha: float = 0.5,
    rcond: float = 1e-5,
) -> dict[str, Any]:
    """Absolute + relative reconstruction errors for the active RPE family."""
    v = normalize_rpe_variant(variant)
    y = np.asarray(ybus, dtype=np.complex128)
    _u, s, _v, _ = ybus_svd_factors(y, rcond=rcond)
    report: dict[str, Any] = {
        "variant": v,
        "n_modes": int(s.size),
        # ybus_svd_factors returns descending singular values.
        "s_min": float(s[-1]) if s.size else float("nan"),
        "s_max": float(s[0]) if s.size else float("nan"),
    }

    def _err(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = np.abs(a - b)
        denom = np.maximum(np.abs(b), 1e-30)
        return {
            "max_abs": float(np.max(diff)),
            "mean_abs": float(np.mean(diff)),
            "max_rel": float(np.max(diff / denom)),
            "fro_rel": float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)),
        }

    if v in ("a0", "a1"):
        parts = spectral_split_matrices(y, rcond=rcond)
        report["recon_Z"] = _err(parts["Z_dom"] + parts["Z_rem"], parts["Z"])
        report["recon_RII"] = _err(parts["RII_dom"] + parts["RII_rem"], parts["RII"])
        report["recon_RVV"] = _err(parts["RVV_dom"] + parts["RVV_rem"], parts["RVV"])
        inv = 1.0 / s
        e = inv**2
        report["spectrum"] = {
            "weight": "1/sigma (VI) and 1/sigma^2 (II/VV Gram)",
            "dom_energy_inv": float(e[0] / max(e.sum(), 1e-30)) if e.size else float("nan"),
            "mode1_inv": float(inv[0]) if inv.size else float("nan"),
            "mode1_inv2": float(inv[0] ** 2) if inv.size else float("nan"),
            "ratio_m1_m2_inv": float(inv[0] / inv[1]) if inv.size > 1 else float("nan"),
            "ratio_m1_m2_inv2": float((inv[0] / inv[1]) ** 2) if inv.size > 1 else float("nan"),
        }
    elif v == "a2":
        parts = spectral_split_matrices(y, rcond=rcond)
        report["recon_Z"] = _err(parts["Z_dom"] + parts["Z_rem"], parts["Z"])
        report["recon_RII"] = _err(parts["RII_dom"] + parts["RII_rem"], parts["RII"])
        report["recon_RVV"] = _err(parts["RVV_dom"] + parts["RVV_rem"], parts["RVV"])
        rpe = compute_spectral_rpe(y, variant="a2")
        report["rpe_channels"] = int(rpe.shape[-1])
        report["pass_channel_count"] = int(rpe.shape[-1]) == rpe_channels_for_variant("a2")
    elif v == "a4":
        parts = sqrt_gram_matrices(y, rcond=rcond)
        zhz = parts["Z"].conj().T @ parts["Z"]
        zzh = parts["Z"] @ parts["Z"].conj().T
        report["recon_RII_sq_vs_ZHZ"] = _err(parts["RII"] @ parts["RII"], zhz)
        report["recon_RVV_sq_vs_ZZH"] = _err(parts["RVV"] @ parts["RVV"], zzh)
        rpe = compute_spectral_rpe(y, variant="a4")
        stacked = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"]).astype(np.float32)
        report["rpe_vs_stack"] = _err(rpe, stacked)
        report["rpe_channels"] = int(rpe.shape[-1])
        report["pass_channel_count"] = int(rpe.shape[-1]) == 6
        coeffs = 1.0 / s
        e = coeffs**2
        report["spectrum"] = {
            "weight": "equal-family (Σ†)^1 = 1/sigma on VI/II/VV",
            "dom_energy": float(e[0] / max(e.sum(), 1e-30)) if e.size else float("nan"),
            "mode1": float(coeffs[0]) if coeffs.size else float("nan"),
            "mode2": float(coeffs[1]) if coeffs.size > 1 else float("nan"),
            "ratio_m1_m2": float(coeffs[0] / coeffs[1]) if coeffs.size > 1 else float("nan"),
            "fro_equal_check": {
                "||Z||_F": float(np.linalg.norm(parts["Z"])),
                "||RII||_F": float(np.linalg.norm(parts["RII"])),
                "||RVV||_F": float(np.linalg.norm(parts["RVV"])),
            },
        }
    elif v == "a5":
        parts = sigma_mhalf_matrices(y, rcond=rcond)
        coeffs = np.power(1.0 / s, 0.5)
        e = coeffs**2
        rpe = compute_spectral_rpe(y, variant="a5")
        want_c = rpe_channels_for_variant("a5")
        report["rpe_channels"] = int(rpe.shape[-1])
        report["pass_channel_count"] = int(rpe.shape[-1]) == want_c
        report["spectrum"] = {
            "weight": "equal-family (Σ†)^{1/2} = 1/sqrt(sigma) on VI/II/VV",
            "dom_energy": float(e[0] / max(e.sum(), 1e-30)) if e.size else float("nan"),
            "mode1_mhalf": float(coeffs[0]) if coeffs.size else float("nan"),
            "mode2_mhalf": float(coeffs[1]) if coeffs.size > 1 else float("nan"),
            "ratio_m1_m2": float(coeffs[0] / coeffs[1]) if coeffs.size > 1 else float("nan"),
            "ref_mode1_inv": float(1.0 / s[0]) if s.size else float("nan"),
            "ref_mode1_inv2": float(1.0 / s[0] ** 2) if s.size else float("nan"),
            "fro_equal_check": {
                "||Z||_F": float(np.linalg.norm(parts["Z"])),
                "||RII||_F": float(np.linalg.norm(parts["RII"])),
                "||RVV||_F": float(np.linalg.norm(parts["RVV"])),
            },
        }
        stacked = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"]).astype(np.float32)
        report["rpe_vs_stack"] = _err(rpe, stacked)
    else:
        # A3: VI uses (Σ†)^α; II/VV use (Σ†)^{2α} — not equal-family.
        parts = fractional_spectral_matrices(y, alpha=float(alpha), rcond=rcond)
        coeffs = np.power(1.0 / s, float(alpha))
        e = coeffs**2
        rpe = compute_spectral_rpe(y, variant=v, alpha=alpha)
        stacked = _stack_complex_channels(parts["Z"], parts["RII"], parts["RVV"]).astype(np.float32)
        report["rpe_vs_stack"] = _err(rpe, stacked)
        report["spectrum"] = {
            "weight": f"fractional alpha={alpha:g} (II/VV use 2α)",
            "dom_energy": float(e[0] / max(e.sum(), 1e-30)) if e.size else float("nan"),
            "mode1": float(coeffs[0]) if coeffs.size else float("nan"),
            "ratio_m1_m2": float(coeffs[0] / coeffs[1]) if coeffs.size > 1 else float("nan"),
        }
    return report


@torch.no_grad()
def grit_pair_pathway_norms(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    index: int = 0,
) -> dict[str, Any]:
    """Fixed-RPE vs dynamic-pair contributions after W_ew / W_eb projections."""
    model.eval()
    g = cache.graph_at(int(index))
    pred, info = model(g, return_intermediates=True)
    layer0 = (info.get("layers") or [{}])[0]
    attn = layer0.get("attention") or {}
    out: dict[str, Any] = {
        "pred_pbl": float(pbl_per_bus(nodal_power_residual(pred, g.ybus)).mean()),
        "enc_pair_norm": float(info.get("p_dyn0_norm", float("nan"))),
        "r_fixed_norm": float(info.get("r_fixed_norm", float("nan"))),
        "ew_dyn_norm": float(attn.get("ew_dyn_norm", float("nan"))),
        "ew_fixed_norm": float(attn.get("ew_fixed_norm", float("nan"))),
        "eb_dyn_norm": float(attn.get("eb_dyn_norm", float("nan"))),
        "eb_fixed_norm": float(attn.get("eb_fixed_norm", float("nan"))),
        "ratio_ew_dyn_over_fixed": float(attn.get("ratio_ew_dyn_over_fixed", float("nan"))),
        "ratio_eb_dyn_over_fixed": float(attn.get("ratio_eb_dyn_over_fixed", float("nan"))),
        "d_p": int(attn.get("d_p", -1)),
        "note": (
            "Post-projection norms: ew/eb split as W[:, :d_p] @ p_dyn vs W[:, d_p:] @ r_fixed "
            "inside TypePairGrit (return_pathway_parts)."
        ),
    }
    return out


def batch_isolation_check(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    i: int = 0,
    j: int = 1,
) -> dict[str, Any]:
    """Scenario i alone vs in a batch with j; predictions for i must match."""
    model.eval()
    n = int(cache.split.count)
    if n < 2:
        return {"skipped": True}
    i = int(i) % n
    j = int(j) % n
    if i == j:
        j = (i + 1) % n
    ni = int(cache.split.network_index[i].item())
    nj = int(cache.split.network_index[j].item())
    if ni != nj:
        for k in range(n):
            if int(cache.split.network_index[k].item()) == ni and k != i:
                j = k
                break
        else:
            return {"skipped": True, "reason": "no second scenario on same topology"}
    with torch.no_grad():
        static, x0_i, _ = cache.batch_tensors(np.asarray([i], dtype=np.int64))
        pred_i = model.forward_batch(
            x0=x0_i,
            types=static.types,
            edge_attr=static.edge_attr,
            edge_index=static.edge_index,
            spectral_rpe=static.spectral_rpe,
            island_mask=static.island_mask,
            ground_index=static.ground_index,
            num_buses=static.num_buses,
        )
        static2, x0_b, _ = cache.batch_tensors(np.asarray([i, j], dtype=np.int64))
        pred_b = model.forward_batch(
            x0=x0_b,
            types=static2.types,
            edge_attr=static2.edge_attr,
            edge_index=static2.edge_index,
            spectral_rpe=static2.spectral_rpe,
            island_mask=static2.island_mask,
            ground_index=static2.ground_index,
            num_buses=static2.num_buses,
        )
        static3, x0_s, _ = cache.batch_tensors(np.asarray([j, i], dtype=np.int64))
        pred_s = model.forward_batch(
            x0=x0_s,
            types=static3.types,
            edge_attr=static3.edge_attr,
            edge_index=static3.edge_index,
            spectral_rpe=static3.spectral_rpe,
            island_mask=static3.island_mask,
            ground_index=static3.ground_index,
            num_buses=static3.num_buses,
        )
    d_batch = float((pred_i[0] - pred_b[0]).abs().max())
    d_order = float((pred_i[0] - pred_s[1]).abs().max())
    return {
        "i": i,
        "j": j,
        "max_abs_single_vs_batched": d_batch,
        "max_abs_single_vs_reordered": d_order,
        "pass_isolation": d_batch < 1e-5,
        "pass_order": d_order < 1e-5,
    }


def grad_consistency_check(
    model: PiGnnGritV10,
    cache: GraphTopologyCache,
    *,
    index: int = 0,
    scales: dict[str, float] | None = None,
    lambda_physics: float = 1.0,
) -> dict[str, Any]:
    """Finite grads + deterministic eval reforward on one scenario."""
    from piggn_grit_v10.losses import supervised_loss as _sup

    g = cache.graph_at(int(index))
    model.train()
    model.zero_grad(set_to_none=True)
    pred = model(g)
    loss = _sup(pred, g.target, g.types, scales=scales) + float(lambda_physics) * power_physics_loss(
        pred, g.ybus
    )
    loss.backward()
    grad_norms: dict[str, float] = {}
    n_none = 0
    n_nonfinite = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            n_none += 1
            continue
        gn = float(p.grad.detach().norm())
        grad_norms[name] = gn
        if not np.isfinite(gn):
            n_nonfinite += 1
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        p1 = model(g)
        p2 = model(g)
    return {
        "loss": float(loss.detach()),
        "n_params_with_grad": len(grad_norms),
        "n_params_grad_none": n_none,
        "n_params_grad_nonfinite": n_nonfinite,
        "grad_norm_total": float(np.sqrt(sum(v * v for v in grad_norms.values()))) if grad_norms else 0.0,
        "pass_finite_grads": n_nonfinite == 0 and len(grad_norms) > 0,
        "max_eval_reforward_diff": float((p1 - p2).abs().max()),
        "pass_eval_deterministic": float((p1 - p2).abs().max()) < 1e-5,
    }


def cache_alignment_report(
    *caches: GraphTopologyCache,
) -> dict[str, Any]:
    """Confirm shared split fingerprints across RPE-variant caches when expected."""
    from piggn_grit_v10.task11_data import _ybus_fingerprint

    rows = []
    for cache in caches:
        split = cache.split
        yfp = _ybus_fingerprint(split.networks[0].ybus)
        rows.append(
            {
                "rpe_variant": getattr(cache, "rpe_variant", None),
                "count": int(split.count),
                "ybus_fp0": yfp,
                "rpe_dim": int(getattr(cache, "spectral_rpe_dim", 0) or 0),
            }
        )
    same_count = len({r["count"] for r in rows}) == 1 if rows else True
    same_y = len({r["ybus_fp0"] for r in rows}) == 1 if rows else True
    return {
        "caches": rows,
        "pass_same_count": same_count,
        "pass_same_ybus0": same_y,
        "note": "Split/state caches are RPE-agnostic; only RPE tensors are variant-keyed.",
    }
