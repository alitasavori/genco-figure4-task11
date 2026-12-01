"""Train PI-GNN–GRIT v1.0 on PFΔ Task 1.1 IEEE 57 (disjoint train/val, feasible test)."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from piggn_grit_v10.arch_variants import (
    COMBINE_LATER_NOTES,
    configure_arch,
    experiment_tag_for_arch,
    is_isolated_arch_variant,
    normalize_arch_variant,
    out_prefix_for_arch,
    parse_a8_beta,
    parse_arch_variant_from_env,
    resolve_arch_flags,
    rpe_key_for_arch,
)
from piggn_grit_v10.losses import (
    DEFAULT_SUPERVISED_SCALES,
    fit_branch_dtheta_scale,
    fit_supervised_scales,
    power_physics_loss,
    power_physics_loss_balanced,
    power_physics_pbl,
    supervised_loss_components,
    total_train_loss,
)
from piggn_grit_v10.metrics import format_pbl_report
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10
from piggn_grit_v10.periodic_diagnostics import (
    is_periodic_diag_epoch,
    run_periodic_diagnostics,
    wants_periodic_diagnostics,
)
from piggn_grit_v10.rpe import (
    A4_EXPERIMENT_TAG,
    A5_EXPERIMENT_TAG,
    DEFAULT_RPE_ALPHA,
    DEFAULT_RPE_VARIANT,
    RpeNormStats,
    active_rpe_feature_names,
    active_rpe_variant,
    channel_stats_report,
    compute_spectral_rpe,
    configure_rpe,
    experiment_tag_for_variant,
    is_isolated_rpe_variant,
    normalize_rpe_variant,
    rpe_channels_for_variant,
    spectral_energy_diagnostics,
    variant_uses_standardization,
)
from piggn_grit_v10.rpe_ablation import run_checkpoint_edge_feature_ablation, wants_rpe_ablation
from piggn_grit_v10.task11_data import (
    DEFAULT_LR,
    GraphTopologyCache,
    TEST_CATEGORIES,
    fit_rpe_norm_from_split,
    load_test_category,
    load_train_split,
    load_valid_split,
    parse_data_fraction,
    parse_epochs,
    parse_seeds,
    resolve_data_root,
    split_pbl_report,
)
from storage import COLAB_MYDRIVE, in_colab, mount_drive

# Mirror TPGT Drive layout (``train_tpgt_task11.google_drive_root`` / Foundation Model).
WINDOWS_DRIVE = Path(r"K:\My Drive")
FOUNDATION_MODEL_DIRNAME = "Foundation Model"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rpe_norm_state(rpe_norm: RpeNormStats | None) -> dict | None:
    if rpe_norm is None:
        return None
    return {"mean": rpe_norm.mean.tolist(), "std": rpe_norm.std.tolist()}


def state_error_report(model: PiGnnGritV10, cache: GraphTopologyCache, max_cases: int = 256) -> dict[str, float]:
    """Mean abs errors on unknowns (V, θ, PV Q, slack P/Q) over up to ``max_cases``."""
    from piggn_grit_v10.graph import TYPE_PQ, TYPE_PV, TYPE_SLACK
    from piggn_grit_v10.losses import angle_wrap_error

    model.eval()
    n = min(int(cache.split.count), max_cases)
    acc = {k: 0.0 for k in ("dV", "dtheta", "dQ_pv", "dP_slack", "dQ_slack")}
    counts = {k: 0 for k in acc}
    with torch.no_grad():
        for i in range(n):
            g = cache.graph_at(i)
            pred = model(g)
            types = g.types
            pq, pv, slack = types == TYPE_PQ, types == TYPE_PV, types == TYPE_SLACK
            if pq.any():
                acc["dV"] += (pred[pq, 2] - g.target[pq, 2]).abs().sum().item()
                acc["dtheta"] += angle_wrap_error(pred[pq, 3], g.target[pq, 3]).abs().sum().item()
                counts["dV"] += int(pq.sum())
                counts["dtheta"] += int(pq.sum())
            if pv.any():
                acc["dQ_pv"] += (pred[pv, 1] - g.target[pv, 1]).abs().sum().item()
                acc["dtheta"] += angle_wrap_error(pred[pv, 3], g.target[pv, 3]).abs().sum().item()
                counts["dQ_pv"] += int(pv.sum())
                counts["dtheta"] += int(pv.sum())
            if slack.any():
                acc["dP_slack"] += (pred[slack, 0] - g.target[slack, 0]).abs().sum().item()
                acc["dQ_slack"] += (pred[slack, 1] - g.target[slack, 1]).abs().sum().item()
                counts["dP_slack"] += int(slack.sum())
                counts["dQ_slack"] += int(slack.sum())
    model.train()
    return {k: (acc[k] / counts[k] if counts[k] else float("nan")) for k in acc}


CHECKPOINT_EVERY = 3
PROGRESS_EVERY_STEPS = 50
PROGRESS_EVERY_SECONDS = 60.0


def fraction_slug(fraction: float) -> str:
    """Stable folder tag: 1.0 → f1, 0.1 → f0p1."""
    if abs(float(fraction) - 1.0) < 1e-12:
        return "f1"
    text = f"{float(fraction):.6g}".replace(".", "p")
    return f"f{text}"


# Untagged folder from early Colab runs (before fraction-tagged outs).
LEGACY_OUT_DIR = Path("results/piggn_grit_v10_case57_pfdelta")
V10_OUT_PREFIX = "piggn_grit_v10_case57_pfdelta"
# A4 / sqrt-gram: distinct stem so resume never picks A0–A3 / legacy last.pt.
A4_OUT_PREFIX = "piggn_grit_v11_case57_rpe_sqrtgram"
# A5 / σ^{-1/2}: separate stem from A4 and legacy.
A5_OUT_PREFIX = "piggn_grit_v12_case57_rpe_sigma_mhalf"
# Back-compat alias (A0–A3 family). Prefer ``experiment_out_prefix``.
EXPERIMENT_OUT_PREFIX = V10_OUT_PREFIX


def google_drive_root() -> Path | None:
    """Colab MyDrive after mount, or the Windows Google Drive client root."""
    if in_colab():
        return mount_drive()
    if WINDOWS_DRIVE.is_dir():
        return WINDOWS_DRIVE
    return None


def foundation_model_root(drive: Path | None = None) -> Path | None:
    """``MyDrive/Foundation Model`` for Colab (and optional local Drive opt-in).

    Default local / non-Colab keeps relative ``results/…`` under the repo.
    Set ``PIGGN_USE_DRIVE_OUT=1`` to mirror TPGT's Windows ``K:\\My Drive\\Foundation Model``.
    """
    if drive is None:
        drive = google_drive_root()
    if drive is None:
        return None
    foundation = drive / FOUNDATION_MODEL_DIRNAME
    if in_colab():
        return foundation
    use_drive = os.environ.get("PIGGN_USE_DRIVE_OUT", "").strip() in (
        "1",
        "true",
        "True",
        "yes",
        "YES",
    )
    if use_drive and foundation.is_dir():
        return foundation
    return None


def is_persistent_drive_path(path: Path) -> bool:
    """True when ``path`` lives under Colab MyDrive or the Windows Google Drive client."""
    resolved = path.expanduser().resolve()
    markers = (
        Path("/content/drive/MyDrive"),
        Path("/content/drive/My Drive"),
        WINDOWS_DRIVE,
        COLAB_MYDRIVE,
    )
    for marker in markers:
        try:
            if marker.is_dir() and resolved.is_relative_to(marker.resolve()):
                return True
        except (OSError, ValueError):
            continue
    text = str(resolved).replace("\\", "/").lower()
    return "/content/drive/mydrive" in text or "/my drive/foundation model" in text


def require_persistent_output_dir(path: Path, *, purpose: str) -> Path:
    """Create ``path`` and refuse ephemeral ``/content/...`` outputs on Colab."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if in_colab() and not is_persistent_drive_path(path):
        raise RuntimeError(
            f"{purpose} must write under Google Drive (MyDrive/Foundation Model/...), "
            f"got ephemeral path {path}. Mount Drive and re-run the prep cell."
        )
    return path


def experiment_out_prefix(variant: str | None = None) -> str:
    """Run-folder stem for the active arch / RPE experiment family."""
    try:
        return out_prefix_for_arch(variant)
    except ValueError:
        v = normalize_rpe_variant(variant)
        if v == "a4":
            return A4_OUT_PREFIX
        if v == "a5":
            return A5_OUT_PREFIX
        return V10_OUT_PREFIX


def default_out_dir(fraction: float, variant: str | None = None) -> Path:
    """Run folder: Drive ``Foundation Model/<stem>_f*`` on Colab; local ``results/<stem>_f*``.

    Example Colab path::

        /content/drive/MyDrive/Foundation Model/piggn_grit_v13_case57_a6_rpe_std_k5_f1
    """
    prefix = experiment_out_prefix(variant)
    name = f"{prefix}_{fraction_slug(fraction)}"
    foundation = foundation_model_root()
    if foundation is not None:
        return foundation / name
    return Path("results") / name


def resolve_out_dir(
    path: Path | str | None,
    fraction: float,
    *,
    variant: str | None = None,
    purpose: str = "PI-GNN–GRIT",
) -> Path:
    """Resolve ``--out`` / default and require Drive persistence on Colab."""
    if path is not None:
        out = Path(path)
    else:
        if in_colab() and google_drive_root() is None:
            raise RuntimeError(
                f"{purpose}: Google Drive is not mounted; run the Colab prep / "
                "Drive mount cell so outputs land under MyDrive/Foundation Model/..."
            )
        out = default_out_dir(fraction, variant=variant)
    return require_persistent_output_dir(out, purpose=purpose)


def allow_cross_fraction_resume() -> bool:
    """Cross-fraction sibling resume is blocked unless explicitly opted in."""
    return os.environ.get("ALLOW_CROSS_FRACTION_RESUME", "").strip() in (
        "1",
        "true",
        "True",
        "yes",
        "YES",
    )


def parse_fraction_from_out_dir(path: Path | str) -> float | None:
    """Extract DATA_FRACTION from ``…_f0p3`` / ``…_f1`` stem; None if untagged."""
    import re

    name = Path(path).name
    m = re.search(r"_f(\d+)p(\d+)$", name)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    m = re.search(r"_f(\d+)$", name)
    if m:
        return float(m.group(1))
    return None


def _fractions_match(a: float | None, b: float, *, tol: float = 1e-9) -> bool:
    if a is None:
        # Untagged / legacy: treat as compatible only when cross-fraction is allowed,
        # or when the requested fraction is exactly 1.0 (legacy often means full data).
        return allow_cross_fraction_resume() or abs(float(b) - 1.0) < tol
    return abs(float(a) - float(b)) <= tol


def candidate_resume_dirs(
    out_dir: Path,
    fraction: float,
    *,
    variant: str | None = None,
) -> list[Path]:
    """Ordered unique run folders that may hold a compatible ``seed_*/last.pt``.

    Prefer the current fraction-tagged out, then (A0–A3 only) legacy untagged,
    then other siblings of the **same experiment stem**. Isolated A4/A5 never
    fall back to ``…_pfdelta`` / each other.

    Cross-fraction siblings (``_f0p3`` vs ``_f1``) are **excluded by default**;
    set ``ALLOW_CROSS_FRACTION_RESUME=1`` to re-enable the old fallback behaviour.
    """
    try:
        v = normalize_arch_variant(variant)
        isolated = is_isolated_arch_variant(v)
    except ValueError:
        v = normalize_rpe_variant(variant)
        isolated = is_isolated_rpe_variant(v)
    prefix = experiment_out_prefix(v)
    tagged = default_out_dir(fraction, variant=v)
    ordered: list[Path] = [Path(out_dir), tagged]
    cross_ok = allow_cross_fraction_resume()
    foundation = foundation_model_root()
    if not isolated and (cross_ok or abs(float(fraction) - 1.0) < 1e-12):
        ordered.append(LEGACY_OUT_DIR)
        if foundation is not None:
            ordered.append(foundation / LEGACY_OUT_DIR.name)
    # Scan Drive Foundation Model (or local results/) for same-stem siblings.
    parents: list[Path] = []
    for parent in (Path(out_dir).parent, Path("results"), foundation):
        if parent is None:
            continue
        if parent not in parents:
            parents.append(parent)
    siblings: list[tuple[float, Path]] = []
    seen_child: set[str] = set()
    for parent in parents:
        if not parent.is_dir():
            continue
        for child in parent.iterdir():
            if not child.is_dir():
                continue
            name = child.name
            if not isolated and name == LEGACY_OUT_DIR.name:
                continue
            if not name.startswith(f"{prefix}_"):
                continue
            key = str(child.resolve()) if child.exists() else str(child)
            if key in seen_child:
                continue
            seen_child.add(key)
            child_frac = parse_fraction_from_out_dir(child)
            if not cross_ok and not _fractions_match(child_frac, fraction):
                continue
            mtime = 0.0
            for last in child.glob("seed_*/last.pt"):
                try:
                    mtime = max(mtime, last.stat().st_mtime)
                except OSError:
                    pass
            siblings.append((mtime, child))
    siblings.sort(key=lambda t: t[0], reverse=True)
    ordered.extend(path for _, path in siblings)

    uniq: list[Path] = []
    seen: set[str] = set()
    for path in ordered:
        # Always keep current out_dir / tagged path even if fraction tag parse fails.
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(path)
    return uniq


def iter_resume_checkpoints(
    out_dir: Path,
    *,
    fraction: float,
    seed: int,
    variant: str | None = None,
) -> tuple[list[Path], list[Path]]:
    """Return ``(existing last.pt paths in search order, searched seed dirs)``."""
    searched: list[Path] = []
    found: list[Path] = []
    for root in candidate_resume_dirs(out_dir, fraction, variant=variant):
        seed_root = root / f"seed_{seed}"
        searched.append(seed_root)
        last = seed_root / "last.pt"
        if last.is_file():
            found.append(last)
    return found, searched


def resolve_resume_checkpoint(
    out_dir: Path,
    *,
    fraction: float,
    seed: int,
    variant: str | None = None,
) -> tuple[Path | None, list[Path]]:
    """Return ``(first last.pt path or None, searched seed dirs)``."""
    found, searched = iter_resume_checkpoints(
        out_dir, fraction=fraction, seed=seed, variant=variant
    )
    return (found[0] if found else None), searched


def _save_checkpoint(
    *,
    path: Path,
    model: PiGnnGritV10,
    cfg: PiGnnGritConfig,
    seed: int,
    epoch: int,
    epochs: int,
    rpe_norm: RpeNormStats | None,
    val_pbl: float | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    rpe_variant: str | None = None,
    arch_variant: str | None = None,
    supervised_scales: dict[str, float] | None = None,
    data_fraction: float | None = None,
    dtheta_scale: float | None = None,
    gamma_theta: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer explicit arch_variant; else rpe_variant (legacy callers); else cfg.
    if arch_variant is not None:
        arch = normalize_arch_variant(arch_variant)
    elif rpe_variant is not None:
        try:
            arch = normalize_arch_variant(rpe_variant)
        except ValueError:
            arch = str(rpe_variant).strip().lower()
    else:
        arch = normalize_arch_variant(
            getattr(cfg, "arch_variant", None) or DEFAULT_RPE_VARIANT
        )
    # Persist both arch id and RPE construction key (a6 → a5 key, etc.).
    try:
        rpe_key = rpe_key_for_arch(arch)
    except ValueError:
        rpe_key = str(arch)
    if rpe_variant is not None:
        try:
            rpe_key = normalize_rpe_variant(rpe_variant)
        except ValueError:
            rpe_key = str(rpe_variant)
    channels = int(getattr(cfg, "rpe_dim", 0) or rpe_channels_for_variant(rpe_key))
    payload = {
        "model": model.state_dict(),
        "config": cfg,
        "seed": seed,
        "epoch": epoch,
        "epochs": epochs,
        "rpe_norm": _rpe_norm_state(rpe_norm),
        "rpe_variant": rpe_key,
        "arch_variant": arch,
        "rpe_channels": channels,
        "k_layers": int(getattr(cfg, "k_layers", 3)),
        "experiment_tag": experiment_tag_for_arch(arch)
        or experiment_tag_for_variant(rpe_key),
    }
    # Persist A8/A9 intermediate-sup betas alongside arch metadata.
    a8_beta = getattr(cfg, "a8_beta", None)
    if a8_beta:
        payload["a8_beta"] = [float(x) for x in a8_beta]
    elif bool(getattr(cfg, "intermediate_sup", False)):
        payload["a8_beta"] = list(parse_a8_beta(int(getattr(cfg, "k_layers", 5))))
    if val_pbl is not None:
        payload["val_pbl_mean"] = float(val_pbl)
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if supervised_scales is not None:
        payload["supervised_scales"] = {k: float(v) for k, v in supervised_scales.items()}
    if data_fraction is not None:
        payload["data_fraction"] = float(data_fraction)
    if dtheta_scale is not None:
        payload["dtheta_scale"] = float(dtheta_scale)
    if gamma_theta is not None:
        payload["gamma_theta"] = float(gamma_theta)
    torch.save(payload, path)
    print(f"wrote {path}", flush=True)


def _scales_from_payload(payload: dict) -> dict[str, float] | None:
    raw = payload.get("supervised_scales")
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for key in ("P", "Q", "V", "theta"):
        if key not in raw:
            return None
        out[key] = float(raw[key])
    return out


def _load_pbl_history(seed_dir: Path) -> list[dict[str, float]]:
    hist_path = seed_dir / "pbl_history.json"
    if not hist_path.is_file():
        return []
    try:
        raw = json.loads(hist_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(x) for x in raw if isinstance(x, dict)]
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return []


def _append_pbl_history(history: list[dict[str, float]], row: dict[str, float]) -> None:
    """Append or replace the entry for ``row['epoch']`` (safe if a checkpoint is re-run)."""
    ep = float(row["epoch"])
    for i, old in enumerate(history):
        if float(old.get("epoch", -1)) == ep:
            history[i] = row
            return
    history.append(row)


def _checkpoint_config_compatible(
    payload: dict,
    model: PiGnnGritV10,
    *,
    rpe_variant: str | None = None,
    arch_variant: str | None = None,
) -> str | None:
    """Return a short reason if checkpoint config is incompatible, else None.

    Strictly rejects arch / RPE / k_layers / channel mismatches (prevents loading
    A5 3-layer into A6 5-layer, A2 12-ch into A4 6-ch, cross-stem resumes, etc.).
    """
    mismatches: list[str] = []
    want_arch = (
        normalize_arch_variant(arch_variant)
        if arch_variant is not None
        else normalize_arch_variant(getattr(model.cfg, "arch_variant", None))
    )
    ckpt_arch = payload.get("arch_variant") or payload.get("rpe_variant")
    if ckpt_arch is not None and want_arch is not None:
        try:
            got_a = normalize_arch_variant(str(ckpt_arch))
        except ValueError:
            got_a = str(ckpt_arch).strip().lower()
        if got_a != want_arch:
            mismatches.append(f"arch_variant: ckpt={ckpt_arch!r} now={want_arch!r}")

    want_rpe = None
    if rpe_variant is not None:
        try:
            want_rpe = normalize_rpe_variant(rpe_variant)
        except ValueError:
            want_rpe = str(rpe_variant).strip().lower()
    elif want_arch is not None:
        want_rpe = rpe_key_for_arch(want_arch)
    ckpt_variant = payload.get("rpe_variant")
    if ckpt_variant is not None and want_rpe is not None:
        try:
            got_v = normalize_rpe_variant(str(ckpt_variant))
        except ValueError:
            got_v = str(ckpt_variant).strip().lower()
        # a6 checkpoints may store rpe_key=a5; accept matching construction key.
        if got_v != want_rpe and not (
            want_arch == "a6" and got_v in ("a5", "a6") and want_rpe in ("a5", "a6")
        ):
            mismatches.append(f"rpe_variant: ckpt={ckpt_variant!r} now={want_rpe!r}")
    ckpt_channels = payload.get("rpe_channels")
    want_channels = int(getattr(model.cfg, "rpe_dim", 0) or 0)
    if ckpt_channels is not None and want_channels > 0:
        if int(ckpt_channels) != want_channels:
            mismatches.append(
                f"rpe_channels: ckpt={ckpt_channels!r} now={want_channels!r}"
            )
    ckpt_k = payload.get("k_layers")
    want_k = int(getattr(model.cfg, "k_layers", 0) or 0)
    if ckpt_k is not None and want_k > 0 and int(ckpt_k) != want_k:
        mismatches.append(f"k_layers: ckpt={ckpt_k!r} now={want_k!r}")

    cfg = payload.get("config")
    if cfg is not None:
        want = model.cfg
        fields = ("d", "d_e", "d_p", "k_layers", "heads", "rpe_dim", "edge_raw_dim")
        if isinstance(cfg, PiGnnGritConfig):
            got = {k: getattr(cfg, k, None) for k in fields}
        elif isinstance(cfg, dict):
            got = {k: cfg.get(k) for k in fields if k in cfg}
        else:
            got = {}
        for key, val in got.items():
            if val is None:
                continue
            if int(val) != int(getattr(want, key)):
                mismatches.append(f"{key}: ckpt={val!r} now={getattr(want, key)!r}")
    if mismatches:
        return "config mismatch (" + "; ".join(mismatches) + ")"
    return None


def _try_load_resume_payload(
    last_path: Path,
    *,
    model: PiGnnGritV10,
    opt: torch.optim.Optimizer,
    device: torch.device,
    quiet: bool = False,
    rpe_variant: str | None = None,
    arch_variant: str | None = None,
) -> tuple[dict | None, str | None]:
    """Try to load ``last.pt``. Returns ``(payload, error_reason)``."""
    try:
        payload = torch.load(last_path, map_location=device, weights_only=False)
    except TypeError:
        try:
            payload = torch.load(last_path, map_location=device)
        except Exception as exc:  # noqa: BLE001
            return None, f"load failed: {exc}"
    except Exception as exc:  # noqa: BLE001 — corrupt ckpt
        return None, f"load failed: {exc}"
    if not isinstance(payload, dict) or "model" not in payload:
        return None, "missing model weights"
    cfg_reason = _checkpoint_config_compatible(
        payload,
        model,
        rpe_variant=rpe_variant,
        arch_variant=arch_variant,
    )
    if cfg_reason is not None:
        return None, cfg_reason
    try:
        incompatible = model.load_state_dict(payload["model"], strict=True)
        missing = list(getattr(incompatible, "missing_keys", []) or [])
        unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
        if missing or unexpected:
            return None, f"state_dict keys missing={missing} unexpected={unexpected}"
    except Exception as exc:  # noqa: BLE001
        return None, f"incompatible weights: {exc}"
    if "optimizer" in payload:
        try:
            opt.load_state_dict(payload["optimizer"])
        except Exception as exc:  # noqa: BLE001
            if not quiet:
                print(f"[piggn] optimizer state ignored ({exc}); fresh AdamW", flush=True)
    elif not quiet:
        print("[piggn] checkpoint has no optimizer state; fresh AdamW", flush=True)
    return payload, None


def _try_resume(
    *,
    seed_dir: Path,
    out_dir: Path,
    fraction: float,
    seed: int,
    model: PiGnnGritV10,
    opt: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    allow_resume: bool,
    rpe_variant: str | None = None,
    arch_variant: str | None = None,
) -> tuple[int, list[dict[str, float]], dict[str, float] | None]:
    """Load ``last.pt`` from current or same-fraction sibling dirs.

    Returns ``(start_epoch, pbl_history, supervised_scales_from_ckpt_or_None)``.
    Cross-fraction siblings are blocked unless ``ALLOW_CROSS_FRACTION_RESUME=1``.
    """
    pbl_history = _load_pbl_history(seed_dir)
    local_last = seed_dir / "last.pt"
    # Prefer explicit arch_variant; else treat rpe_variant as the experiment id
    # (legacy a0–a5 callers pass only rpe_variant). Fall back to model.cfg last.
    if arch_variant is not None:
        arch = normalize_arch_variant(arch_variant)
    elif rpe_variant is not None:
        try:
            arch = normalize_arch_variant(rpe_variant)
        except ValueError:
            arch = normalize_rpe_variant(rpe_variant)
    else:
        arch = normalize_arch_variant(getattr(model.cfg, "arch_variant", None))
    variant = arch  # resume dirs keyed by experiment stem
    try:
        rpe_key = rpe_key_for_arch(arch)
    except ValueError:
        rpe_key = str(arch)
    if rpe_variant is not None:
        try:
            rpe_key = normalize_rpe_variant(rpe_variant)
        except ValueError:
            rpe_key = str(rpe_variant)
    cross_ok = allow_cross_fraction_resume()
    if not allow_resume:
        if local_last.is_file():
            print(
                f"[piggn] resume disabled — ignoring {local_last} (fresh train from epoch 1)",
                flush=True,
            )
        else:
            print("[piggn] resume disabled — starting epoch 1", flush=True)
        return 1, [], None

    if not cross_ok:
        print(
            "[piggn] resume: cross-fraction sibling search OFF "
            "(set ALLOW_CROSS_FRACTION_RESUME=1 to allow)",
            flush=True,
        )

    candidates, searched = iter_resume_checkpoints(
        out_dir, fraction=fraction, seed=seed, variant=variant
    )
    if not candidates:
        dirs_s = ", ".join(str(p) for p in searched) or str(seed_dir)
        print(
            f"[piggn] resume: no last.pt in {dirs_s}; starting epoch 1",
            flush=True,
        )
        return 1, pbl_history, None

    # Prefer highest epoch among compatible candidates so a weak fraction-tagged
    # epoch-1 last.pt does not hide a legacy ep24 checkpoint.
    best: tuple[int, int, Path, dict] | None = None  # (epoch, -rank, path, payload)
    skip_notes: list[str] = []
    clean_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    clean_opt = opt.state_dict()
    for rank, cand in enumerate(candidates):
        # Directory-level fraction guard (belt-and-suspenders with candidate_resume_dirs).
        cand_frac = parse_fraction_from_out_dir(cand.parent.parent)
        if not cross_ok and not _fractions_match(cand_frac, fraction):
            skip_notes.append(
                f"{cand} (cross-fraction dir f={cand_frac} vs run f={fraction}; "
                "set ALLOW_CROSS_FRACTION_RESUME=1)"
            )
            continue
        model.load_state_dict(clean_state)
        try:
            opt.load_state_dict(clean_opt)
        except Exception:  # noqa: BLE001
            pass
        trial_payload, err = _try_load_resume_payload(
            cand,
            model=model,
            opt=opt,
            device=device,
            quiet=True,
            rpe_variant=rpe_key,
            arch_variant=arch,
        )
        if trial_payload is None:
            skip_notes.append(f"{cand} ({err})")
            continue
        # Payload-level fraction guard (covers untagged dirs that still store data_fraction).
        ckpt_frac = trial_payload.get("data_fraction")
        if ckpt_frac is not None and not cross_ok:
            if abs(float(ckpt_frac) - float(fraction)) > 1e-9:
                skip_notes.append(
                    f"{cand} (ckpt data_fraction={ckpt_frac} != run {fraction}; "
                    "set ALLOW_CROSS_FRACTION_RESUME=1)"
                )
                continue
        done_ep = int(trial_payload.get("epoch", 0))
        key = (done_ep, -rank)
        if best is None or key > (best[0], best[1]):
            best = (done_ep, -rank, cand, trial_payload)

    for note in skip_notes:
        print(f"[piggn] resume skipped: {note}", flush=True)

    if best is None:
        model.load_state_dict(clean_state)
        try:
            opt.load_state_dict(clean_opt)
        except Exception:  # noqa: BLE001
            pass
        print(
            f"[piggn] resume: no compatible last.pt among {len(candidates)} candidate(s); "
            "starting epoch 1",
            flush=True,
        )
        return 1, pbl_history, None

    done, _neg_rank, last_path, _payload_probe = best
    model.load_state_dict(clean_state)
    try:
        opt.load_state_dict(clean_opt)
    except Exception:  # noqa: BLE001
        pass
    payload, err = _try_load_resume_payload(
        last_path,
        model=model,
        opt=opt,
        device=device,
        quiet=False,
        rpe_variant=rpe_key,
        arch_variant=arch,
    )
    if payload is None:
        print(
            f"[piggn] resume: failed to re-load chosen {last_path} ({err}); starting epoch 1",
            flush=True,
        )
        return 1, pbl_history, None

    src_history = _load_pbl_history(last_path.parent)
    if src_history:
        pbl_history = src_history

    ckpt_scales = _scales_from_payload(payload)
    start = done + 1
    val_note = payload.get("val_pbl_mean")
    val_s = f" val_pbl={float(val_note):.6g}" if val_note is not None else ""
    frac_note = payload.get("data_fraction")
    frac_s = f" data_fraction={float(frac_note):g}" if frac_note is not None else ""
    scale_s = " scales=restored" if ckpt_scales is not None else " scales=missing(will keep run fit)"
    print(
        f"[piggn] resume loaded {last_path} epoch={done}{val_s}{frac_s}{scale_s}",
        flush=True,
    )
    if last_path.parent.resolve() != seed_dir.resolve():
        print(
            f"[piggn] resume: using fallback ckpt from another run folder; "
            f"will write new checkpoints to {seed_dir}",
            flush=True,
        )
    if start > epochs:
        print(
            f"[piggn] seed already finished through epoch {done}/{epochs} ({last_path})",
            flush=True,
        )
        return start, pbl_history, ckpt_scales
    print(f"[piggn] continuing from epoch {start}", flush=True)
    return start, pbl_history, ckpt_scales


def _ensure_run_config(
    out_dir: Path,
    *,
    fraction: float,
    epochs: int,
    batch_size: int,
    micro_batch: int,
    lambda_physics: float,
    seeds: tuple[int, ...],
    force: bool,
    rpe_variant: str = DEFAULT_RPE_VARIANT,
    rpe_alpha: float = DEFAULT_RPE_ALPHA,
    rpe_channels: int | None = None,
    arch_variant: str | None = None,
    k_layers: int | None = None,
) -> None:
    """Refuse mixing DATA_FRACTION / batch / RPE / arch knobs into an existing run folder."""
    path = out_dir / "run_config.json"
    arch = normalize_arch_variant(arch_variant or rpe_variant)
    try:
        variant = normalize_rpe_variant(rpe_variant)
    except ValueError:
        variant = rpe_key_for_arch(arch)
    channels = int(
        rpe_channels
        if rpe_channels is not None
        else resolve_arch_flags(arch).rpe_channels
    )
    flags = resolve_arch_flags(arch, k_layers=k_layers)
    k = int(k_layers) if k_layers is not None else flags.k_layers
    wanted = {
        "data_fraction": float(fraction),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "micro_batch": int(micro_batch),
        "lambda_physics": float(lambda_physics),
        "seeds": list(seeds),
        "arch_variant": arch,
        "rpe_variant": variant,
        "rpe_alpha": float(rpe_alpha),
        "rpe_channels": channels,
        "k_layers": k,
        "rpe_standardize": bool(variant_uses_standardization(variant) or arch == "a6"),
        "experiment_tag": experiment_tag_for_arch(arch)
        or experiment_tag_for_variant(variant)
        or "v1.0",
        "out_prefix": experiment_out_prefix(arch),
        "combine_later": COMBINE_LATER_NOTES,
    }
    if flags.intermediate_sup:
        wanted["a8_beta"] = list(flags.a8_beta or parse_a8_beta(k))
        wanted["dual_residual"] = bool(flags.dual_residual)
        wanted["intermediate_sup"] = True
    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unreadable run_config at {path}: {exc}") from exc
        mismatches = []
        for key in ("data_fraction", "batch_size", "micro_batch", "lambda_physics"):
            if key not in old:
                continue
            if abs(float(old[key]) - float(wanted[key])) > 1e-9:
                mismatches.append(f"{key}: existing={old[key]!r} vs this run={wanted[key]!r}")
        for key in ("rpe_variant", "rpe_channels", "arch_variant", "k_layers"):
            if key not in old:
                continue
            if str(old[key]).lower() != str(wanted[key]).lower() and old[key] != wanted[key]:
                mismatches.append(f"{key}: existing={old[key]!r} vs this run={wanted[key]!r}")
        if "rpe_alpha" in old and variant == "a3":
            if abs(float(old["rpe_alpha"]) - float(wanted["rpe_alpha"])) > 1e-9:
                mismatches.append(
                    f"rpe_alpha: existing={old['rpe_alpha']!r} vs this run={wanted['rpe_alpha']!r}"
                )
        if mismatches and not force:
            raise RuntimeError(
                "run_config mismatch in "
                f"{out_dir} — refusing to resume a different experiment:\n  - "
                + "\n  - ".join(mismatches)
                + "\nUse a fresh --out (default folders are fraction-tagged) "
                "or set PIGGN_FORCE_RESUME=1 / --force-resume."
            )
        if mismatches and force:
            print(f"[piggn] FORCE resume despite config mismatch: {mismatches}", flush=True)
    path.write_text(json.dumps(wanted, indent=2), encoding="utf-8")


def train_one_seed(
    *,
    seed: int,
    train_cache: GraphTopologyCache,
    val_cache: GraphTopologyCache | None,
    test_caches: dict[str, GraphTopologyCache],
    device: torch.device,
    epochs: int,
    lr: float,
    lambda_physics: float,
    batch_size: int,
    micro_batch: int,
    out_dir: Path,
    scales: dict[str, float],
    rpe_norm: RpeNormStats | None,
    allow_resume: bool = True,
    data_fraction: float | None = None,
    run_periodic_diags: bool | None = None,
) -> tuple[PiGnnGritV10, dict[str, dict[str, float]]]:
    set_seed(seed)
    arch_v = normalize_arch_variant(
        getattr(train_cache, "arch_variant", None)
        or getattr(train_cache, "rpe_variant", None)
        or active_rpe_variant()
    )
    flags = resolve_arch_flags(arch_v)
    rpe_dim = int(getattr(train_cache, "spectral_rpe_dim", 0) or 0)
    if rpe_dim <= 0:
        # Infer from first topology if cache does not expose a helper.
        static0 = train_cache.static_at(int(train_cache.split.network_index[0].item()))
        rpe_dim = int(static0.spectral_rpe.shape[-1])
    edge_raw = int(getattr(train_cache, "edge_raw_dim", flags.edge_raw_dim) or flags.edge_raw_dim)
    cfg = PiGnnGritConfig.from_arch(
        arch_v,
        k_layers=flags.k_layers,
        rpe_dim=rpe_dim,
        edge_raw_dim=edge_raw,
    )
    model = PiGnnGritV10(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[piggn] arch_variant={arch_v} experiment_tag={flags.experiment_tag} "
        f"k_layers={cfg.k_layers} rpe_dim={cfg.rpe_dim} edge_raw_dim={cfg.edge_raw_dim} "
        f"params={n_params:,}",
        flush=True,
    )
    if run_periodic_diags is None:
        run_periodic_diags = wants_periodic_diagnostics(default=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n_train = int(train_cache.split.count)
    order = np.arange(n_train)
    batch_size = max(1, int(batch_size))
    micro_batch = max(1, min(int(micro_batch), batch_size))
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    n_steps_est = max(1, (n_train + batch_size - 1) // batch_size)
    fraction = float(data_fraction) if data_fraction is not None else parse_data_fraction()
    seed_rpe_variant = rpe_key_for_arch(arch_v)
    try:
        seed_rpe_variant = normalize_rpe_variant(
            getattr(train_cache, "rpe_variant", None) or seed_rpe_variant
        )
    except ValueError:
        pass
    dtheta_scale = float(getattr(train_cache, "dtheta_scale", flags.gamma_theta_default) or 0.1)
    gamma_theta = float(getattr(train_cache, "gamma_theta", flags.gamma_theta_default) or 0.1)
    # Scales that would be used if we cold-start (fit on current train pool).
    scales_fitted = {k: float(v) for k, v in scales.items()}
    start_epoch, pbl_history, ckpt_scales = _try_resume(
        seed_dir=seed_dir,
        out_dir=out_dir,
        fraction=fraction,
        seed=seed,
        model=model,
        opt=opt,
        device=device,
        epochs=epochs,
        allow_resume=allow_resume,
        rpe_variant=seed_rpe_variant,
        arch_variant=arch_v,
    )
    # Never silently re-fit supervised scales on resume — restore from ckpt when present.
    if start_epoch > 1 and ckpt_scales is not None:
        scales = dict(ckpt_scales)
        print(
            f"[piggn] restored supervised_scales from checkpoint: "
            f"P={scales['P']:.4g} Q={scales['Q']:.4g} V={scales['V']:.4g} "
            f"theta={scales['theta']:.4g}",
            flush=True,
        )
        # Detect scale-shift vs weight issues on an identical train prefix batch.
        try:
            from piggn_grit_v10.diag_verify import identical_batch_resume_check

            resume_chk = identical_batch_resume_check(
                model,
                train_cache,
                scales=scales_fitted,
                scales_ckpt=ckpt_scales,
                n=min(32, int(train_cache.split.count)),
                eval_batch=micro_batch,
                lambda_physics=float(lambda_physics),
            )
            print(
                "[piggn] post-resume identical-batch check: "
                f"L_sup(fitted_scales)={resume_chk.get('L_sup_current_scales')} "
                f"L_sup(ckpt_scales)={resume_chk.get('L_sup_ckpt_scales')} "
                f"rel_scale_shift={resume_chk.get('rel_L_sup_scale_shift')} "
                f"pred_reforward_ok={resume_chk.get('pass_deterministic_forward')}",
                flush=True,
            )
            if resume_chk.get("note"):
                print(f"[piggn]   note: {resume_chk['note']}", flush=True)
            (seed_dir / "resume_scale_check.json").write_text(
                json.dumps(resume_chk, indent=2), encoding="utf-8"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[piggn] post-resume scale check skipped: {exc}", flush=True)
    elif start_epoch > 1 and ckpt_scales is None:
        print(
            "[piggn] WARNING: resumed without supervised_scales in checkpoint — "
            "using run-fitted scales (may cause L_sup jump if fraction/data differ). "
            "New checkpoints will persist scales going forward.",
            flush=True,
        )
    last_test: dict[str, dict[str, float]] = {}

    def _ckpt(**kwargs):
        """Persist scales + data_fraction + arch id on every checkpoint write."""
        kwargs.setdefault("supervised_scales", scales)
        kwargs.setdefault("data_fraction", fraction)
        kwargs.setdefault("rpe_variant", seed_rpe_variant)
        kwargs.setdefault("arch_variant", arch_v)
        kwargs.setdefault("dtheta_scale", dtheta_scale)
        kwargs.setdefault("gamma_theta", gamma_theta)
        _save_checkpoint(**kwargs)

    print(f"[piggn] checkpoints → {seed_dir.resolve()}", flush=True)
    print(f"[piggn] figures     → {fig_dir.resolve()}", flush=True)
    rpe_ablate_on = wants_rpe_ablation(default=True)
    print(
        f"[piggn] every {CHECKPOINT_EVERY} epochs: val PBL + test PBL + "
        f"figure4_task1.1_piggn*.png"
        + (
            f" + Edge/RPE mean-replacement ablation (all {rpe_dim} channels + joint groups)"
            if rpe_ablate_on
            else " (RPE ablation OFF)"
        )
        + " (same cadence as TPGT)",
        flush=True,
    )
    if run_periodic_diags:
        print(
            "[piggn] periodic diagnostics ON at epochs 0,1, then every "
            f"{CHECKPOINT_EVERY} (D1–D13 → {out_dir / 'periodic_diagnostics'}); "
            "disable with --skip-periodic-diagnostics / PIGGN_PERIODIC_DIAGNOSTICS=0",
            flush=True,
        )
    else:
        print("[piggn] periodic diagnostics OFF", flush=True)

    def _maybe_periodic(ep: int) -> None:
        if not run_periodic_diags or val_cache is None:
            return
        if not is_periodic_diag_epoch(ep):
            return
        try:
            run_periodic_diagnostics(
                model=model,
                train_cache=train_cache,
                val_cache=val_cache,
                epoch=int(ep),
                out_dir=out_dir,
                scales=scales,
                lambda_physics=float(lambda_physics),
                eval_batch=micro_batch,
                optimizer=opt,
            )
        except Exception as exc:  # noqa: BLE001 — diags must not abort training
            print(f"[piggn] periodic diagnostics skipped @ epoch {ep}: {exc}", flush=True)
    # Model selection: lowest validation PBL (never test). Track best.pt separately from last.pt.
    best_val = float("inf")
    best_epoch = -1
    for row in pbl_history:
        v = row.get("val_pbl")
        if v is None or not (float(v) == float(v)):
            continue
        if float(v) < best_val:
            best_val = float(v)
            best_epoch = int(row.get("epoch", -1))
    best_path = seed_dir / "best.pt"
    if best_path.is_file() and best_val < float("inf"):
        print(
            f"[piggn] prior best val_pbl={best_val:.6g} @ epoch {best_epoch} ({best_path.name})",
            flush=True,
        )
    elif lambda_physics < 3.0:
        # Not a code path change — loud ops note from Colab grad diagnostics.
        print(
            f"[piggn] NOTE: lambda_physics={lambda_physics:g}. Colab grads gave "
            f"||g_phys||/||g_sup||~0.067 (equal-norm heuristic => lambda~15; "
            f"FO physics decrease => lambda>~2.84). lambda=1 often leaves pred PBL "
            f"near x0 (~0.7) while TPGT case57 N is ~0.01 — sweep lambda if PBL floors.",
            flush=True,
        )

    import time as _time

    if start_epoch > epochs:
        # Prefer validation-best weights for the exported seed_*_last.pt when available.
        if best_path.is_file():
            try:
                payload = torch.load(best_path, map_location=device, weights_only=False)
            except TypeError:
                payload = torch.load(best_path, map_location=device)
            if isinstance(payload, dict) and "model" in payload:
                model.load_state_dict(payload["model"])
                print(
                    f"[piggn] already finished — loaded validation-best "
                    f"(epoch {payload.get('epoch')}, val_pbl={payload.get('val_pbl_mean')})",
                    flush=True,
                )
        _ckpt(
            path=out_dir / f"seed_{seed}_last.pt",
            model=model,
            cfg=cfg,
            seed=seed,
            epoch=epochs,
            epochs=epochs,
            rpe_norm=rpe_norm,
            optimizer=opt,
            val_pbl=best_val if best_val < float("inf") else None,
        )
        return model, last_test

    # Epoch 0: pre-training diagnostics on the (possibly resumed) weights.
    if start_epoch <= 1:
        _maybe_periodic(0)

    for epoch in range(start_epoch, epochs + 1):
        t_ep = _time.perf_counter()
        last_progress = t_ep
        np.random.shuffle(order)
        running = 0.0
        sum_pq = sum_pv = sum_sl = sum_phys = sum_pbl = 0.0
        n_steps = 0
        n_seen = 0
        last_step_loss = 0.0
        # Effective batch_size via accumulation; micro_batch is the CUDA forward width.
        for static, x0, target in train_cache.iter_same_topo_batches(order, batch_size):
            opt.zero_grad(set_to_none=True)
            bs_total = int(x0.shape[0])
            step_loss_acc = 0.0
            for start in range(0, bs_total, micro_batch):
                xb = x0[start : start + micro_batch]
                tb = target[start : start + micro_batch]
                want_aux = bool(flags.intermediate_sup)
                fwd = model.forward_batch(
                    x0=xb,
                    types=static.types,
                    edge_attr=static.edge_attr,
                    edge_index=static.edge_index,
                    spectral_rpe=static.spectral_rpe,
                    island_mask=static.island_mask,
                    ground_index=static.ground_index,
                    num_buses=static.num_buses,
                    return_aux_preds=want_aux,
                )
                if want_aux:
                    pred, extras = fwd
                else:
                    pred = fwd
                    extras = {}
                parts = total_train_loss(
                    pred,
                    tb,
                    static.types,
                    static.ybus,
                    scales=scales,
                    lambda_physics=float(lambda_physics),
                    balanced_phys=bool(flags.balanced_phys),
                    edge_index=static.edge_index,
                    num_buses=static.num_buses,
                    branch_dtheta=bool(flags.branch_dtheta_loss),
                    dtheta_scale=dtheta_scale,
                    gamma_theta=gamma_theta,
                )
                loss = parts["total"]
                # A8: L_total = Σ β_l (L_sup^l + λ L_phys^l); final layer uses primary decoder.
                if want_aux and extras.get("aux_preds"):
                    betas = model.a8_loss_weights()
                    aux_preds = extras["aux_preds"]
                    n_layers = len(aux_preds)
                    terms = []
                    for li, aux_pred in enumerate(aux_preds):
                        beta = float(betas[li]) if li < len(betas) else 0.0
                        if beta == 0.0:
                            continue
                        # Intermediate layers: aux decoders. Final layer: primary decoder.
                        use_pred = pred if li == n_layers - 1 else aux_pred
                        ap = total_train_loss(
                            use_pred,
                            tb,
                            static.types,
                            static.ybus,
                            scales=scales,
                            lambda_physics=float(lambda_physics),
                            balanced_phys=bool(flags.balanced_phys),
                            edge_index=static.edge_index,
                            num_buses=static.num_buses,
                            branch_dtheta=False,
                        )
                        terms.append(beta * ap["total"])
                    if terms:
                        loss = torch.stack(terms).sum()
                        # Optional A12/A13 extras still on primary prediction.
                        if flags.branch_dtheta_loss:
                            loss = loss + parts["dtheta"]
                l_phys = parts["phys"]
                l_pbl = power_physics_pbl(pred, static.ybus)
                (loss * (xb.shape[0] / bs_total)).backward()
                w = int(xb.shape[0])
                running += float(loss.detach()) * w
                sum_pq += float(parts["PQ"].detach()) * w
                sum_pv += float(parts["PV"].detach()) * w
                sum_sl += float(parts["Slack"].detach()) * w
                sum_phys += float(l_phys.detach()) * w
                sum_pbl += float(l_pbl.detach()) * w
                step_loss_acc += float(loss.detach()) * w
            opt.step()
            n_steps += 1
            n_seen += bs_total
            last_step_loss = step_loss_acc / max(bs_total, 1)
            now = _time.perf_counter()
            if (
                n_steps == 1
                or n_steps % PROGRESS_EVERY_STEPS == 0
                or now - last_progress >= PROGRESS_EVERY_SECONDS
            ):
                elapsed = now - t_ep
                eta = elapsed / max(n_steps, 1) * max(n_steps_est - n_steps, 0)
                print(
                    f"  seed {seed} epoch {epoch} step {n_steps}/{n_steps_est} "
                    f"({bs_total} cases; {n_seen}/{n_train} done)  "
                    f"train {last_step_loss:.4f}  "
                    f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s",
                    flush=True,
                )
                last_progress = now
        if n_seen != n_train:
            raise RuntimeError(f"epoch covered {n_seen} != {n_train} train scenarios")

        ep_s = _time.perf_counter() - t_ep
        # Match TPGT: val PBL + checkpoint every 3 epochs (and epoch 1 / final).
        report_pbl = epoch == 1 or epoch % CHECKPOINT_EVERY == 0 or epoch == epochs
        val_mean: float | None = None
        mean_loss = running / max(n_train, 1)
        inv = 1.0 / max(n_train, 1)

        # Always refresh last.pt so KeyboardInterrupt mid-run can resume next epoch.
        _ckpt(
            path=seed_dir / "last.pt",
            model=model,
            cfg=cfg,
            seed=seed,
            epoch=epoch,
            epochs=epochs,
            rpe_norm=rpe_norm,
            val_pbl=None,
            optimizer=opt,
        )

        if report_pbl:
            if val_cache is not None:
                t_val = _time.perf_counter()
                val_stats = split_pbl_report(model, val_cache, eval_batch=micro_batch)
                val_s = _time.perf_counter() - t_val
                val_mean = float(val_stats["pbl_mean"])
                val_display = (
                    f"{val_stats['pbl_mean']:.6f}  "
                    f"max {val_stats['pbl_max']:.4g} p95 {val_stats['pbl_p95']:.4g} "
                    f"(val {val_s:.1f}s)"
                )
            else:
                val_display = "n/a"
            # TPGT-like epoch line (state / phys / train / val_pbl).
            epoch_line = (
                f"seed {seed} epoch {epoch}/{epochs}  "
                f"epoch_avg state { (sum_pq + sum_pv + sum_sl) * inv:.4f}  "
                f"phys_w {sum_phys * inv:.4f}  "
                f"train {mean_loss:.4f}  train_pbl {sum_pbl * inv:.4f}  "
                f"val_pbl {val_display}  ({ep_s:.1f}s/ep)"
            )
            print(epoch_line, flush=True)
            ckpt_path = seed_dir / f"epoch_{epoch:03d}.pt"
            _ckpt(
                path=ckpt_path,
                model=model,
                cfg=cfg,
                seed=seed,
                epoch=epoch,
                epochs=epochs,
                rpe_norm=rpe_norm,
                val_pbl=val_mean,
                optimizer=opt,
            )
            # Overwrite last.pt with val_pbl metadata after the report.
            _ckpt(
                path=seed_dir / "last.pt",
                model=model,
                cfg=cfg,
                seed=seed,
                epoch=epoch,
                epochs=epochs,
                rpe_norm=rpe_norm,
                val_pbl=val_mean,
                optimizer=opt,
            )
            _append_pbl_history(
                pbl_history,
                {
                    "epoch": float(epoch),
                    "train_pbl": float(sum_pbl * inv),
                    "val_pbl": float(val_mean) if val_mean is not None else float("nan"),
                    "loss": float(mean_loss),
                    "L_phys_mse": float(sum_phys * inv),
                },
            )
            (seed_dir / "pbl_history.json").write_text(
                json.dumps(pbl_history, indent=2), encoding="utf-8"
            )
            if val_mean is not None and float(val_mean) < best_val:
                best_val = float(val_mean)
                best_epoch = int(epoch)
                _ckpt(
                    path=best_path,
                    model=model,
                    cfg=cfg,
                    seed=seed,
                    epoch=epoch,
                    epochs=epochs,
                    rpe_norm=rpe_norm,
                    val_pbl=best_val,
                    optimizer=opt,
                )
                print(
                    f"[piggn] new best val_pbl={best_val:.6g} @ epoch {best_epoch} → {best_path.name}",
                    flush=True,
                )
            try:
                from piggn_grit_v10.plotting import write_val_pbl_curve

                write_val_pbl_curve(
                    pbl_history,
                    fig_dir / f"seed_{seed}_val_pbl_curve.svg",
                    seed=seed,
                )
            except Exception as exc:  # noqa: BLE001 — plots must not abort training
                print(f"[piggn] val PBL curve skipped: {exc}", flush=True)
            # Mean-replacement RPE ablation on checkpoint epochs (not zero-ablation).
            # (every CHECKPOINT_EVERY), even when other debug is off.
            if val_cache is not None and wants_rpe_ablation(default=True):
                try:
                    run_checkpoint_edge_feature_ablation(
                        model,
                        val_cache,
                        seed_dir=seed_dir,
                        epoch=epoch,
                        tag=(
                            f"seed {seed} epoch {epoch} "
                            f"(valid sample, every {CHECKPOINT_EVERY} epochs)"
                        ),
                        eval_batch=micro_batch,
                        lambda_physics=float(lambda_physics),
                        scales=scales,
                    )
                except Exception as exc:  # noqa: BLE001 — ablation must not abort training
                    print(f"[piggn] RPE mean-replacement ablation skipped: {exc}", flush=True)
                # Optional model-issue probes (opt-in; does not change training objective).
                if os.environ.get("PIGGN_MODEL_ISSUE_PROBES", "").strip() in (
                    "1",
                    "true",
                    "True",
                ):
                    try:
                        from piggn_grit_v10.diag_model_issues import run_model_issue_probes

                        probes = run_model_issue_probes(
                            model,
                            val_cache,
                            scales=scales,
                            lambda_physics=float(lambda_physics),
                            sample_n=16,
                        )
                        probe_path = seed_dir / "reports" / f"epoch_{epoch:03d}" / "model_issue_probes.json"
                        probe_path.parent.mkdir(parents=True, exist_ok=True)
                        probe_path.write_text(json.dumps(probes, indent=2), encoding="utf-8")
                        print(f"[piggn] model-issue probes → {probe_path}", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[piggn] model-issue probes skipped: {exc}", flush=True)
            _maybe_periodic(epoch)
            if test_caches:
                try:
                    last_test = publish_checkpoint(
                        model=model,
                        seed=seed,
                        epoch=epoch,
                        out_dir=out_dir,
                        test_caches=test_caches,
                        epoch_line=epoch_line,
                        eval_batch=micro_batch,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[piggn] checkpoint publish failed (training continues): {exc}", flush=True)
        else:
            print(
                f"seed {seed} epoch {epoch}/{epochs}  "
                f"epoch_avg state {(sum_pq + sum_pv + sum_sl) * inv:.4f}  "
                f"phys_w {sum_phys * inv:.4f}  train {mean_loss:.4f}  "
                f"({ep_s:.1f}s/ep)",
                flush=True,
            )

    # Export validation-best weights (not merely last epoch) for downstream eval / resume.
    if best_path.is_file():
        try:
            payload = torch.load(best_path, map_location=device, weights_only=False)
        except TypeError:
            payload = torch.load(best_path, map_location=device)
        if isinstance(payload, dict) and "model" in payload:
            model.load_state_dict(payload["model"])
            print(
                f"[piggn] seed {seed} finished — using validation-best "
                f"epoch={payload.get('epoch')} val_pbl={payload.get('val_pbl_mean')} "
                f"(last train epoch was {epochs})",
                flush=True,
            )
    elif best_val < float("inf"):
        print(
            f"[piggn] seed {seed} finished — best val_pbl={best_val:.6g} @ epoch {best_epoch} "
            f"(no best.pt file; exporting last weights)",
            flush=True,
        )
    _ckpt(
        path=out_dir / f"seed_{seed}_last.pt",
        model=model,
        cfg=cfg,
        seed=seed,
        epoch=int(best_epoch) if best_epoch > 0 else epochs,
        epochs=epochs,
        rpe_norm=rpe_norm,
        optimizer=opt,
        val_pbl=best_val if best_val < float("inf") else None,
    )
    return model, last_test


def load_test_caches(
    data_root: Path,
    device: torch.device,
    rpe_norm: RpeNormStats | None,
    *,
    rpe_variant: str | None = None,
    rpe_alpha: float | None = None,
    edge_raw_dim: int = 2,
    complete_edges: bool = False,
    arch_variant: str | None = None,
) -> dict[str, GraphTopologyCache]:
    """Load full N / N-1 / N-2 (/ C2I) test once; reuse across seeds."""
    caches: dict[str, GraphTopologyCache] = {}
    for label, split_name, topo, cond in TEST_CATEGORIES:
        print(f"\n=== loading test {label} ({split_name}/{topo}/{cond}) ===", flush=True)
        try:
            split = load_test_category(
                data_root, split_name, topo, cond, label.replace("-", "_")
            )
        except FileNotFoundError as exc:
            print(f"[piggn] skip test {label}: {exc}", flush=True)
            continue
        c = GraphTopologyCache(
            split,
            device,
            rpe_norm=rpe_norm,
            rpe_variant=rpe_variant,
            rpe_alpha=rpe_alpha,
            edge_raw_dim=edge_raw_dim,
            complete_edges=complete_edges,
        )
        if arch_variant is not None:
            c.arch_variant = arch_variant  # type: ignore[attr-defined]
        caches[label] = c
    return caches


def _log_rpe_build_diagnostics(
    train_cache: GraphTopologyCache,
    rpe_norm: RpeNormStats | None,
    *,
    out_dir: Path,
) -> None:
    """Write spectral energy / channel stats for the first train topology."""
    net = train_cache.split.networks[0]
    y = net.ybus.cpu().numpy().astype(np.complex128)
    types_np = net.types.cpu().numpy().astype(np.int64)
    variant = getattr(train_cache, "rpe_variant", DEFAULT_RPE_VARIANT)
    alpha = float(getattr(train_cache, "rpe_alpha", DEFAULT_RPE_ALPHA))
    raw = compute_spectral_rpe(y, variant=variant, alpha=alpha, types=types_np)
    applied = rpe_norm.apply(raw) if rpe_norm is not None else raw
    names = active_rpe_feature_names()
    spectral = spectral_energy_diagnostics(y, variant=variant, alpha=alpha)
    # Absolute + relative RPE reconstruction / consistency checks.
    try:
        from piggn_grit_v10.diag_verify import verify_rpe_reconstruction

        rpe_verify = verify_rpe_reconstruction(y, variant=variant, alpha=alpha)
    except Exception as exc:  # noqa: BLE001
        rpe_verify = {"error": str(exc)}
    payload = {
        "rpe_variant": variant,
        "rpe_alpha": alpha,
        "rpe_channels": int(raw.shape[-1]),
        "spectral_energy": spectral,
        "rpe_abs_rel_verify": rpe_verify,
        "channel_stats_pre_norm": channel_stats_report(raw, names),
        "channel_stats_post_norm": channel_stats_report(applied, names),
        "standardized": rpe_norm is not None,
    }
    path = out_dir / "rpe_variant_diagnostics.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    e = payload["spectral_energy"]
    weight = e.get("active_weight") or "1/sigma"
    active_e = e.get("energy_frac_dom_active", e.get("energy_frac_dom_inv"))
    print(
        f"[piggn] RPE diagnostics ({variant}, C={raw.shape[-1]}): "
        f"n_modes={e.get('n_modes')} n_dom={e.get('n_dom')} "
        f"weight={weight} "
        f"eff_rank_active={e.get('effective_rank_active', e.get('effective_rank_inv')):.4g} "
        f"dom_energy(active)={active_e:.4g} "
        f"dom_energy(1/σ ref)={e.get('energy_frac_dom_inv'):.4g} "
        f"recon_Z={e.get('recon_err_Z'):.3g} → {path}",
        flush=True,
    )


def evaluate_on_test_caches(
    model: PiGnnGritV10,
    caches: dict[str, GraphTopologyCache],
    *,
    verbose: bool = False,
    eval_batch: int = 64,
) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    for label, cache in caches.items():
        stats = split_pbl_report(model, cache, eval_batch=eval_batch)
        err = state_error_report(model, cache) if verbose else {}
        rows[label] = {**stats, **err, "n_scenarios": float(cache.split.count)}
        if verbose:
            print(f"\n=== test {label} ===", flush=True)
            print(format_pbl_report(stats, prefix=f"PI-GNN–GRIT {label}"), flush=True)
            print(
                f"  scenarios={cache.split.count}  "
                f"|dV|={err['dV']:.4g} |dθ|={err['dtheta']:.4g} "
                f"|dQ_pv|={err['dQ_pv']:.4g} |dP_s|={err['dP_slack']:.4g} |dQ_s|={err['dQ_slack']:.4g}",
                flush=True,
            )
    return rows


def _test_pbl_line(seed: int, epoch: int, rows: dict[str, dict[str, float]]) -> str:
    """Same one-liner shape as TPGT ``test_pbl_line``."""
    parts = [f"seed {seed} epoch {epoch} test PBL"]
    for cat in ("N", "N-1", "N-2", "C2I"):
        if cat in rows:
            parts.append(f"  {cat} {rows[cat]['pbl_mean']:.6f}")
        else:
            parts.append(f"  {cat} nan")
    return "".join(parts)


def _write_seed_report(seed_dir: Path, epoch: int, filename: str, text: str) -> Path:
    report_dir = seed_dir / "reports" / f"epoch_{epoch:03d}"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / filename
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return path


def _update_latest_scores(
    store_path: Path,
    seed: int,
    epoch: int,
    rows: dict[str, dict[str, float]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Persist latest per-seed test PBL for bar-plot aggregation (TPGT summary role)."""
    payload: dict = {}
    if store_path.is_file():
        payload = json.loads(store_path.read_text(encoding="utf-8"))
    payload[str(seed)] = {
        "epoch": epoch,
        "scores": {cat: {"pbl_mean": float(v["pbl_mean"])} for cat, v in rows.items()},
    }
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {s: info["scores"] for s, info in payload.items()}


def publish_checkpoint(
    *,
    model: PiGnnGritV10,
    seed: int,
    epoch: int,
    out_dir: Path,
    test_caches: dict[str, GraphTopologyCache],
    epoch_line: str,
    eval_batch: int = 64,
) -> dict[str, dict[str, float]]:
    """TPGT-style checkpoint publish: test PBL → reports → bar plots + archive."""
    from piggn_grit_v10.plotting import aggregate_pbl_across_seeds, write_piggn_bar_plots

    seed_dir = out_dir / f"seed_{seed}"
    fig_dir = out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"  seed {seed} epoch {epoch}: testing held-out N/N-1/N-2/C2I…", flush=True)
    rows = evaluate_on_test_caches(
        model, test_caches, verbose=False, eval_batch=eval_batch
    )
    line = _test_pbl_line(seed, epoch, rows)
    print(line, flush=True)
    _write_seed_report(seed_dir, epoch, "epoch_line.txt", epoch_line)
    _write_seed_report(seed_dir, epoch, "test_pbl.txt", line)
    _write_seed_report(
        seed_dir,
        epoch,
        "test_scores.json",
        json.dumps({"seed": seed, "epoch": epoch, "scores": rows}, indent=2),
    )

    all_reports = _update_latest_scores(fig_dir / "latest_test_by_seed.json", seed, epoch, rows)
    scores = aggregate_pbl_across_seeds(all_reports)
    n_seeds = len(all_reports)
    archive = out_dir / "bar_plots" / f"seed_{seed}" / f"epoch_{epoch:03d}"
    print(
        f"  seed {seed} epoch {epoch}: writing bar plots → {fig_dir.resolve()} "
        f"(archive {archive})",
        flush=True,
    )
    write_piggn_bar_plots(
        out_dir=fig_dir,
        scores=scores,
        n_seeds=n_seeds,
        archive_dir=archive,
    )
    return rows


def _print_code_rev() -> None:
    """So Colab logs show whether the blocked-GRIT commit is actually loaded."""
    try:
        import subprocess as _sp
        from pathlib import Path as _P

        root = _P(__file__).resolve().parents[1]
        rev = _sp.check_output(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=_sp.DEVNULL,
        ).strip()
        print(f"[piggn] code rev={rev}  layers={_P(__file__).resolve().parent / 'layers.py'}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[piggn] code rev unknown ({exc})", flush=True)


def main() -> None:
    print("[piggn] train_pfdelta_task11 starting…", flush=True)
    _print_code_rev()
    p = argparse.ArgumentParser(description="PI-GNN–GRIT v1.0 on PFΔ Task 1.1 case57")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--lambda-physics", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Run folder (default …/piggn_grit_v11_case57_rpe_sqrtgram_f* for A4, "
            "…/piggn_grit_v12_case57_rpe_sigma_mhalf_f* for A5; "
            "A0–A3 use …/piggn_grit_v10_case57_pfdelta_f*)"
        ),
    )
    p.add_argument("--data-fraction", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None, help="Effective optimizer batch size")
    p.add_argument(
        "--micro-batch",
        type=int,
        default=None,
        help="Forward size for dense GRIT (default 64; accumulate to --batch-size)",
    )
    p.add_argument("--seeds", type=str, default="", help="Comma-separated seeds (default 0,1,2)")
    p.add_argument(
        "--rpe-variant",
        type=str,
        default=None,
        help=(
            "Legacy RPE / arch selector: a0|a1|a2|a3|a4|a5|a6|a7|a8|a9|a9a|a9b|a10|a11|a11b|a12|a13 "
            "(aliases: sqrt_gram, sigma_mhalf, dual_inter, …). Prefer --arch-variant. "
            f"Default {DEFAULT_RPE_VARIANT} ({A4_EXPERIMENT_TAG}); env PIGGN_RPE_VARIANT"
        ),
    )
    p.add_argument(
        "--arch-variant",
        type=str,
        default=None,
        help=(
            "Next-gen experiment: a5 (baseline 3L) | a6–a13 (isolated 5L stems; "
            "a9 = A7 dual residual + A8 intermediate supervision). "
            "Env: ARCH_VARIANT / PIGGN_ARCH_VARIANT."
        ),
    )
    p.add_argument(
        "--gamma-theta",
        type=float,
        default=None,
        help="A12 branch Δθ loss weight γ_θ ∈ {0.01,0.1,1.0}; env PIGGN_GAMMA_THETA",
    )
    p.add_argument(
        "--rpe-alpha",
        type=float,
        default=None,
        help="Fractional exponent for A3 (default 0.5; also try 0.25; env PIGGN_RPE_ALPHA)",
    )
    p.add_argument(
        "--rpe-norm",
        action="store_true",
        help="Deprecated alias: with a0, upgrades to a1 (train-fitted channel standardization)",
    )
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore seed_*/last.pt and train from epoch 1",
    )
    p.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow resume even if run_config.json knobs differ",
    )
    p.add_argument(
        "--skip-periodic-diagnostics",
        action="store_true",
        help="Skip D1–D13 periodic diagnostics (epochs 0,1,3,6,…)",
    )
    p.add_argument(
        "--periodic-diagnostics",
        action="store_true",
        help="Force-enable periodic diagnostics (default ON unless env disables)",
    )
    p.add_argument(
        "--no-rpe-ablation",
        action="store_true",
        help="Skip Edge/RPE mean-replacement ablation on checkpoint epochs",
    )
    p.add_argument(
        "--rpe-ablation",
        action="store_true",
        help="Force-enable RPE mean-replacement ablation (default ON)",
    )
    args = p.parse_args()
    if args.skip_periodic_diagnostics:
        os.environ["PIGGN_PERIODIC_DIAGNOSTICS"] = "0"
    elif args.periodic_diagnostics:
        os.environ["PIGGN_PERIODIC_DIAGNOSTICS"] = "1"
    if args.no_rpe_ablation:
        os.environ["PIGGN_RPE_ABLATION"] = "0"
    elif args.rpe_ablation:
        os.environ["PIGGN_RPE_ABLATION"] = "1"

    if args.data_fraction is not None:
        os.environ["PIGGN_DATA_FRACTION"] = str(args.data_fraction)
    if args.seeds:
        os.environ["PIGGN_SEEDS"] = args.seeds
    if args.epochs is not None:
        os.environ["PIGGN_EPOCHS"] = str(args.epochs)
    if args.batch_size is not None:
        os.environ["PIGGN_BATCH_SIZE"] = str(args.batch_size)
    if args.micro_batch is not None:
        os.environ["PIGGN_MICRO_BATCH"] = str(args.micro_batch)
    if args.arch_variant is not None:
        os.environ["PIGGN_ARCH_VARIANT"] = str(args.arch_variant)
        os.environ["ARCH_VARIANT"] = str(args.arch_variant)
    if args.rpe_variant is not None and args.arch_variant is None:
        os.environ["PIGGN_RPE_VARIANT"] = str(args.rpe_variant)
    if args.rpe_alpha is not None:
        os.environ["PIGGN_RPE_ALPHA"] = str(args.rpe_alpha)
    if args.gamma_theta is not None:
        os.environ["PIGGN_GAMMA_THETA"] = str(args.gamma_theta)

    # Resolve arch variant: --arch-variant > ARCH_VARIANT env > --rpe-variant > default.
    arch_raw = (
        args.arch_variant
        or os.environ.get("ARCH_VARIANT")
        or os.environ.get("PIGGN_ARCH_VARIANT")
        or args.rpe_variant
        or os.environ.get("PIGGN_RPE_VARIANT")
        or DEFAULT_RPE_VARIANT
    )
    try:
        arch_variant = normalize_arch_variant(arch_raw)
    except ValueError:
        arch_variant = normalize_rpe_variant(str(arch_raw))
    if args.rpe_norm and arch_variant == "a0":
        print("[piggn] --rpe-norm with a0 → upgrading to a1 (standardized 6-ch)", flush=True)
        arch_variant = "a1"
    arch_flags = configure_arch(arch_variant)
    rpe_key = arch_flags.rpe_key
    rpe_alpha = float(
        args.rpe_alpha
        if args.rpe_alpha is not None
        else os.environ.get("PIGGN_RPE_ALPHA", DEFAULT_RPE_ALPHA)
    )
    # configure_rpe needs a key in RPE_VARIANTS (a6/a9a/a9b included).
    try:
        rpe_variant, rpe_alpha, rpe_channels = configure_rpe(rpe_key, rpe_alpha)
    except ValueError:
        rpe_variant, rpe_alpha, rpe_channels = configure_rpe("a5", rpe_alpha)
        rpe_channels = arch_flags.rpe_channels
    # For A6 the construction key is a5 but standardization flag is on a6.
    if arch_variant == "a6":
        rpe_variant = "a6"
        rpe_channels = 6
        configure_rpe("a6", rpe_alpha)
    elif arch_variant in ("a9a", "a9b"):
        rpe_variant = arch_variant
        rpe_channels = 12
        configure_rpe(arch_variant, rpe_alpha)
    out_prefix = experiment_out_prefix(arch_variant)

    fraction = parse_data_fraction()
    epochs = args.epochs if args.epochs is not None else parse_epochs()
    seeds = parse_seeds()
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(os.environ.get("PIGGN_BATCH_SIZE", "32"))
    )
    device = torch.device(args.device)
    out_dir = resolve_out_dir(
        args.out,
        fraction,
        variant=arch_variant,
        purpose="PI-GNN–GRIT checkpoints/logs",
    )
    scales = dict(DEFAULT_SUPERVISED_SCALES)
    allow_resume = not (
        args.no_resume or os.environ.get("PIGGN_NO_RESUME", "").strip() in ("1", "true", "True")
    )
    force_resume = args.force_resume or os.environ.get("PIGGN_FORCE_RESUME", "").strip() in (
        "1",
        "true",
        "True",
    )

    print(
        "Experiment: PFDelta Task 1.1 - IEEE 57, feasible-only evaluation "
        f"(DATA_FRACTION={fraction}). Train disjoint from valid; test N/N-1/N-2 untouched.",
        flush=True,
    )
    print(
        f"[piggn] experiment_tag={arch_flags.experiment_tag or 'v1.0'}  "
        f"arch_variant={arch_variant}  rpe_key={rpe_key}  "
        f"k_layers={arch_flags.k_layers}  "
        f"out {out_prefix}_f* (isolated resume stem).",
        flush=True,
    )
    if arch_variant == "a4":
        print(
            f"[piggn] A4 baseline: raw 6-ch equal-family Σ^{{-1}} — {A4_OUT_PREFIX}_f*",
            flush=True,
        )
    elif arch_variant == "a5":
        print(
            f"[piggn] A5 baseline (3L): raw 6-ch equal-family Σ^{{-1/2}} — {A5_OUT_PREFIX}_f*",
            flush=True,
        )
    print(f"[piggn] combine-later note: {COMBINE_LATER_NOTES[:120]}…", flush=True)
    micro_batch = (
        args.micro_batch
        if args.micro_batch is not None
        else int(os.environ.get("PIGGN_MICRO_BATCH", "64"))
    )
    micro_batch = max(1, min(micro_batch, batch_size))
    print(
        f"device={device}  epochs={epochs}  seeds={seeds}  "
        f"batch_size={batch_size}  micro_batch={micro_batch}  "
        f"lambda_physics={args.lambda_physics}  "
        f"arch_variant={arch_variant} rpe_variant={rpe_variant} "
        f"rpe_channels={rpe_channels} rpe_alpha={rpe_alpha:g} "
        f"k_layers={arch_flags.k_layers}",
        flush=True,
    )
    n_params = PiGnnGritV10.count_parameters_for_arch(arch_variant)
    print(f"[piggn] param_count({arch_variant})={n_params:,}", flush=True)
    out_note = "Drive" if is_persistent_drive_path(out_dir) else "local"
    print(
        f"[piggn] out → {out_dir.resolve()}  ({out_note})  "
        f"resume={'on' if allow_resume else 'off'}",
        flush=True,
    )
    if in_colab():
        print(
            f"[piggn] Colab persistence: checkpoints / figures / periodic_diagnostics / "
            f"run_config write under Drive Foundation Model "
            f"({out_dir.name}/…), not ephemeral /content/…/results.",
            flush=True,
        )
    if not allow_resume:
        print(
            "[piggn] FRESH_START/no-resume: weight checkpoints ignored; "
            "PFDelta parquet + /content/piggn_case57_split_cache "
            "(splits, shared x0/target, topo structure) are still reused; "
            "only spectral RPE tensors are variant-specific.",
            flush=True,
        )
    if allow_resume and is_isolated_arch_variant(arch_variant):
        print(
            f"[piggn] resume searches only {out_prefix}_f* "
            "(never legacy …_pfdelta or other experiment stems).",
            flush=True,
        )
    elif allow_resume:
        print(
            "[piggn] resume will fall back to legacy/untagged and sibling "
            f"{out_prefix}_f* checkpoints if current out has no last.pt",
            flush=True,
        )
    if batch_size > 64 and micro_batch == batch_size:
        print(
            "[piggn] warning: large batch with dense GRIT may OOM; "
            "prefer MICRO_BATCH=8..32 with BATCH_SIZE for accumulation.",
            flush=True,
        )
    _ensure_run_config(
        out_dir,
        fraction=fraction,
        epochs=epochs,
        batch_size=batch_size,
        micro_batch=micro_batch,
        lambda_physics=args.lambda_physics,
        seeds=seeds,
        force=force_resume,
        rpe_variant=rpe_variant,
        rpe_alpha=rpe_alpha,
        rpe_channels=rpe_channels,
        arch_variant=arch_variant,
        k_layers=arch_flags.k_layers,
    )

    print("[piggn] resolving PFDelta data root (imports train_tpgt_task11)…", flush=True)
    data_root = resolve_data_root()
    print(f"PFDelta data: {data_root}", flush=True)

    print("[piggn] loading train/valid splits…", flush=True)
    train_split = load_train_split(data_root, fraction)
    val_split = load_valid_split(data_root, fraction)
    print(
        f"train N feasible: {train_split.count} scenarios "
        f"({len(train_split.networks)} topologies)",
        flush=True,
    )
    print(
        f"valid N feasible: {val_split.count} scenarios "
        f"({len(val_split.networks)} topologies)  [disjoint from train]",
        flush=True,
    )
    # Rough wall-time hint from the 0.1 run (~32 s/ep train on L4/T4-class).
    ep_est_s = 32.0 * max(train_split.count / 4860.0, 0.1)
    print(
        f"[piggn] rough ETA ~{ep_est_s / 60.0:.1f} min/epoch × {epochs} × {len(seeds)} seeds "
        f"(+ test every {CHECKPOINT_EVERY} epochs); resume from last.pt if interrupted",
        flush=True,
    )

    # A1/A2/A3/A6: fit μ,s on train topologies; A0/A4/A5/A9: raw (no std).
    rpe_norm = fit_rpe_norm_from_split(
        train_split, rpe_variant=rpe_variant, rpe_alpha=rpe_alpha
    )
    if rpe_norm is not None:
        print(
            f"RPE normalization ({rpe_variant}): fit on train topologies only; "
            "frozen for val/test.",
            flush=True,
        )
    else:
        print(f"RPE normalization: off (variant={rpe_variant})", flush=True)

    train_cache = GraphTopologyCache(
        train_split,
        device,
        rpe_norm=rpe_norm,
        rpe_variant=rpe_variant,
        rpe_alpha=rpe_alpha,
        edge_raw_dim=arch_flags.edge_raw_dim,
        complete_edges=arch_flags.complete_edges,
    )
    train_cache.arch_variant = arch_variant  # type: ignore[attr-defined]
    val_cache = GraphTopologyCache(
        val_split,
        device,
        rpe_norm=rpe_norm,
        rpe_variant=rpe_variant,
        rpe_alpha=rpe_alpha,
        edge_raw_dim=arch_flags.edge_raw_dim,
        complete_edges=arch_flags.complete_edges,
    )
    val_cache.arch_variant = arch_variant  # type: ignore[attr-defined]
    # A12: fit branch Δθ scale on train; store on cache for train_one_seed.
    gamma_theta = float(arch_flags.gamma_theta_default)
    dtheta_scale = 0.1
    if arch_flags.branch_dtheta_loss:
        static0 = train_cache.static_at(int(train_split.network_index[0].item()))
        assert train_cache._target is not None
        dtheta_scale = fit_branch_dtheta_scale(
            train_cache._target, static0.edge_index, static0.num_buses
        )
        print(
            f"[piggn] A12 dtheta_scale={dtheta_scale:.4g} gamma_theta={gamma_theta:g}",
            flush=True,
        )
    train_cache.dtheta_scale = dtheta_scale  # type: ignore[attr-defined]
    train_cache.gamma_theta = gamma_theta  # type: ignore[attr-defined]
    val_cache.dtheta_scale = dtheta_scale  # type: ignore[attr-defined]
    val_cache.gamma_theta = gamma_theta  # type: ignore[attr-defined]
    _log_rpe_build_diagnostics(train_cache, rpe_norm, out_dir=out_dir)

    # Train/valid contamination check (separate parquet folders; fraction is a prefix of each).
    try:
        from piggn_grit_v10.diag_verify import train_valid_disjoint_report

        contam = train_valid_disjoint_report(train_cache, val_cache)
        print(
            f"[piggn] contamination check: n_train={contam['n_train']} n_valid={contam['n_valid']} "
            f"same_object={contam['same_split_object']} identical_fp={contam['identical_fingerprint']} "
            f"pass_disjoint={contam['pass_disjoint']}",
            flush=True,
        )
        print(f"[piggn]   {contam.get('note', '')}", flush=True)
        (out_dir / "contamination_check.json").write_text(
            json.dumps(contam, indent=2), encoding="utf-8"
        )
        if not contam.get("pass_disjoint", False):
            raise RuntimeError(
                "train/valid contamination check failed — refuse to train on overlapping pools"
            )
    except ImportError:
        print("[piggn] contamination check skipped (diag_verify import failed)", flush=True)

    # Spec §12: supervised scales from train unknown-slot std (not hardcoded guesses).
    assert train_cache._target is not None
    types0 = train_cache.static_at(int(train_split.network_index[0].item())).types
    scales = fit_supervised_scales(train_cache._target, types0)
    (out_dir / "supervised_scales.json").write_text(
        json.dumps({"scales": scales, "source": "train_target_unknown_std"}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[piggn] supervised scales (train std of unknowns): "
        f"P={scales['P']:.4g} Q={scales['Q']:.4g} V={scales['V']:.4g} theta={scales['theta']:.4g} "
        f"(defaults were P/Q/V/th={DEFAULT_SUPERVISED_SCALES['P']}/"
        f"{DEFAULT_SUPERVISED_SCALES['Q']}/{DEFAULT_SUPERVISED_SCALES['V']}/"
        f"{DEFAULT_SUPERVISED_SCALES['theta']})",
        flush=True,
    )
    if float(args.lambda_physics) <= 1.0 + 1e-12:
        print(
            "[piggn] WARNING: lambda_physics=1 with V/theta-heavy L_sup often yields "
            "||g_phys|| << ||g_sup|| and pred PBL stuck near x0 (~0.7) — far above TPGT "
            "case57 N (~0.01). Prefer validating a lambda sweep (e.g. 1,3,10,15,30) "
            "with model selection on valid PBL.",
            flush=True,
        )

    print(
        "\n=== loading test splits once (full N/N-1/N-2/C2I; reused every checkpoint) ===",
        flush=True,
    )
    test_caches = load_test_caches(
        data_root,
        device,
        rpe_norm,
        rpe_variant=rpe_variant,
        rpe_alpha=rpe_alpha,
        edge_raw_dim=arch_flags.edge_raw_dim,
        complete_edges=arch_flags.complete_edges,
        arch_variant=arch_variant,
    )
    print(
        f"[piggn] test categories ready: {list(test_caches)}  "
        f"figures → {(out_dir / 'results').resolve()}",
        flush=True,
    )

    all_test_reports: dict[str, dict[str, dict[str, float]]] = {}
    for seed in seeds:
        print(f"\n=== training seed {seed} ===", flush=True)
        _model, last_test = train_one_seed(
            seed=seed,
            train_cache=train_cache,
            val_cache=val_cache,
            test_caches=test_caches,
            device=device,
            epochs=epochs,
            lr=args.lr,
            lambda_physics=args.lambda_physics,
            batch_size=batch_size,
            micro_batch=micro_batch,
            out_dir=out_dir,
            scales=scales,
            rpe_norm=rpe_norm,
            allow_resume=allow_resume,
            data_fraction=fraction,
            run_periodic_diags=wants_periodic_diagnostics(default=True),
        )
        if last_test:
            all_test_reports[str(seed)] = last_test
        del _model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = {
        "experiment": "PFDelta Task 1.1 IEEE 57",
        "data_fraction": fraction,
        "epochs": epochs,
        "seeds": list(seeds),
        "batch_size": batch_size,
        "micro_batch": micro_batch,
        "n_train": int(train_split.count),
        "n_valid": int(val_split.count),
        "train_valid_disjoint": True,
        "rpe_norm": bool(rpe_norm),
        "rpe_variant": rpe_variant,
        "rpe_alpha": float(rpe_alpha),
        "rpe_channels": int(rpe_channels),
        "experiment_tag": experiment_tag_for_variant(rpe_variant) or "v1.0",
        "out_prefix": out_prefix,
        "out": str(out_dir.resolve()),
        "test": all_test_reports,
        "figures": str((out_dir / "results").resolve()),
    }
    summary_path = out_dir / "pbl_test_summary.json"
    summary_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\n=== PBL summary (p.u. on 100 MVA base) ===", flush=True)
    print(f"wrote {summary_path}", flush=True)
    print(f"figures → {(out_dir / 'results').resolve()}", flush=True)
    print(f"n_train={train_split.count}  n_valid={val_split.count}  fraction={fraction}", flush=True)
    header = f"{'category':<8}  " + "  ".join(f"seed{s}_mean" for s in seeds)
    print(header, flush=True)
    for label, _, _, _ in TEST_CATEGORIES:
        if label not in test_caches:
            continue
        cells = []
        for seed in seeds:
            val = all_test_reports.get(str(seed), {}).get(label, {}).get("pbl_mean", float("nan"))
            cells.append(f"{val:.6g}")
        print(f"{label:<8}  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from None
