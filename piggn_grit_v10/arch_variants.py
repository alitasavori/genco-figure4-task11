"""Next-gen experiment variant selector (A5 baseline + A6–A13).

Selection (env / CLI, same pattern as ``RPE_VARIANT=a5``):
  ``ARCH_VARIANT`` / ``PIGGN_ARCH_VARIANT`` / ``PIGGN_RPE_VARIANT`` / ``--arch-variant``

Rules
-----
* ``a5`` (and a0–a4) keep the historical 3-layer default and existing stems.
* ``a6``–``a13`` (including named combo ``a9`` = A7+A8) are isolated next-gen
  stems with **5** GNN–GRIT layers by default.
* Named experiments are independently selectable. Orthogonal flags document how
  A12/A13 (objective) can later compose with architecture variants; further
  combined stems get new isolated prefixes when enabled.
* Checkpoint resume rejects cross-variant / cross-stem / mismatched ``k_layers``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

LEGACY_RPE_VARIANTS = frozenset({"a0", "a1", "a2", "a3", "a4", "a5"})
NEXTGEN_ARCH_VARIANTS = frozenset(
    {"a6", "a7", "a8", "a9", "a9a", "a9b", "a10", "a11", "a11b", "a12", "a13"}
)
ARCH_VARIANTS = LEGACY_RPE_VARIANTS | NEXTGEN_ARCH_VARIANTS

ARCH_VARIANT_ALIASES: dict[str, str] = {
    "sigma_mhalf": "a5",
    "sigma_sqrt": "a5",
    "sigma-sqrt": "a5",
    "v1.2-sigma-sqrt": "a5",
    "a5_sigma_mhalf": "a5",
    "sqrt_gram": "a4",
    "sqrtgram": "a4",
    "channel_std": "a6",
    "a6_std": "a6",
    "dual_residual": "a7",
    "dual_res": "a7",
    "intermediate_sup": "a8",
    "aux_sup": "a8",
    # Named A7+A8 composition (keeps a9a/a9b as slack-RPE stems).
    "dual_inter": "a9",
    "dual_inter_sup": "a9",
    "a7a8": "a9",
    "a7_a8": "a9",
    "a7+a8": "a9",
    "slack_rpe": "a9a",
    "slack_rpe_a": "a9a",
    "slack_rpe_b": "a9b",
    "complete_edges": "a10",
    "edge6": "a10",
    "signed_elec": "a11",
    "signed_agg": "a11",
    "signed_complex": "a11b",
    "branch_dtheta": "a12",
    "dtheta_loss": "a12",
    "balanced_phys": "a13",
    "phys_balance": "a13",
}

DEFAULT_ARCH_VARIANT = "a5"
DEFAULT_K_LAYERS_LEGACY = 3
DEFAULT_K_LAYERS_NEXTGEN = 5

# A8 intermediate-supervision layer weights for K=5 (progressive → 1.0 on final).
# Configurable via ``PIGGN_A8_BETA`` as comma-separated floats (length = k_layers).
A8_BETA_K5: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 1.0)
A8_BETA_K3: tuple[float, ...] = (0.1, 0.2, 1.0)  # legacy 3-layer fallback

# Human-facing experiment tags (logs / run_config / notebook).
EXPERIMENT_TAGS: dict[str, str] = {
    "a4": "v1.1-sqrtgram",
    "a5": "v1.2-sigma-sqrt",
    "a6": "v1.3-a6-rpe-std-k5",
    "a7": "v1.3-a7-dual-res-k5",
    "a8": "v1.3-a8-inter-sup-k5",
    "a9": "v1.3-a9-dual-inter-k5",
    "a9a": "v1.3-a9a-slack-rpe-k5",
    "a9b": "v1.3-a9b-slack-rpe-k5",
    "a10": "v1.3-a10-edge6-k5",
    "a11": "v1.3-a11-signed-elec-k5",
    "a11b": "v1.3-a11b-signed-cplx-k5",
    "a12": "v1.3-a12-dtheta-loss-k5",
    "a13": "v1.3-a13-balanced-phys-k5",
}

# Isolated out_dir stems (mirror a5 v12 isolation).
OUT_PREFIXES: dict[str, str] = {
    "a4": "piggn_grit_v11_case57_rpe_sqrtgram",
    "a5": "piggn_grit_v12_case57_rpe_sigma_mhalf",
    "a6": "piggn_grit_v13_case57_a6_rpe_std_k5",
    "a7": "piggn_grit_v13_case57_a7_dual_res_k5",
    "a8": "piggn_grit_v13_case57_a8_inter_sup_k5",
    "a9": "piggn_grit_v13_case57_a9_dual_inter_k5",
    "a9a": "piggn_grit_v13_case57_a9a_slack_rpe_k5",
    "a9b": "piggn_grit_v13_case57_a9b_slack_rpe_k5",
    "a10": "piggn_grit_v13_case57_a10_edge6_k5",
    "a11": "piggn_grit_v13_case57_a11_signed_elec_k5",
    "a11b": "piggn_grit_v13_case57_a11b_signed_cplx_k5",
    "a12": "piggn_grit_v13_case57_a12_dtheta_loss_k5",
    "a13": "piggn_grit_v13_case57_a13_balanced_phys_k5",
}
V10_OUT_PREFIX = "piggn_grit_v10_case57_pfdelta"

# Composition notes for logs / run_config (named stems stay independently runnable).
COMBINE_LATER_NOTES = (
    "Named combo a9 = dual_residual + intermediate_sup (A7+A8). "
    "Further orthogonal composition (future): architecture flags "
    "(complete_edges / signed_elec) with objective flags "
    "(branch_dtheta_loss / balanced_phys) and RPE flags "
    "(rpe_channel_std / slack_conditioned). "
    "Each named experiment remains independently runnable; additional "
    "combined stems get new isolated prefixes when enabled."
)


@dataclass(frozen=True)
class ArchFlags:
    """Resolved knobs for one named experiment (not a free product of flags)."""

    variant: str
    # RPE construction key passed to ``compute_spectral_rpe`` / caches.
    rpe_key: str
    rpe_channels: int
    rpe_channel_std: bool
    dual_residual: bool
    intermediate_sup: bool
    complete_edges: bool
    edge_raw_dim: int  # 2 baseline, 6 for A10
    signed_elec: bool
    signed_complex: bool  # A11b
    branch_dtheta_loss: bool
    balanced_phys: bool
    k_layers: int
    isolated: bool
    experiment_tag: str | None
    out_prefix: str
    a8_beta: tuple[float, ...] = field(default_factory=tuple)
    gamma_theta_default: float = 0.1  # A12

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_variant": self.variant,
            "rpe_key": self.rpe_key,
            "rpe_channels": self.rpe_channels,
            "rpe_channel_std": self.rpe_channel_std,
            "dual_residual": self.dual_residual,
            "intermediate_sup": self.intermediate_sup,
            "complete_edges": self.complete_edges,
            "edge_raw_dim": self.edge_raw_dim,
            "signed_elec": self.signed_elec,
            "signed_complex": self.signed_complex,
            "branch_dtheta_loss": self.branch_dtheta_loss,
            "balanced_phys": self.balanced_phys,
            "k_layers": self.k_layers,
            "isolated": self.isolated,
            "experiment_tag": self.experiment_tag,
            "out_prefix": self.out_prefix,
            "a8_beta": list(self.a8_beta),
            "gamma_theta_default": self.gamma_theta_default,
            "combine_later": COMBINE_LATER_NOTES,
        }


_ACTIVE: str = DEFAULT_ARCH_VARIANT


def normalize_arch_variant(variant: str | None) -> str:
    raw = (variant or DEFAULT_ARCH_VARIANT).strip().lower()
    v = ARCH_VARIANT_ALIASES.get(raw, raw)
    if v not in ARCH_VARIANTS:
        raise ValueError(
            f"arch_variant must be one of {sorted(ARCH_VARIANTS)}, got {variant!r}"
        )
    return v


def is_nextgen_variant(variant: str | None = None) -> bool:
    return normalize_arch_variant(variant) in NEXTGEN_ARCH_VARIANTS


def is_isolated_arch_variant(variant: str | None = None) -> bool:
    v = normalize_arch_variant(variant)
    return v in ("a4", "a5") or v in NEXTGEN_ARCH_VARIANTS


def default_k_layers(variant: str | None = None) -> int:
    v = normalize_arch_variant(variant)
    if v in NEXTGEN_ARCH_VARIANTS:
        env = os.environ.get("PIGGN_K_LAYERS", "").strip()
        if env:
            return max(1, int(env))
        return DEFAULT_K_LAYERS_NEXTGEN
    env = os.environ.get("PIGGN_K_LAYERS", "").strip()
    if env:
        return max(1, int(env))
    return DEFAULT_K_LAYERS_LEGACY


def parse_a8_beta(k_layers: int) -> tuple[float, ...]:
    """Progressive β ending at 1.0; override with ``PIGGN_A8_BETA=…``."""
    env = os.environ.get("PIGGN_A8_BETA", "").strip()
    if env:
        parts = tuple(float(x.strip()) for x in env.split(",") if x.strip())
        if len(parts) != int(k_layers):
            raise ValueError(
                f"PIGGN_A8_BETA length {len(parts)} != k_layers={k_layers}"
            )
        return parts
    if int(k_layers) == 5:
        return A8_BETA_K5
    if int(k_layers) == 3:
        return A8_BETA_K3
    # Generic progressive ramp ending at 1.0.
    if k_layers <= 1:
        return (1.0,)
    step = 0.05
    betas = [step * (i + 1) for i in range(k_layers - 1)]
    betas.append(1.0)
    return tuple(float(b) for b in betas)


def experiment_tag_for_arch(variant: str | None = None) -> str | None:
    return EXPERIMENT_TAGS.get(normalize_arch_variant(variant))


def out_prefix_for_arch(variant: str | None = None) -> str:
    v = normalize_arch_variant(variant)
    return OUT_PREFIXES.get(v, V10_OUT_PREFIX)


def rpe_key_for_arch(variant: str | None = None) -> str:
    """Spectral RPE construction key (cache / compute_spectral_rpe)."""
    v = normalize_arch_variant(variant)
    if v == "a6":
        return "a5"  # same Σ^{-1/2} formula; std applied separately
    if v in ("a9a", "a9b"):
        return v
    if v in LEGACY_RPE_VARIANTS:
        return v
    # Architecture / objective variants use raw A5 RPE by default.
    return "a5"


def rpe_channels_for_arch(variant: str | None = None) -> int:
    v = normalize_arch_variant(variant)
    if v == "a2":
        return 12
    if v == "a9a":
        return 12  # 6 full-Y + 6 slack-conditioned
    if v == "a9b":
        return 12  # slack-cond non-slack + slack-related channels
    return 6


def resolve_arch_flags(variant: str | None = None, *, k_layers: int | None = None) -> ArchFlags:
    v = normalize_arch_variant(variant)
    k = int(k_layers) if k_layers is not None else default_k_layers(v)
    rpe_key = rpe_key_for_arch(v)
    channels = rpe_channels_for_arch(v)
    want_dual = v in ("a7", "a9")
    want_inter = v in ("a8", "a9")
    return ArchFlags(
        variant=v,
        rpe_key=rpe_key,
        rpe_channels=channels,
        rpe_channel_std=(v == "a6") or (v in ("a1", "a2", "a3")),
        dual_residual=want_dual,
        intermediate_sup=want_inter,
        complete_edges=(v == "a10"),
        edge_raw_dim=6 if v == "a10" else 2,
        signed_elec=(v in ("a11", "a11b")),
        signed_complex=(v == "a11b"),
        branch_dtheta_loss=(v == "a12"),
        balanced_phys=(v == "a13"),
        k_layers=k,
        isolated=is_isolated_arch_variant(v),
        experiment_tag=experiment_tag_for_arch(v),
        out_prefix=out_prefix_for_arch(v),
        a8_beta=parse_a8_beta(k) if want_inter else tuple(),
        gamma_theta_default=float(os.environ.get("PIGGN_GAMMA_THETA", "0.1") or 0.1),
    )


def configure_arch(variant: str | None = None, *, k_layers: int | None = None) -> ArchFlags:
    """Set process-wide active arch variant and return resolved flags."""
    global _ACTIVE
    flags = resolve_arch_flags(variant, k_layers=k_layers)
    _ACTIVE = flags.variant
    return flags


def active_arch_variant() -> str:
    return _ACTIVE


def active_arch_flags() -> ArchFlags:
    return resolve_arch_flags(_ACTIVE)


def parse_arch_variant_from_env() -> str:
    """Prefer ARCH_VARIANT, then PIGGN_ARCH_VARIANT, then PIGGN_RPE_VARIANT."""
    for key in ("ARCH_VARIANT", "PIGGN_ARCH_VARIANT", "PIGGN_RPE_VARIANT"):
        raw = os.environ.get(key, "").strip()
        if raw:
            return normalize_arch_variant(raw)
    return DEFAULT_ARCH_VARIANT
