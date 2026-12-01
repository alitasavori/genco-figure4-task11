"""Physics-Informed GNN–GRIT foundation model — implementation specification v1.0."""

from piggn_grit_v10.graph import (
    PowerFlowGraph,
    graph_from_matpower_case,
    initialize_physical_state,
)
from piggn_grit_v10.losses import power_physics_loss, supervised_loss
from piggn_grit_v10.metrics import format_pbl_report, nodal_power_residual, pbl_stats
from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10
from piggn_grit_v10.losses import supervised_loss_components
from piggn_grit_v10.rpe import (
    DEFAULT_RPE_VARIANT,
    RpeNormStats,
    check_moore_penrose,
    compute_spectral_rpe,
    configure_rpe,
    fit_rpe_norm_stats,
    rpe_channels_for_variant,
)

__all__ = [
    "DEFAULT_RPE_VARIANT",
    "PowerFlowGraph",
    "PiGnnGritConfig",
    "PiGnnGritV10",
    "RpeNormStats",
    "check_moore_penrose",
    "compute_spectral_rpe",
    "configure_rpe",
    "fit_rpe_norm_stats",
    "rpe_channels_for_variant",
    "supervised_loss_components",
    "graph_from_matpower_case",
    "initialize_physical_state",
    "format_pbl_report",
    "nodal_power_residual",
    "pbl_stats",
    "power_physics_loss",
    "supervised_loss",
]