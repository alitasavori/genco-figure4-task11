"""TPGT-style comparative PBL bar plots for PI-GNN–GRIT (IEEE 57 Task 1.1)."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

# Same published / drawing helpers TPGT uses for Figure-4-style bars.
from plot_task1_1 import TPGT_COLOR, plot_tpgt_comparison

# TPGT case57 Task 1.1 finals from results/tpgt_run_comparison.csv (mean PBL, p.u.).
# Used as an extra reference series next to this PI-GNN run (IEEE 57 ↔ IEEE 57).
TPGT_CASE57_REF = {
    "v16": {"N": (0.00972, 0.0), "N-1": (0.0258, 0.0), "N-2": (0.0376, 0.0), "C2I": (0.0410, 0.0)},
    "v9": {"N": (0.0289, 0.0), "N-1": (0.0502, 0.0), "N-2": (0.0696, 0.0), "C2I": (0.0634, 0.0)},
}


def aggregate_pbl_across_seeds(
    all_test_reports: dict[str, dict[str, dict[str, float]]],
    categories: tuple[str, ...] = ("N", "N-1", "N-2", "C2I"),
) -> dict[str, tuple[float, float]]:
    """Per category: (mean across seeds, std across seeds) of ``pbl_mean``."""
    out: dict[str, tuple[float, float]] = {}
    for cat in categories:
        vals = []
        for seed_report in all_test_reports.values():
            row = seed_report.get(cat)
            if row is None:
                continue
            vals.append(float(row["pbl_mean"]))
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        out[cat] = (float(arr.mean()), std)
    return out


def write_piggn_bar_plots(
    *,
    out_dir: Path,
    scores: dict[str, tuple[float, float]],
    n_seeds: int,
    archive_dir: Path | None = None,
    tpgt_ref: str = "v16",
) -> list[Path]:
    """Write Figure-4-style bars (SVG+PNG), matching TPGT case57 layout.

    * ``figure4_task1.1_piggn.*`` — this run alone (same as TPGT case57 when published
      IEEE-118 baselines are not mixed in).
    * ``figure4_task1.1_piggn_vs_tpgt.*`` — this run vs recorded TPGT case57 ``tpgt_ref``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # Fill missing cats with NaN so plot_tpgt_comparison's CATEGORIES indexing works when
    # we use the published-empty ``1.1_case57`` key (bars = this model only).
    from common import CATEGORIES

    filled = {c: scores.get(c, (float("nan"), 0.0)) for c in CATEGORIES}
    label = f"PI-GNN–GRIT v1.0 ({n_seeds} seed(s))"
    solo = out_dir / "figure4_task1.1_piggn.svg"
    written.extend(
        plot_tpgt_comparison(
            "1.1_case57",
            "1.1 (case57)",
            filled,
            solo,
            tpgt_label=label,
        )
    )

    # Explicit PI-GNN vs TPGT case57 reference (more useful than empty published set).
    ref = TPGT_CASE57_REF.get(tpgt_ref, TPGT_CASE57_REF["v16"])
    cats = tuple(c for c in CATEGORIES if c in scores)
    if not cats:
        cats = CATEGORIES
    vs_path = out_dir / "figure4_task1.1_piggn_vs_tpgt.svg"
    written.extend(
        _plot_two_model_bars(
            categories=cats,
            series=[
                (f"TPGT case57 {tpgt_ref}", "#5B8FA8", [ref.get(c, (float("nan"), 0.0)) for c in cats]),
                (label, TPGT_COLOR, [filled[c] for c in cats]),
            ],
            title="Task 1.1 (case57) — PI-GNN–GRIT vs TPGT",
            output=vs_path,
        )
    )

    if archive_dir is not None:
        archive_dir = Path(archive_dir)
        archive_dir.mkdir(parents=True, exist_ok=True)
        for path in written:
            shutil.copy2(path, archive_dir / path.name)
        print(f"archived bar plots to {archive_dir}", flush=True)

    _try_display(written)
    return written


def _plot_two_model_bars(
    *,
    categories: tuple[str, ...],
    series: list[tuple[str, str, list[tuple[float, float]]]],
    title: str,
    output: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import FONT_LABEL, FONT_LEGEND, apply_plot_style, font_properties, style_axis

    apply_plot_style()
    figure, axis = plt.subplots(figsize=(10, 8))
    positions = np.arange(len(categories))
    width = 0.75 / max(len(series), 1)
    top = 0.0
    for index, (name, color, stats) in enumerate(series):
        means = [s[0] for s in stats]
        stds = [s[1] for s in stats]
        top = max(top, max(m + e for m, e in zip(means, stds)))
        offset = (index - (len(series) - 1) / 2) * width
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=stds,
            label=name,
            color=color,
            capsize=2,
            error_kw={"linewidth": 1.2},
            zorder=3,
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(list(categories))
    axis.set_ylabel("Power Balance Loss (Mean) [p.u.]")
    axis.set_ylim(0, max(1.8, 1.1 * top if top > 0 else 1.8))
    axis.yaxis.grid(True, zorder=0)
    axis.set_axisbelow(True)
    axis.set_title(title, fontproperties=font_properties(FONT_LABEL))
    legend = axis.legend(frameon=False, prop=font_properties(FONT_LEGEND), title="Model")
    legend.get_title().set_fontproperties(font_properties(FONT_LEGEND))
    style_axis(axis)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    png = output.with_suffix(".png")
    figure.savefig(output, format="svg", bbox_inches="tight")
    figure.savefig(png, format="png", dpi=120, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output} and {png.name}", flush=True)
    return [output, png]


def write_val_pbl_curve(
    history: list[dict[str, float]],
    output: Path,
    *,
    seed: int,
) -> list[Path]:
    """Line plot of train/val PBL vs epoch (written every checkpoint)."""
    if not history:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import FONT_LABEL, apply_plot_style, font_properties, style_axis

    epochs = [row["epoch"] for row in history]
    apply_plot_style()
    figure, axis = plt.subplots(figsize=(8, 5))
    if any("train_pbl" in row for row in history):
        axis.plot(
            epochs,
            [row.get("train_pbl", float("nan")) for row in history],
            marker="o",
            label="train_PBL (mean L2)",
            color="#5B8FA8",
        )
    axis.plot(
        epochs,
        [row.get("val_pbl", float("nan")) for row in history],
        marker="o",
        label="val_PBL (mean L2)",
        color=TPGT_COLOR,
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Power Balance Loss (Mean) [p.u.]")
    axis.set_title(f"PI-GNN–GRIT seed {seed} — PBL vs epoch", fontproperties=font_properties(FONT_LABEL))
    axis.yaxis.grid(True, zorder=0)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    style_axis(axis)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    png = output.with_suffix(".png")
    figure.savefig(output, format="svg", bbox_inches="tight")
    figure.savefig(png, format="png", dpi=120, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {output.resolve()} and {png.resolve()}", flush=True)
    _try_display([output, png])
    return [output, png]


def _try_display(paths: list[Path]) -> None:
    try:
        from IPython.display import Image, SVG, display

        for path in paths:
            if path.suffix.lower() == ".svg" and path.is_file():
                display(SVG(filename=str(path)))
            png = path.with_suffix(".png")
            if png.is_file():
                display(Image(filename=str(png)))
    except Exception:
        pass
