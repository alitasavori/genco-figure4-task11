"""Colab Drive persistence helpers for PI-GNN out dirs (mirror TPGT)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.train_pfdelta_task11 import (  # noqa: E402
    default_out_dir,
    experiment_out_prefix,
    foundation_model_root,
    is_persistent_drive_path,
    require_persistent_output_dir,
    resolve_out_dir,
)


def test_default_out_dir_local_relative(monkeypatch):
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: False
    )
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.google_drive_root", lambda: None
    )
    out = default_out_dir(1.0, variant="a6")
    assert out == Path("results") / f"{experiment_out_prefix('a6')}_f1"
    assert "a6" in out.name
    assert out.name.endswith("_f1")


def test_default_out_dir_colab_uses_foundation_model(tmp_path, monkeypatch):
    drive = tmp_path / "MyDrive"
    foundation = drive / "Foundation Model"
    foundation.mkdir(parents=True)
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: True
    )
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.google_drive_root", lambda: drive
    )
    out = default_out_dir(0.3, variant="a9")
    assert out == foundation / f"{experiment_out_prefix('a9')}_f0p3"
    assert "a9" in out.name
    assert "dual_inter" in out.name
    assert str(out).replace("\\", "/").endswith(
        f"Foundation Model/{experiment_out_prefix('a9')}_f0p3"
    )


@pytest.mark.parametrize("variant", ["a6", "a7", "a8", "a9", "a10"])
def test_default_out_dir_keeps_arch_stem_on_drive(tmp_path, monkeypatch, variant):
    drive = tmp_path / "MyDrive"
    (drive / "Foundation Model").mkdir(parents=True)
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: True
    )
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.google_drive_root", lambda: drive
    )
    out = default_out_dir(1.0, variant=variant)
    assert out.parent.name == "Foundation Model"
    assert variant in out.name
    assert experiment_out_prefix(variant) in out.name


def test_resolve_out_dir_fails_without_drive_on_colab(monkeypatch):
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: True
    )
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.google_drive_root", lambda: None
    )
    with pytest.raises(RuntimeError, match="Google Drive is not mounted"):
        resolve_out_dir(None, 1.0, variant="a6")


def test_require_persistent_rejects_ephemeral_colab(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: True
    )
    ephemeral = tmp_path / "content" / "genco" / "results" / "piggn_run"
    with pytest.raises(RuntimeError, match="Foundation Model"):
        require_persistent_output_dir(ephemeral, purpose="PI-GNN–GRIT")


def test_is_persistent_drive_path_string_markers():
    drive_path = Path("/content/drive/MyDrive/Foundation Model/piggn_grit_v13_case57_a6_rpe_std_k5_f1")
    assert is_persistent_drive_path(drive_path) is True
    assert is_persistent_drive_path(Path("/content/genco-figure4-task11/results/x")) is False


def test_foundation_model_root_local_opt_in(tmp_path, monkeypatch):
    drive = tmp_path / "MyDrive"
    foundation = drive / "Foundation Model"
    foundation.mkdir(parents=True)
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.in_colab", lambda: False
    )
    monkeypatch.setattr(
        "piggn_grit_v10.train_pfdelta_task11.google_drive_root", lambda: drive
    )
    monkeypatch.delenv("PIGGN_USE_DRIVE_OUT", raising=False)
    assert foundation_model_root() is None
    assert default_out_dir(1.0, variant="a4") == Path(
        "results/piggn_grit_v11_case57_rpe_sqrtgram_f1"
    )
    monkeypatch.setenv("PIGGN_USE_DRIVE_OUT", "1")
    assert foundation_model_root() == foundation
    assert default_out_dir(1.0, variant="a4").parent == foundation
