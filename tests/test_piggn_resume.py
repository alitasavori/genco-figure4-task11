"""CPU-only unit checks for PI-GNN resume path resolution / continue-from-epoch."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piggn_grit_v10.model import PiGnnGritConfig, PiGnnGritV10  # noqa: E402
from piggn_grit_v10.train_pfdelta_task11 import (  # noqa: E402
    LEGACY_OUT_DIR,
    _try_resume,
    candidate_resume_dirs,
    default_out_dir,
    iter_resume_checkpoints,
    resolve_resume_checkpoint,
)


def test_candidate_resume_dirs_prefer_current_then_legacy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    legacy = results / "piggn_grit_v10_case57_pfdelta"
    f0p1 = results / "piggn_grit_v10_case57_pfdelta_f0p1"
    f0p5 = results / "piggn_grit_v10_case57_pfdelta_f0p5"
    for d in (legacy, f0p1, f0p5):
        d.mkdir(parents=True)

    dirs = candidate_resume_dirs(f0p5, 0.5, variant="a2")
    assert dirs[0] == f0p5 or dirs[0].resolve() == f0p5.resolve()
    assert any(p.name == LEGACY_OUT_DIR.name for p in dirs)
    assert any(p.name.endswith("_f0p1") for p in dirs)


def test_resolve_resume_falls_back_to_legacy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    legacy = results / "piggn_grit_v10_case57_pfdelta"
    f0p5 = results / "piggn_grit_v10_case57_pfdelta_f0p5"
    f0p5.mkdir(parents=True)
    seed_legacy = legacy / "seed_0"
    seed_legacy.mkdir(parents=True)
    ckpt = seed_legacy / "last.pt"
    ckpt.write_bytes(b"placeholder")

    found, searched = resolve_resume_checkpoint(
        f0p5, fraction=0.5, seed=0, variant="a2"
    )
    assert found is not None
    assert found.resolve() == ckpt.resolve()
    assert any(p.name == "seed_0" and "pfdelta_f0p5" in str(p) for p in searched)
    assert any(
        p.name == "seed_0" and p.parent.name == LEGACY_OUT_DIR.name for p in searched
    )


def test_iter_resume_lists_all_fraction_siblings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    f0p1 = results / "piggn_grit_v10_case57_pfdelta_f0p1"
    f0p5 = results / "piggn_grit_v10_case57_pfdelta_f0p5"
    legacy = results / "piggn_grit_v10_case57_pfdelta"
    for root in (f0p1, f0p5, legacy):
        sd = root / "seed_0"
        sd.mkdir(parents=True)
        (sd / "last.pt").write_bytes(b"x")

    found, _ = iter_resume_checkpoints(f0p5, fraction=0.5, seed=0, variant="a2")
    assert len(found) >= 3
    assert found[0].parent.parent.name.endswith("_f0p5")


def test_try_resume_continues_from_legacy_epoch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    legacy = results / "piggn_grit_v10_case57_pfdelta"
    out = results / "piggn_grit_v10_case57_pfdelta_f0p5"
    seed_dir = out / "seed_0"
    seed_dir.mkdir(parents=True)
    legacy_seed = legacy / "seed_0"
    legacy_seed.mkdir(parents=True)

    cfg = PiGnnGritConfig()
    model = PiGnnGritV10(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": cfg,
            "epoch": 24,
            "epochs": 100,
            "val_pbl_mean": 0.0123,
        },
        legacy_seed / "last.pt",
    )

    # Fresh model/opt as train_one_seed would construct.
    model2 = PiGnnGritV10(cfg)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    start, hist = _try_resume(
        seed_dir=seed_dir,
        out_dir=out,
        fraction=0.5,
        seed=0,
        model=model2,
        opt=opt2,
        device=torch.device("cpu"),
        epochs=100,
        allow_resume=True,
        rpe_variant="a2",
    )
    assert start == 25
    assert hist == []
    # Weights should match the saved checkpoint.
    for a, b in zip(model.state_dict().values(), model2.state_dict().values()):
        assert torch.allclose(a, b)


def test_try_resume_prefers_higher_epoch_among_candidates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "results"
    out = default_out_dir(0.5, variant="a2")
    legacy = LEGACY_OUT_DIR
    out_seed = out / "seed_0"
    legacy_seed = legacy / "seed_0"
    out_seed.mkdir(parents=True)
    legacy_seed.mkdir(parents=True)

    cfg = PiGnnGritConfig()
    model_hi = PiGnnGritV10(cfg)
    # Perturb so we can tell which weights were loaded.
    with torch.no_grad():
        for p in model_hi.parameters():
            p.add_(0.5)
    opt_hi = torch.optim.AdamW(model_hi.parameters(), lr=1e-3)
    torch.save(
        {
            "model": model_hi.state_dict(),
            "optimizer": opt_hi.state_dict(),
            "config": cfg,
            "epoch": 24,
            "epochs": 100,
            "val_pbl_mean": 0.01,
        },
        legacy_seed / "last.pt",
    )

    model_lo = PiGnnGritV10(cfg)
    opt_lo = torch.optim.AdamW(model_lo.parameters(), lr=1e-3)
    torch.save(
        {
            "model": model_lo.state_dict(),
            "optimizer": opt_lo.state_dict(),
            "config": cfg,
            "epoch": 1,
            "epochs": 100,
        },
        out_seed / "last.pt",
    )

    model = PiGnnGritV10(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start, _ = _try_resume(
        seed_dir=out_seed,
        out_dir=out,
        fraction=0.5,
        seed=0,
        model=model,
        opt=opt,
        device=torch.device("cpu"),
        epochs=100,
        allow_resume=True,
        rpe_variant="a2",
    )
    assert start == 25
    for a, b in zip(model_hi.state_dict().values(), model.state_dict().values()):
        assert torch.allclose(a, b)


def test_try_resume_loud_cold_start_when_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = default_out_dir(0.5, variant="a4")
    seed_dir = out / "seed_0"
    seed_dir.mkdir(parents=True)
    model = PiGnnGritV10()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start, _ = _try_resume(
        seed_dir=seed_dir,
        out_dir=out,
        fraction=0.5,
        seed=0,
        model=model,
        opt=opt,
        device=torch.device("cpu"),
        epochs=100,
        allow_resume=True,
        rpe_variant="a4",
    )
    assert start == 1
    captured = capsys.readouterr().out
    assert "resume: no last.pt" in captured
    assert "starting epoch 1" in captured


def test_a4_rejects_wrong_variant_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = default_out_dir(0.5, variant="a4")
    seed_dir = out / "seed_0"
    seed_dir.mkdir(parents=True)

    from piggn_grit_v10.rpe import configure_rpe, rpe_channels_for_variant

    configure_rpe("a2")
    cfg_a2 = PiGnnGritConfig(rpe_dim=rpe_channels_for_variant("a2"))
    model_a2 = PiGnnGritV10(cfg_a2)
    opt_a2 = torch.optim.AdamW(model_a2.parameters(), lr=1e-3)
    torch.save(
        {
            "model": model_a2.state_dict(),
            "optimizer": opt_a2.state_dict(),
            "config": cfg_a2,
            "epoch": 12,
            "epochs": 100,
            "rpe_variant": "a2",
            "rpe_channels": 12,
        },
        seed_dir / "last.pt",
    )

    configure_rpe("a4")
    cfg_a4 = PiGnnGritConfig(rpe_dim=6)
    model = PiGnnGritV10(cfg_a4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    start, _ = _try_resume(
        seed_dir=seed_dir,
        out_dir=out,
        fraction=0.5,
        seed=0,
        model=model,
        opt=opt,
        device=torch.device("cpu"),
        epochs=100,
        allow_resume=True,
        rpe_variant="a4",
    )
    assert start == 1
    configure_rpe("a4")
