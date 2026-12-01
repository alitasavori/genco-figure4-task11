# PI-GNN–GRIT v1.0 — documented baseline limitations

## Local GNN edges (two features)

- Series edges use branch series admittance from `r, x` only: `[g_series, b_series]`.
- Line charging and bus shunts are modeled as **shunt-to-ground** edges.
  - MATPOWER path: `GS/BS` ÷ `baseMVA` plus half of each in-service branch `BR_B`.
  - PFΔ parquet path: Ybus **row sum** (device + charging of in-service branches), so N−1/N−2 drop outaged charging automatically.
- **Transformer off-nominal tap and phase shift** are not encoded in GNN series features.
  Correct from-side charging would be `B_line/(2|t|²)`; the local graph remains an accepted approximation.
  Tap/shift remain in the full `Y_bus` used for spectral RPE and the physics loss.

## Initialization

- Uses specified loads and scheduled `PG`.
- PQ: `Q⁽⁰⁾ = QG_spec − QD` (fixed reactive generation when present).
- PV: `Q⁽⁰⁾ = 0` — never uses solved `QG`.
- Slack `P⁽⁰⁾`, `Q⁽⁰⁾` balance the **initialized** non-slack injections.

## Contingency consistency (N / N−1 / N−2)

For each scenario topology `Network`: local series edges, shunt row-sums, `Y`, spectral RPE, and island mask are built from that same `Network` (not reused from the intact base case).

## Training protocol

- **Train** = `train/n/feasible` only (cut by `DATA_FRACTION`).
- **Valid** = `valid/n/feasible` only — **disjoint** from train; used for logging / checkpoint selection.
- **Test** = full feasible `N`, `N−1`, `N−2` (fraction does not shrink test).
- Close-to-infeasible (C2I / nose) is scored for Figure-4-style bars when the parquet pack is present; training remains feasible-only.
- Default `DATA_FRACTION=0.1` is a **10% training-data, feasible-only** PFΔ Task 1.1 experiment — not a full paper reproduction.

## Training / model capacity

- Same-topology micro-batches with gradient accumulation to `BATCH_SIZE`.
- Dense island-masked `N×N` GRIT (type-pair **blocked** matmuls, TPGT-style) — fine for IEEE 57; not for multi-kilo-bus without sparsification.
- Multi-island systems need per-island slack/init; current mask only blocks cross-island attention.
- Supervised scales `s_P,s_Q,s_V,s_θ` are fit from **train** unknown-slot std (spec §12); written to `supervised_scales.json`.
- Checkpoint selection: `seed_*/best.pt` tracks lowest **validation** PBL; end-of-run export reloads best (not merely last epoch).
- With `lambda_physics=1`, Colab runs often show `||g_phys||/||g_sup||≪1` and pred PBL near/above x0 (~0.7–1.0) vs TPGT case57 N (~0.01). That is a **loss-balancing / learning** issue (not a broken Ybus/GT path — GT PBL is ~1e-6). Sweep λ (e.g. 3–30) before concluding the architecture fails.
- Decoder final Linear layers are **zero-initialized** so untrained `pred == x0`. Xavier on those heads previously started PBL ~2× worse than x0; combined with V-scale-heavy `L_sup` and λ=1 this pushed training into worse-than-x0 physics while labels improved.
- **Colab / resume:** after `git reset --hard origin/main`, a **fresh train** is required to benefit from zero-init decoder heads. Resuming a legacy `last.pt` (e.g. ep24) loads old decoder weights — the init fix does not rewrite them — but **train-fitted supervised scales** still apply for any new optimization steps under this code. Prefer `FRESH_START=1` / `--no-resume` when comparing λ or measuring the init fix.
- Experimental package (select on **valid PBL**):
  - Diagnostics: `python -m piggn_grit_v10.diagnostics_task11` → `diagnostics/diagnostics_report.json` (+ `overfit_curves.json`, `direct_physics_opt.json`).
  - λ sweep: `python -m piggn_grit_v10.sweep_lambda_physics --lambdas 0,1,3,10,15,30 --epochs 30 --data-fraction 0.1 --seeds 0 --skip-test` → `results/piggn_lambda_sweep_f*/lambda_sweep_summary.json`. Equal-grad heuristic λ≈15; FO lower bound ~2.84.

## RPE variants (A0–A5)

- **Default A4 (`sqrt_gram`, tag `v1.1-sqrtgram`):** raw 6-ch equal-family `Σ^{-1}`: `Z = V Σ† Uᴴ`, `Rᴵᴵ = U Σ† Uᴴ`, `Rⱽⱽ = V Σ† Vᴴ`. Out `results/piggn_grit_v11_case57_rpe_sqrtgram_f*`. No resume to A0–A3 / A5 / legacy `…_pfdelta`.
- **A5 (`sigma_mhalf`, tag `v1.2-sigma-sqrt`):** raw 6-ch equal-family `Σ^{-1/2}` on VI/II/VV. Out `results/piggn_grit_v12_case57_rpe_sigma_mhalf_f*`. Isolated resume stem (no A4 / legacy fallback).
- **A2:** 12-ch spectrally separated (dom+rem of Z / ZᴴZ / ZZᴴ) + train-fitted channel standardization. Select via `--rpe-variant a2`.
- **A0:** original raw 6-ch Moore–Penrose stack (Z / ZᴴZ / ZZᴴ with `Σ^{-2}` on II/VV). **A1:** same 6-ch + standardization. **A3:** fractional `(Σ†)^α` on Z and `(Σ†)^{2α}` on II/VV (`--rpe-alpha`) + standardization — not equal-family.
- Standardization μ,s fit on **train topologies only**, frozen for val/test (A1/A2/A3). A4/A5 are raw like A0 (Re/Im channel scales may still differ). Pair encoder / GRIT `η` width follows `rpe_dim` (6 or 12); other hparams unchanged.
- A2/A4/A5 do not discard nonzero SVD modes. Ablation zeroes all active channels.
