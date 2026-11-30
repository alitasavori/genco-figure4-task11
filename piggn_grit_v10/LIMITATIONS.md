# PI-GNN–GRIT v1.0 — documented baseline limitations

## Local GNN edges (two features)

- Series edges use branch series admittance from `r, x` only: `[g_series, b_series]`.
- Line charging and bus shunts are modeled as **shunt-to-ground** edges with aggregated per-bus `[G, B]` in per unit (MATPOWER `GS`/`BS` ÷ `baseMVA`, plus half of each incident branch `BR_B`).
- **Transformer off-nominal tap and phase shift** are not encoded in GNN edge features. Tap/shift remain in the full `Y_bus` used for spectral RPE and the physics loss.

## Initialization

- Uses specified loads and scheduled `PG` (no solved `Q_G` in `x0`).
- Slack \(P^{(0)}\) and \(Q^{(0)}\) balance the **initialized** non-slack \(P^{(0)}, Q^{(0)}\), not post-solve values.

## Training

- Single-graph forwards (no multi-topology batch yet).
- Dense \(N \times N\) GRIT — practical for IEEE 57, not for 8,500-bus without sparsification.
- Multi-island systems need per-island slack/init; current mask only blocks cross-island attention.