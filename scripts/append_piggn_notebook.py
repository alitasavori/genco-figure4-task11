"""Append PI-GNN–GRIT v1.0 notebook cells to Task1_1.ipynb."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb_path = ROOT / "Task1_1.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))

md = {
    "cell_type": "markdown",
    "metadata": {},
    "id": "piggnv10md",
    "source": [
        "# PI-GNN–GRIT Foundation Model v1.0 (IEEE 57)\n",
        "\n",
        "Implements the **Version 1.0** spec: type-specific encoders/decoders, virtual ground node with shunt edges, "
        "six-channel spectral RPE from full `Ybus` pseudoinverse, three untied composite layers (one-hop sum-MPNN + "
        "dense type-pair GRIT with dynamic pair updates), and supervised + power-residual physics loss.\n",
        "\n",
        "Code: `genco/piggn_grit_v10/`. Runs validation tests, short IEEE-57 training, and reports errors. "
        "Optional GPU: set `DEVICE` via `torch.cuda.is_available()`. Env: `PIGGN_EPOCHS`, `PIGGN_LAMBDA_PHYS`.\n",
    ],
}

code_source = r"""import os
import sys
from pathlib import Path

REPO = Path("/content/genco-figure4-task11")


def on_colab():
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


if on_colab() and REPO.is_dir():
    os.chdir(REPO)
elif (Path.cwd() / "piggn_grit_v10").is_dir():
    pass
elif (Path.cwd() / "genco" / "piggn_grit_v10").is_dir():
    os.chdir(Path.cwd() / "genco")
else:
    raise FileNotFoundError("piggn_grit_v10 package not found — run Colab prep or cd into genco.")

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

import subprocess
import numpy as np
import torch
from pypower.case57 import case57
from pypower.runpf import runpf

from piggn_grit_v10 import (
    PiGnnGritConfig,
    PiGnnGritV10,
    graph_from_matpower_case,
    power_physics_loss,
    supervised_loss,
)

print("=== validation tests ===", flush=True)
subprocess.check_call([sys.executable, "-m", "pytest", "tests/test_piggn_grit_v10.py", "-q"])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = int(os.environ.get("PIGGN_EPOCHS", "30"))
LAMBDA_PHYS = float(os.environ.get("PIGGN_LAMBDA_PHYS", "1.0"))
LR = 3e-4
print(f"device={DEVICE}  epochs={EPOCHS}  lambda_physics={LAMBDA_PHYS}", flush=True)

graphs = []
rng = np.random.default_rng(0)
mpc_list = [("base", case57())]
for k in range(8):
    mpc = case57()
    mpc["bus"][:, 2] *= 1.0 + 0.05 * rng.standard_normal()
    mpc["bus"][:, 3] *= 1.0 + 0.05 * rng.standard_normal()
    mpc_list.append((f"pert_{k}", mpc))

for name, mpc in mpc_list:
    solved, ok = runpf(mpc.copy())
    if not ok:
        continue
    graphs.append((name, graph_from_matpower_case(solved, device=DEVICE)))
    g = graphs[-1][1]
    print(f"  graph: {name}  buses={g.num_buses}  edges={g.edge_index.shape[1]}", flush=True)

cfg = PiGnnGritConfig()
model = PiGnnGritV10(cfg).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=LR)
scales = {"P": 1.0, "Q": 1.0, "V": 0.01, "theta": 0.1}
n_params = sum(p.numel() for p in model.parameters())
print(f"trainable parameters: {n_params:,}", flush=True)

for epoch in range(1, EPOCHS + 1):
    running = 0.0
    for _, g in graphs:
        opt.zero_grad(set_to_none=True)
        pred = model(g)
        l_sup = supervised_loss(pred, g.target, g.types, scales)
        l_phys = power_physics_loss(pred, g.ybus)
        loss = l_sup + LAMBDA_PHYS * l_phys
        loss.backward()
        opt.step()
        running += float(loss)
    if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
        print(f"epoch {epoch:4d}  mean_loss={running / len(graphs):.6g}", flush=True)

_, g0 = graphs[0]
with torch.no_grad():
    pred = model(g0)
    l_sup = supervised_loss(pred, g0.target, g0.types, scales)
    l_phys = power_physics_loss(pred, g0.ybus)
    dv = (pred[:, 2] - g0.target[:, 2]).abs().max().item()
    dth = (pred[:, 3] - g0.target[:, 3]).abs().max().item()
print("\n=== IEEE 57 base case after training ===", flush=True)
print(f"  L_sup={l_sup.item():.6g}  L_phys={l_phys.item():.6g}", flush=True)
print(f"  max |dV|={dv:.6g} p.u.   max |dtheta|={dth:.6g} rad", flush=True)

out_dir = Path("results/piggn_grit_v10_case57")
out_dir.mkdir(parents=True, exist_ok=True)
ckpt = out_dir / "notebook_last.pt"
torch.save({"model": model.state_dict(), "config": cfg, "epochs": EPOCHS}, ckpt)
print(f"checkpoint: {ckpt.resolve()}", flush=True)
"""

code = {
    "cell_type": "code",
    "metadata": {},
    "id": "piggnv10run",
    "execution_count": None,
    "outputs": [],
    "source": [line + "\n" for line in code_source.splitlines()],
}
if code["source"]:
    code["source"][-1] = code["source"][-1].rstrip("\n")

nb["cells"].extend([md, code])
nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"appended 2 cells to {nb_path}")