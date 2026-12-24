"""Write one weight-interpolated checkpoint: theta_0 + alpha * (theta_ft - theta_0).
Used for sensitivity checks (an alpha that was not selected); the selected alpha comes from sweep_alpha.py.
usage: python -m src.interpolate NAME ALPHA OUT_NAME
"""
import sys
from pathlib import Path

import torch

from src import dfarena

ROOT = Path(__file__).resolve().parents[1]

name, alpha, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
base = dfarena.load("cpu").state_dict()
ft = torch.load(ROOT / f"models/finetuned/{name}.pt", map_location="cpu", weights_only=True)
sd = {k: (base[k] + alpha * (ft[k] - base[k])) if base[k].is_floating_point() else ft[k] for k in base}
torch.save(sd, ROOT / f"models/finetuned/{out}.pt")
print("wrote", out, "alpha", alpha)
