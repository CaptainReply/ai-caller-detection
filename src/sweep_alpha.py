"""Weight interpolation (WiSE-FT) between the downloaded and a fine-tuned DF Arena model.

theta(alpha) = theta_0 + alpha * (theta_ft - theta_0), alpha in {0.25, 0.5, 0.75, 1.0}.
alpha is chosen on the selection set (dev real vs VoxCPM 1.5, 8 kHz); never on the test set.

usage: python -m src.sweep_alpha NAME [--alphas 0.25,0.5,0.75,1.0] [--select voxcpm] [--device mps]
writes results/tables/alpha_NAME.csv and models/finetuned/NAME_best_alpha.pt (+ .txt with alpha).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from src import dfarena
from src.train import eval_eer

ROOT = Path(__file__).resolve().parents[1]


def selection_set(select: str) -> pd.DataFrame:
    tv = pd.read_csv(ROOT / "data/manifests/trainval.csv")
    test = pd.read_csv(ROOT / "data/manifests/test.csv")
    gens = {"voxcpm": ["voxcpm"], "voxcpm+vibevoice": ["voxcpm", "vibevoice"]}[select]
    return pd.concat([tv[(tv.split == "dev") & (tv.label == 1)], test[test.generator.isin(gens)]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    ap.add_argument("--select", default="voxcpm")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    sel = selection_set(a.select)
    ft_path = ROOT / f"models/finetuned/{a.name}.pt"
    base = dfarena.load("cpu").state_dict()
    ft = torch.load(ft_path, map_location="cpu", weights_only=True)
    assert set(base) == set(ft), "checkpoint layout differs from the base model"
    model = dfarena.load(a.device)
    rows = []
    for alpha in [0.0] + [float(x) for x in a.alphas.split(",")]:
        sd = {k: (base[k] + alpha * (ft[k] - base[k])) if base[k].is_floating_point() else ft[k] for k in base}
        model.load_state_dict(sd)
        e = eval_eer(model, sel, a.device)
        rows.append(dict(alpha=alpha, selection_eer=e))
        print(f"alpha {alpha:.2f}: selection EER {e:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / f"results/tables/alpha_{a.name}.csv", index=False)
    best = df[df.alpha > 0].sort_values(["selection_eer", "alpha"], ascending=[True, False]).iloc[0]
    alpha = float(best.alpha)
    sd = {k: (base[k] + alpha * (ft[k] - base[k])) if base[k].is_floating_point() else ft[k] for k in base}
    torch.save(sd, ROOT / f"models/finetuned/{a.name}_best_alpha.pt")
    (ROOT / f"models/finetuned/{a.name}_best_alpha.txt").write_text(f"{alpha}\n")
    print(f"best alpha {alpha} (selection EER {best.selection_eer:.4f})", flush=True)


if __name__ == "__main__":
    main()
