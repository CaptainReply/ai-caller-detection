"""Score clips with DF Arena 500M (as downloaded or a fine-tuned checkpoint).

usage: python -m src.score NAME [--weights PATH] [--manifest test.csv] [--versions 16k,8k] [--split test]
                     [--device mps] [--batch 16]
writes results/scores/NAME.csv: id, version, label, generator, split, logit_spoof, logit_bona, score
(score = P(bona fide)).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import dfarena
from src.audio import fix_length

ROOT = Path(__file__).resolve().parents[1]


def load_batch(ids: list[str], version: str) -> torch.Tensor:
    return torch.from_numpy(np.stack([fix_length(np.load(ROOT / f"data/processed/{version}/{i}.npy")) for i in ids]))


def score_df(model, df: pd.DataFrame, versions: list[str], device: str, batch: int) -> pd.DataFrame:
    out = []
    for v in versions:
        t0 = time.time()
        ids = df.id.tolist()
        for k in range(0, len(ids), batch):
            chunk = ids[k : k + batch]
            x = load_batch(chunk, v).to(device)
            logits, s = dfarena.score(model, x)
            logits = logits.float().cpu().numpy()
            for i, cid in enumerate(chunk):
                out.append((cid, v, float(logits[i, 0]), float(logits[i, 1]), float(s[i])))
        print(f"{v}: {len(ids)} clips in {time.time() - t0:.0f} s", flush=True)
    sc = pd.DataFrame(out, columns=["id", "version", "logit_spoof", "logit_bona", "score"])
    return df[["id", "label", "generator", "split"]].merge(sc, on="id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--manifest", default="test.csv")
    ap.add_argument("--versions", default="16k,8k")
    ap.add_argument("--split", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    torch.manual_seed(42)
    df = pd.read_csv(ROOT / "data/manifests" / a.manifest)
    if a.split:
        df = df[df.split == a.split]
    model = dfarena.load(a.device, Path(a.weights) if a.weights else None)
    res = score_df(model, df, a.versions.split(","), a.device, a.batch)
    out = ROOT / "results/scores" / f"{a.name}.csv"
    res.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
