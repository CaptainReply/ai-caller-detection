"""Demo: is this audio file a real person or an AI voice, clean and over a simulated phone line?

usage: python -m src.detect FILE [FILE ...] [--model NAME] [--threshold-from NAME_sel]
  --model: a fine-tuned checkpoint in models/finetuned/ (default: compare the downloaded model
           with every *_best_alpha.pt found)
Each file goes through the same processing as the experiment (first 4 s, trim, -26 dBFS), then is
scored twice: the 16 kHz original, and the G.711 mu-law 8 kHz phone version.
Output: P(bona fide) per model and channel; "AI" when it is below the model's fixed threshold (the
EER point of its selection set at 8 kHz, from results/scores/<model>_sel.csv), else "human".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import dfarena
from src.audio import fix_length, process
from src.metrics import eer

ROOT = Path(__file__).resolve().parents[1]


def threshold(score_name: str) -> float:
    p = ROOT / f"results/scores/{score_name}_sel.csv"
    if not p.exists():
        return 0.5
    s = pd.read_csv(p)
    s = s[(s.version == "8k") & ((s.label == 1) | (s.generator == "voxcpm"))]
    return eer(s[s.label == 1].score.to_numpy(), s[s.label == 0].score.to_numpy())[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", action="append", help="fine-tuned checkpoint name(s) in models/finetuned/")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    names = a.model or sorted(p.stem for p in (ROOT / "models/finetuned").glob("*_best_alpha.pt"))
    models = [("as downloaded", None, "base")] + [(n, ROOT / f"models/finetuned/{n}.pt", n) for n in names]

    clips = []
    for f in a.files:
        clean, phone = process(f)
        clips.append((Path(f).name, fix_length(clean), fix_length(phone)))
    print(f"{'file':34s} {'model':26s} {'16 kHz':>14s} {'8 kHz phone':>16s}")
    for label, w, score_name in models:
        m = dfarena.load(a.device, w)
        t = threshold(score_name)
        for name, c, p in clips:
            x = torch.from_numpy(np.stack([c, p])).to(a.device)
            s = dfarena.score(m, x)[1].cpu().numpy()
            verdict = lambda v: "human" if v >= t else "AI"  # noqa: E731
            print(f"{name[:34]:34s} {label[:26]:26s} {s[0]:6.3f} {verdict(s[0]):>6s}  {s[1]:8.3f} {verdict(s[1]):>6s}")
        del m
    print("\nscore = P(bona fide), 0..1; verdict uses each model's fixed threshold (selection-set EER point, 8 kHz).")


if __name__ == "__main__":
    main()
