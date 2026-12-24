"""Result tables and DET curves from score files (report, section 2).

usage: python -m src.evaluate LABEL=NAME [LABEL=NAME ...] [--select voxcpm]
  each NAME has results/scores/NAME_test.csv and NAME_sel.csv (made by score.py); the first is the
  reference for paired differences (normally the downloaded model).

Writes results/tables/eer_long.csv, results/tables/main_table.md, results/figures/det_8k.png.
- EER per model x version (16k/8k) x test generator, each against the same 1,500 real clips
- 95% CI: 1,000 stratified bootstrap resamples
- fixed threshold: EER point of the selection set (dev real vs held-out generator, 8 kHz) of
  each model; FAR (AI callers accepted) and FRR (real callers flagged) on the 8 kHz test set
- paired bootstrap of EER(model) - EER(reference) on the same clips
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

from src.metrics import bootstrap_diff, bootstrap_eer, det_points, eer, far_frr

ROOT = Path(__file__).resolve().parents[1]

ORDER = ["glm_tts", "qwen3_tts", "chroma", "seed_vc", "rvc_v2", "vibevoice", "voxcpm"]
NICE = {"glm_tts": "GLM-TTS", "qwen3_tts": "Qwen3-TTS", "chroma": "Chroma", "seed_vc": "Seed-VC",
        "rvc_v2": "RVC v2", "vibevoice": "VibeVoice (maybe seen by DF Arena)", "voxcpm": "VoxCPM 1.5 (selection set, not a test result)"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--select", default="voxcpm")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    sel_gens = a.select.split("+")
    models = [m.split("=", 1) for m in a.models]
    rows = []
    paired = {}
    for label, name in models:
        te = pd.read_csv(ROOT / f"results/scores/{name}_test.csv")
        se = pd.read_csv(ROOT / f"results/scores/{name}_sel.csv")
        se8 = se[(se.version == "8k") & ((se.label == 1) | se.generator.isin(sel_gens))]
        sel_eer, thr = eer(se8[se8.label == 1].score.to_numpy(), se8[se8.label == 0].score.to_numpy())
        for v in ("16k", "8k"):
            d = te[te.version == v].sort_values("id")
            real = d[d.label == 1].score.to_numpy()
            for g in ORDER:
                sp = d[d.generator == g].score.to_numpy()
                if len(sp) == 0:
                    continue
                e, _ = eer(real, sp)
                lo, hi = bootstrap_eer(real, sp)
                far, frr = far_frr(real, sp, thr) if v == "8k" else (np.nan, np.nan)
                rows.append(dict(model=label, version=v, generator=g, n_real=len(real), n_spoof=len(sp), eer=e,
                                 ci_lo=lo, ci_hi=hi, far=far, frr=frr, threshold=thr, selection_eer=sel_eer))
                paired[(label, v, g)] = (real, sp)
    df = pd.DataFrame(rows)
    ref = models[0][0]
    diffs = []
    for (label, v, g), (r, s) in paired.items():
        if label == ref:
            continue
        r0, s0 = paired[(ref, v, g)]
        dlt, lo, hi = bootstrap_diff(r, s, r0, s0)
        diffs.append(dict(model=label, version=v, generator=g, diff=dlt, diff_lo=lo, diff_hi=hi))
    if diffs:
        df = df.merge(pd.DataFrame(diffs), on=["model", "version", "generator"], how="left")
    sfx = f"_{a.tag}" if a.tag else ""
    df.to_csv(ROOT / f"results/tables/eer_long{sfx}.csv", index=False)

    # markdown table: one row per model and version; EER % [95% CI]
    lines = ["| Model | Channel | " + " | ".join(NICE[g] for g in ORDER if g in set(df.generator)) + " |",
             "|---|---|" + "---|" * df.generator.nunique()]
    for label, _ in models:
        for v in ("8k", "16k"):
            cells = []
            for g in ORDER:
                r = df[(df.model == label) & (df.version == v) & (df.generator == g)]
                if r.empty:
                    continue
                r = r.iloc[0]
                c = f"{pct(r.eer)} [{pct(r.ci_lo)}–{pct(r.ci_hi)}]"
                if "diff" in r and not pd.isna(r.get("diff", np.nan)):
                    c += f"<br>Δ {100 * r['diff']:+.1f} [{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}]"
                cells.append(c)
            lines.append(f"| {label} | {'8 kHz phone' if v == '8k' else '16 kHz original'} | " + " | ".join(cells) + " |")
    lines += ["", "Fixed threshold (selection-set EER point, 8 kHz): FAR = AI callers accepted, FRR = real callers flagged.", "",
              "| Model | Selection EER | Threshold | FRR | " + " | ".join(f"FAR {NICE[g]}" for g in ORDER if g in set(df.generator)) + " |",
              "|---|---|---|---|" + "---|" * df.generator.nunique()]
    for label, _ in models:
        d = df[(df.model == label) & (df.version == "8k")]
        if d.empty:
            continue
        lines.append(f"| {label} | {pct(d.selection_eer.iloc[0])} | {d.threshold.iloc[0]:.3g} | {pct(d.frr.iloc[0])} | "
                     + " | ".join(pct(d[d.generator == g].far.iloc[0]) for g in ORDER if g in set(d.generator)) + " |")
    (ROOT / f"results/tables/main_table{sfx}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # DET curves, 8 kHz, GLM-TTS and Qwen3-TTS
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6]
    for ax, g in zip(axes, ["glm_tts", "qwen3_tts"]):
        for label, _ in models:
            if (label, "8k", g) not in paired:
                continue
            r, s = paired[(label, "8k", g)]
            far, frr = det_points(r, s)
            ok = (far > 0) & (far < 1) & (frr > 0) & (frr < 1)
            ax.plot(norm.ppf(far[ok]), norm.ppf(frr[ok]), label=f"{label} (EER {pct(eer(r, s)[0])}%)")
        ax.set_xticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
        ax.set_yticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
        ax.set_xlim(norm.ppf(0.005), norm.ppf(0.7))
        ax.set_ylim(norm.ppf(0.005), norm.ppf(0.7))
        ax.plot([-3, 1], [-3, 1], color="0.8", lw=0.8, zorder=0)
        ax.set_title(f"{NICE[g]}, G.711 µ-law 8 kHz")
        ax.set_xlabel("AI callers accepted, FAR (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("Real callers flagged, FRR (%)")
    fig.tight_layout()
    fig.savefig(ROOT / f"results/figures/det_8k{sfx}.png", dpi=160)
    print(f"wrote results/tables/main_table{sfx}.md, results/tables/eer_long{sfx}.csv, results/figures/det_8k{sfx}.png")


if __name__ == "__main__":
    main()
