from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
PROC = ROOT / "data" / "processed"
SR = 16000

plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "text.color": "black", "axes.labelcolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})


def spectrograms():
    panels = [
        ("16k/vox_real_libri_0001.npy", "Real speech, clean (16 kHz)"),
        ("8k/vox_real_libri_0001.npy", "Real speech, after phone line"),
        ("8k/vox_qwen3_tts_fixed_fixed_001.npy", "Qwen3-TTS fake, after phone line"),
        ("8k/vox_glm_tts_fixed_fixed_001.npy", "GLM-TTS fake, after phone line"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 4.6), sharey=True)
    for ax, (rel, title) in zip(axes.flat, panels):
        x = np.load(PROC / rel).astype(np.float64)
        f, t, s = spectrogram(x, fs=SR, nperseg=512, noverlap=512 - 128, window="hann")
        db = 10 * np.log10(s + 1e-12)
        db = np.clip(db, db.max() - 80, None)
        ax.pcolormesh(t, f / 1000, db, cmap="Greys", shading="auto", rasterized=True)
        ax.axhline(3.4, color="black", ls="--", lw=0.9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    fig.savefig(OUT / "fig_spectrograms_bw.pdf", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def pipeline():
    steps = [
        ("Audio clip", "real or\nAI-made"),
        ("Clean-up", "first 4 s, silence\ncut, same volume"),
        ("Phone line", "300–3,400 Hz,\n8 kHz, G.711"),
        ("Detector", "DF Arena 500M,\n1% retrained"),
        ("Score", "chance the caller\nis human"),
    ]
    w, h, gap = 2.0, 1.2, 0.45
    total = len(steps) * w + (len(steps) - 1) * gap
    fig, ax = plt.subplots(figsize=(10, 1.55))
    ax.set_xlim(-0.08, total + 0.08)
    ax.set_ylim(-0.08, h + 0.08)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        x = i * (w + gap)
        fill = "0.88" if title == "Phone line" else "white"
        ax.add_patch(FancyBboxPatch((x, 0), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=fill, ec="black", lw=1.3))
        ax.text(x + w / 2, h - 0.27, title, ha="center", va="center",
                fontsize=12, fontweight="bold")
        ax.text(x + w / 2, 0.42, sub, ha="center", va="center", fontsize=10, linespacing=1.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, h / 2), xytext=(x + w + 0.05, h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    fig.savefig(OUT / "fig_pipeline_simple.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def finetune_effect():
    gens = ["Qwen3-TTS\n(same codec as training)", "GLM-TTS\n(unseen)", "Seed-VC\n(unseen)"]
    models = [
        ("Downloaded", [33.5, 6.0, 5.0], "white"),
        ("Fine-tuned, 200 Breeze clips", [9.0, 9.0, 8.8], "0.6"),
        ("Fine-tuned, 1,000 Breeze clips", [2.6, 15.0, 12.6], "0.15"),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.1))
    bw = 0.26
    for j, (name, vals, col) in enumerate(models):
        xs = [i + (j - 1) * bw for i in range(len(gens))]
        bars = ax.bar(xs, vals, bw, label=name, color=col, edgecolor="black", lw=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center",
                    va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(gens)))
    ax.set_xticklabels(gens)
    ax.set_ylabel("Equal error rate (%)")
    ax.set_ylim(0, 38)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.85", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    fig.savefig(OUT / "fig_finetune_effect.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    spectrograms()
    pipeline()
    finetune_effect()
