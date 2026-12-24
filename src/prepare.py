"""Build manifests and process audio (src/audio.py) into data/processed/{16k,8k}/<id>.npy.

usage: python -m src.prepare test        VoxENES English originals -> test.csv, both versions
       python -m src.prepare trainval    dev-clean real + OpenVoice v2 + Breeze -> trainval.csv, 8 kHz version
                              (16 kHz too, cheap, for the optional checks)

label: 1 = bona fide, 0 = spoof (the model's own convention).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio import process

ROOT = Path(__file__).resolve().parents[1]

VOX = ROOT / "data/raw/voxenes"
MAN = ROOT / "data/manifests"
P16 = ROOT / "data/processed/16k"
P8 = ROOT / "data/processed/8k"
SEED = 42

TEST_GENS = {  # generator -> folder
    "qwen3_tts": "tts/original/qwen3_tts/english",
    "glm_tts": "tts/original/glm_tts/english",
    "chroma": "tts/original/chroma/english",
    "vibevoice": "tts/original/vibevoice/english",
    "voxcpm": "tts/original/voxcpm/english",
    "seed_vc": "vc/original/seed_vc/english",
    "rvc_v2": "vc/original/rvc_v2/english",
}


def _job(row: tuple[str, str]) -> tuple[str, float, float, str]:
    cid, path = row
    try:
        clean, phone = process(str(ROOT / path))
        np.save(P16 / f"{cid}.npy", clean)
        np.save(P8 / f"{cid}.npy", phone)
        return cid, len(clean) / 16000, float(np.sqrt(np.mean(phone**2))), ""
    except Exception as e:  # noqa: BLE001
        return cid, 0.0, 0.0, repr(e)


def run(df: pd.DataFrame, out_csv: Path) -> None:
    P16.mkdir(parents=True, exist_ok=True)
    P8.mkdir(parents=True, exist_ok=True)
    rows = list(zip(df.id, df.path))
    with ProcessPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(_job, rows, chunksize=8))
    r = pd.DataFrame(res, columns=["id", "dur_trimmed", "rms_phone", "error"])
    df = df.merge(r, on="id")
    bad = df[df.error != ""]
    if len(bad):
        print(f"{len(bad)} failed:", bad[["id", "error"]].head(10).to_string())
    df = df[df.error == ""].drop(columns="error")
    df.to_csv(out_csv, index=False)
    print(df.groupby(["split", "generator", "label"]).agg(n=("id", "size"), dur=("dur_trimmed", "mean")).round(2))


def test() -> None:
    rows = []
    for p in sorted((VOX / "bonafide/english").glob("*.flac")):
        # VoxENES's OpenVoice v2 fakes (our training spoofs) are conversions of libri_0500-0999.
        # Those 500 real clips are left out of the test set, so no test clip's content is trained on.
        if 500 <= int(p.stem.split("_")[1]) <= 999:
            continue
        rows.append(("vox_real_" + p.stem, str(p.relative_to(ROOT)), 1, "bonafide", "test"))
    for g, folder in TEST_GENS.items():
        for p in sorted((VOX / folder).rglob("*")):
            if p.suffix.lower() in (".wav", ".flac", ".mp3"):
                sub = "_".join(p.relative_to(VOX / folder).with_suffix("").parts)
                rows.append((f"vox_{g}_{sub}", str(p.relative_to(ROOT)), 0, g, "test"))
    df = pd.DataFrame(rows, columns=["id", "path", "label", "generator", "split"])
    assert df.id.is_unique
    run(df, MAN / "test.csv")


def trainval() -> None:
    real = pd.read_csv(MAN / "real_trainval.csv")
    rows = [(f"ls_{r.id}", r.path, 1, "bonafide", r.split) for r in real.itertuples()]
    ov = sorted((VOX / "vc/original/openvoice_v2/english").rglob("*"))
    ov = [p for p in ov if p.suffix.lower() in (".wav", ".flac", ".mp3")]
    rng = np.random.default_rng(SEED)
    dev_idx = set(rng.choice(len(ov), size=round(0.15 * len(ov)), replace=False).tolist())
    for i, p in enumerate(ov):
        rows.append((f"vox_openvoice_v2_{p.stem}", str(p.relative_to(ROOT)), 0, "openvoice_v2", "dev" if i in dev_idx else "train"))
    done = MAN / "breeze_done.csv"
    if done.exists():
        b = pd.read_csv(done)
        for r in b.itertuples():
            rows.append((r.id, f"data/generated/breeze/{r.id}.wav", 0, "breeze", r.split))
    df = pd.DataFrame(rows, columns=["id", "path", "label", "generator", "split"])
    assert df.id.is_unique
    run(df, MAN / "trainval.csv")
    tv = pd.read_csv(MAN / "trainval.csv")
    if (MAN / "test.csv").exists():  # selection set: dev real vs VoxCPM / VibeVoice (held out from fine-tuning)
        test = pd.read_csv(MAN / "test.csv")
        sel = pd.concat([tv[(tv.split == "dev") & (tv.label == 1)], test[test.generator.isin(["voxcpm", "vibevoice"])]])
        sel.assign(split="selection").to_csv(MAN / "selection.csv", index=False)


if __name__ == "__main__":
    {"test": test, "trainval": trainval}[sys.argv[1]]()
