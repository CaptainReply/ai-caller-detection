"""Speaker split of LibriSpeech dev-clean, real training/dev clips, and the Breeze job list.

dev-clean has 40 speakers, none in test-clean (which VoxENES's English real clips come from;
verified by sample-exact audio matches). Split by speaker: 34 train, 6 dev, gender-balanced.

Outputs (data/manifests/):
  speakers.csv        speaker, gender, split
  real_trainval.csv   id, path, speaker, split, text  (about 1,300 clips of >= 4 s)
  breeze_jobs.csv     id, split, mode (clone|design), voice, ref_path, ref_text, instruction, text, seed
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
LS = ROOT / "data/raw/librispeech/LibriSpeech"
MAN = ROOT / "data/manifests"
SEED = 42
N_REAL = 1300
N_CLONE = 500
N_DESIGN = 500

# 40 written voice descriptions: varied gender, age, accent, timbre, pace. 34 train / 6 dev.
DESIGNS = [
    "A middle-aged American man with a warm, slightly husky voice, speaking at a relaxed pace.",
    "A young British woman with a bright, clear voice and a quick, friendly delivery.",
    "An elderly man with a deep, gravelly voice and a slow, deliberate way of speaking.",
    "A woman in her thirties with a calm, professional customer-service tone.",
    "A teenage boy with a slightly nasal voice, speaking casually and a little fast.",
    "A soft-spoken older woman with a gentle, breathy voice and a Southern American accent.",
    "A confident male sales representative with an energetic, upbeat voice.",
    "A woman with an Australian accent, cheerful and chatty, medium pitch.",
    "A man with a Scottish accent and a resonant baritone voice, speaking steadily.",
    "A young woman with a high, light voice who sounds a bit nervous and hesitant.",
    "A middle-aged woman with an Indian English accent, articulate and polite.",
    "A man in his twenties with a flat, monotone voice, sounding slightly bored.",
    "A woman with a low, smoky alto voice, speaking slowly and warmly.",
    "An older British man with a crisp, formal received-pronunciation accent.",
    "A man with a strong New York accent, fast and direct.",
    "A woman in her fifties with an Irish accent, kind and conversational.",
    "A young man with a deep voice and a laid-back Californian drawl.",
    "A woman with a slight Spanish accent in English, warm and expressive.",
    "A man with a thin, reedy tenor voice, precise and a little fussy.",
    "A grandmotherly woman with a shaky, soft voice, speaking carefully.",
    "A brisk female bank officer with a clipped, efficient manner.",
    "A man with a Nigerian English accent, clear and authoritative.",
    "A cheerful young woman with a smiley, sing-song phone voice.",
    "A tired-sounding man in his forties with a rough, low voice.",
    "A woman with a Canadian accent, neutral and matter-of-fact.",
    "A man with a German accent in English, careful and measured.",
    "A young woman with vocal fry, speaking casually.",
    "A booming, theatrical older man with a rich bass voice.",
    "A woman with a Jamaican English accent, relaxed and friendly.",
    "A man with a mild Texan accent, slow and friendly.",
    "A woman with a husky voice, speaking quickly and urgently.",
    "A gentle young man with a quiet, soft-spoken voice.",
    "A middle-aged woman with a South African accent, confident and clear.",
    "An earnest young man with a slightly high voice and a Midwestern accent.",
    # dev (last 6)
    "A woman in her sixties with a warm, low voice and a London accent.",
    "A man with a French accent in English, smooth and relaxed.",
    "A young woman with a crisp, fast American delivery, like a news reader.",
    "A man in his fifties with a hoarse, smoker's voice, speaking slowly.",
    "A woman with a Filipino English accent, polite and upbeat.",
    "A calm, reassuring male doctor with a soft baritone voice.",
]
CLONE_INSTRUCTIONS = [
    "Speak clearly and naturally.",
    "Speak naturally, as if talking on the phone.",
    "Speak in a calm, conversational tone.",
    "Speak a little faster, in a friendly tone.",
    "Speak in a relaxed, matter-of-fact way.",
]


def read_speakers() -> pd.DataFrame:
    rows = []
    for line in (LS / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        p = [x.strip() for x in line.split("|")]
        if len(p) >= 3 and p[2] == "dev-clean":
            rows.append((p[0], p[1]))
    return pd.DataFrame(rows, columns=["speaker", "gender"])


def read_utts() -> pd.DataFrame:
    rows = []
    for t in sorted((LS / "dev-clean").glob("*/*/*.trans.txt")):
        for line in t.read_text().splitlines():
            uid, text = line.split(" ", 1)
            p = t.parent / f"{uid}.flac"
            info = sf.info(str(p))
            rows.append((uid, str(p.relative_to(ROOT)), uid.split("-")[0], text, info.frames / info.samplerate))
    return pd.DataFrame(rows, columns=["id", "path", "speaker", "text", "dur"])


def tts_text(t: str) -> str:
    t = t.strip().lower().capitalize()
    t = re.sub(r"\bi\b", "I", t)
    return t if t.endswith((".", "?", "!")) else t + "."


def main() -> None:
    rng = random.Random(SEED)
    spk = read_speakers()
    dev = []
    for g in ("F", "M"):
        s = sorted(spk[spk.gender == g].speaker)
        rng.shuffle(s)
        dev += s[:3]
    spk["split"] = ["dev" if s in dev else "train" for s in spk.speaker]
    spk.to_csv(MAN / "speakers.csv", index=False)
    split_of = dict(zip(spk.speaker, spk.split))

    utts = read_utts()
    utts["split"] = utts.speaker.map(split_of)
    utts["words"] = utts.text.str.split().str.len()

    # real clips: >= 4 s, about N_REAL, spread evenly over speakers
    long = utts[utts.dur >= 4.2]
    per = N_REAL // len(spk) + 1
    real = pd.concat([d.sample(min(per, len(d)), random_state=SEED) for _, d in long.groupby("speaker")])
    real = real.sample(frac=1, random_state=SEED).head(N_REAL)
    real[["id", "path", "speaker", "split", "text"]].to_csv(MAN / "real_trainval.csv", index=False)

    # Breeze texts: 12-25 words (about 4-8 s of speech), from the same split, never a real clip's own text
    used = set(real.id)
    pool = {s: utts[(utts.split == s) & utts.words.between(12, 25) & ~utts.id.isin(used)].text.tolist() for s in ("train", "dev")}
    for s in pool:
        rng.shuffle(pool[s])
    cursor = {"train": 0, "dev": 0}

    def next_text(split: str) -> str:
        t = pool[split][cursor[split] % len(pool[split])]
        cursor[split] += 1
        return tts_text(t)

    # clone references: one 8-15 s utterance per speaker, its own transcript as ref_text
    refs = {}
    for s, d in utts[utts.dur.between(8, 15)].groupby("speaker"):
        r = d.sort_values("dur").iloc[len(d) // 2]
        refs[s] = (r.path, tts_text(r.text))

    jobs = []
    speakers = sorted(refs)
    for k in range(N_CLONE):
        s = speakers[k % len(speakers)]
        split = split_of[s]
        jobs.append(dict(split=split, mode="clone", voice=f"ls{s}", ref_path=refs[s][0], ref_text=refs[s][1],
                         instruction=rng.choice(CLONE_INSTRUCTIONS), text=next_text(split), seed=rng.randrange(2**31)))
    for k in range(N_DESIGN):
        i = k % len(DESIGNS)
        split = "dev" if i >= 34 else "train"
        jobs.append(dict(split=split, mode="design", voice=f"design{i:02d}", ref_path="", ref_text="",
                         instruction=DESIGNS[i], text=next_text(split), seed=rng.randrange(2**31)))
    rng.shuffle(jobs)  # interleave, so a partial run is still balanced
    df = pd.DataFrame(jobs)
    df.insert(0, "id", [f"breeze_{i:04d}" for i in range(len(df))])
    df.to_csv(MAN / "breeze_jobs.csv", index=False)

    print(spk.groupby(["split", "gender"]).size())
    print("real", real.groupby("split").size().to_dict(), "dur", real.dur.describe()[["min", "50%"]].round(1).to_dict())
    print("breeze", df.groupby(["split", "mode"]).size().to_dict(), "clone refs", len(refs))


if __name__ == "__main__":
    main()
