"""Generate the Breeze TTS 2 training fakes through the local Gust server (127.0.0.1 only).

Reads data/manifests/breeze_jobs.csv, writes data/generated/breeze/<id>.wav (24 kHz, as returned)
and appends to data/manifests/breeze_done.csv. Resumable: finished ids are skipped.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8080"
OUT = ROOT / "data/generated/breeze"
DONE = ROOT / "data/manifests/breeze_done.csv"
CFG = 2.0
MAX_TOKENS = int(os.environ.get("BREEZE_MAX_TOKENS", "52"))  # 12.5 frames/s: 52 -> 4.16 s; only the first 4.0 s is used


def register(voice: str, ref_path: str, ref_text: str) -> None:
    subprocess.run(
        ["curl", "-sf", "-X", "POST", f"{URL}/v1/voices",
         "--form-string", f"name={voice}",
         "-F", f"ref_audio=@{ROOT / ref_path}",
         "--form-string", f"ref_text={ref_text}"],
        check=True, capture_output=True,
    )


def speak(job: dict) -> np.ndarray:
    fields = {"text": job["text"], "instruction": job["instruction"], "cfg_scale": CFG,
              "seed": int(job["seed"]), "max_new_tokens": MAX_TOKENS}
    if job["mode"] == "clone":
        fields["voice_id"] = job["voice"]
    body = urllib.parse.urlencode(fields).encode()
    for attempt in range(20):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{URL}/v1/audio/speech", data=body), timeout=300) as r:
                pcm = r.read()
            return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        except urllib.error.HTTPError as e:
            if e.code == 409:  # busy
                time.sleep(0.5)
                continue
            raise RuntimeError(f"{e.code} {e.read()[:300]!r}") from e
    raise RuntimeError("server stayed busy")


def main() -> None:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    jobs = pd.read_csv(ROOT / "data/manifests/breeze_jobs.csv", keep_default_na=False)
    if limit:
        jobs = jobs.head(limit)
    done = set(pd.read_csv(DONE).id) if DONE.exists() else set()
    OUT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{URL}/v1/voices", timeout=30) as r:  # array of voice objects
        have = {v["id"].lower() for v in json.loads(r.read())}
    registered = set()
    new = not DONE.exists()
    with open(DONE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "split", "mode", "voice", "seconds", "gen_seconds"])
        t_all = time.time()
        n = 0
        for job in jobs.to_dict("records"):
            if job["id"] in done:
                continue
            if job["mode"] == "clone" and job["voice"].lower() not in registered | have:
                register(job["voice"], job["ref_path"], job["ref_text"])
                registered.add(job["voice"].lower())
            t0 = time.time()
            try:
                audio = speak(job)
            except Exception as e:  # noqa: BLE001
                print("FAIL", job["id"], e, flush=True)
                continue
            dt = time.time() - t0
            sf.write(OUT / f"{job['id']}.wav", audio, 24000, subtype="PCM_16")
            w.writerow([job["id"], job["split"], job["mode"], job["voice"], round(len(audio) / 24000, 2), round(dt, 2)])
            f.flush()
            n += 1
            if n % 25 == 0:
                el = time.time() - t_all
                print(f"{n} clips, {el / n:.2f} s/clip", flush=True)
    print("finished", n, flush=True)


if __name__ == "__main__":
    main()
