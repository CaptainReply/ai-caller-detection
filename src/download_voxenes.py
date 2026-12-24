"""Download the English original (non-augmented) VoxENES 2026 files, one by one.

Uses Kaggle's public per-file endpoint (no account needed for this public CC BY 4.0 dataset).
File list comes from data/manifests/voxenes_filelist.json (made by paging the public list API).
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "data/manifests/voxenes_filelist.json"
OUT = ROOT / "data/raw/voxenes"
URL = "https://www.kaggle.com/api/v1/datasets/download/interspeech2712/voxenes-2026?file_name="

WANTED = (
    "voxenes-2026/bonafide/english/",
    "voxenes-2026/tts/original/qwen3_tts/english/",
    "voxenes-2026/tts/original/glm_tts/english/",
    "voxenes-2026/tts/original/chroma/english/",
    "voxenes-2026/tts/original/vibevoice/english/",
    "voxenes-2026/tts/original/voxcpm/english/",
    "voxenes-2026/vc/original/openvoice_v2/english/",
    "voxenes-2026/vc/original/rvc_v2/english/",
    "voxenes-2026/vc/original/seed_vc/english/",
)


def fetch(name: str, size: int) -> str:
    dest = OUT / name.removeprefix("voxenes-2026/")
    if dest.exists() and dest.stat().st_size == size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL + urllib.parse.quote(name, safe=""), timeout=60) as r:
                data = r.read()
            if len(data) != size:
                raise IOError(f"size {len(data)} != {size}")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return "ok"
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(2 * (attempt + 1))
    return f"FAIL {name}: {err}"


def main() -> None:
    files = [(n, b) for n, b in json.load(open(LIST)) if n.startswith(WANTED)]
    print(f"{len(files)} files, {sum(b for _, b in files) / 1e9:.2f} GB", flush=True)
    done = 0
    fails = []
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 12) as ex:
        futs = [ex.submit(fetch, n, b) for n, b in files]
        for f in as_completed(futs):
            r = f.result()
            done += 1
            if r.startswith("FAIL"):
                fails.append(r)
            if done % 250 == 0:
                print(f"{done}/{len(files)} fails={len(fails)}", flush=True)
    print("finished", done, "fails", len(fails), flush=True)
    for x in fails:
        print(x)


if __name__ == "__main__":
    main()
