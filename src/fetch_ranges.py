"""Download one large file with parallel HTTP range requests, then check its SHA-256.

usage: python -m src.fetch_ranges URL DEST SHA256 [threads]
Parts are kept in DEST.parts/ so a rerun resumes.
"""
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 32 * 1024 * 1024


def size_of(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def get_part(url: str, parts: Path, i: int, start: int, end: int) -> None:
    p = parts / f"{i:05d}"
    want = end - start + 1
    for attempt in range(8):
        have = p.stat().st_size if p.exists() else 0
        if have == want:
            return
        if have > want:
            p.unlink()
            have = 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start + have}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r, open(p, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:  # noqa: BLE001
            print(f"part {i} attempt {attempt}: {e}", flush=True)
    if not p.exists() or p.stat().st_size != want:
        raise IOError(f"part {i} incomplete")


def main() -> None:
    url, dest, sha = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    total = size_of(url)
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    ranges = [(i, s, min(s + CHUNK, total) - 1) for i, s in enumerate(range(0, total, CHUNK))]
    print(f"{total} bytes, {len(ranges)} parts", flush=True)
    if len(sys.argv) > 5:  # seed: a partial sequential download of the same file (prefix bytes)
        seed = Path(sys.argv[5])
        n = seed.stat().st_size if seed.exists() else 0
        with open(seed, "rb") as f:
            for i, s, e in ranges:
                p = parts / f"{i:05d}"
                if e < n and not p.exists():
                    f.seek(s)
                    p.write_bytes(f.read(e - s + 1))
        print(f"seeded {n} bytes from {seed.name}", flush=True)
    with ThreadPoolExecutor(threads) as ex:
        for k, _ in enumerate(ex.map(lambda r: get_part(url, parts, *r), ranges), 1):
            if k % 5 == 0:
                print(f"{k}/{len(ranges)} parts", flush=True)
    h = hashlib.md5() if sha.startswith("md5:") else hashlib.sha256()
    sha = sha.removeprefix("md5:")
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as out:
        for i, _, _ in ranges:
            b = (parts / f"{i:05d}").read_bytes()
            h.update(b)
            out.write(b)
    if h.hexdigest() != sha:
        raise SystemExit(f"SHA-256 mismatch: {h.hexdigest()}")
    tmp.rename(dest)
    for p in parts.iterdir():
        p.unlink()
    parts.rmdir()
    print("ok", dest, flush=True)


if __name__ == "__main__":
    main()
