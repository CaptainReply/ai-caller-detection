"""Check: does DF Arena 500M run on MPS, and does it agree with CPU?

1. Load from the reviewed local code (weights_only), fold weight norm.
2. Score 20 clips on CPU and on MPS; compare logits (max abs diff; fall back to CPU if > 1e-3).
3. Batched vs one-at-a-time on CPU (checks the batching fix changes nothing).
4. Time inference (batch 16) and one training step (batch 12, top layers + back-end) on MPS.
Writes results/tables/mps_check.txt.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src import dfarena
from src.audio import fix_length, load16k

ROOT = Path(__file__).resolve().parents[1]

lines: list[str] = []


def log(s: str) -> None:
    print(s, flush=True)
    lines.append(s)


def clips(n: int = 20) -> torch.Tensor:
    vox = ROOT / "data/raw/voxenes"
    files = sorted((vox / "bonafide/english").glob("*.flac"))[:10]
    files += sorted((vox / "tts/original/qwen3_tts/english").rglob("*.wav"))[:10]
    files += sorted((vox / "tts/original/qwen3_tts/english").rglob("*.flac"))[: max(0, n - len(files))]
    files = files[:n]
    log(f"clips: {len(files)} ({sum('bonafide' in str(f) for f in files)} real)")
    return torch.from_numpy(np.stack([fix_length(load16k(str(f))) for f in files]))


def main() -> None:
    torch.manual_seed(0)
    x = clips()
    t0 = time.time()
    cpu = dfarena.load("cpu")
    log(f"load: {time.time() - t0:.1f} s; params {sum(p.numel() for p in cpu.parameters()) / 1e6:.1f} M")
    t0 = time.time()
    lc, sc = dfarena.score(cpu, x)
    log(f"cpu batch-20 forward: {time.time() - t0:.1f} s")
    one = torch.cat([dfarena.score(cpu, x[i : i + 1])[0] for i in range(4)])
    log(f"batched vs single (cpu, 4 clips) max |dlogit|: {(one - lc[:4]).abs().max().item():.2e}")
    log("cpu P(bona fide): " + " ".join(f"{v:.3f}" for v in sc.tolist()))

    mps = dfarena.load("mps")
    lm, sm = dfarena.score(mps, x.to("mps"))
    torch.mps.synchronize()
    d = (lm.cpu() - lc).abs().max().item()
    log(f"mps vs cpu max |dlogit|: {d:.2e}  -> {'OK, use MPS' if d < 1e-3 else 'DISAGREE'}")

    xb = x[:16].to("mps")
    dfarena.score(mps, xb)
    torch.mps.synchronize()
    t0 = time.time()
    for _ in range(3):
        dfarena.score(mps, xb)
    torch.mps.synchronize()
    log(f"mps inference: {(time.time() - t0) / 3:.2f} s per batch of 16")

    # one training step: freeze CNN + lower 16 transformer layers
    m = mps
    for p in m.parameters():
        p.requires_grad = False
    for layer in m.ssl_model.encoder.layers[16:]:
        for p in layer.parameters():
            p.requires_grad = True
    for mod in (m.ssl_model.encoder.layer_norm, m.fc0, m.attn_scores, m.first_bn, m.conformer):
        for p in mod.parameters():
            p.requires_grad = True
    m.conformer.positional_emb.requires_grad = False
    m.set_train_mode()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)
    xt = x[:12].to("mps")
    yt = torch.tensor([1] * 6 + [0] * 6, device="mps")
    for k in range(3):
        torch.mps.synchronize()
        t0 = time.time()
        loss = torch.nn.functional.cross_entropy(m(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        torch.mps.synchronize()
        log(f"train step {k}: {time.time() - t0:.2f} s, loss {loss.item():.3f}, "
            f"mps mem {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")
    (ROOT / "results/tables/mps_check.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
