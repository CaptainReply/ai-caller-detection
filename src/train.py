"""Fine-tune DF Arena 500M at 8 kHz (report, section 4).

usage: python -m src.train NAME [--method partial|lora] [--gens breeze,openvoice_v2] [--select dev|voxcpm]
                     [--freeze 16] [--lora-rank 8] [--lora-from 0] [--epochs 5] [--batch 12]
                     [--lr-backbone 1e-5] [--lr-head 1e-4] [--lr-lora 2e-4] [--device mps]

--method partial (the plan as written): freeze the XLS-R CNN, feature projection, positional conv
    and transformer layers below --freeze; fully train the layers above, the final layer norm, the
    layer gates, the BatchNorm affine and the Conformer.
--method lora: everything frozen; rank-r adapters on XLS-R attention (q,k,v,out) and FFN linears
    of layers >= --lora-from, and on every Conformer linear except the output layer; fully train
    only the small parts (layer gates, BatchNorm affine, Conformer class token and output layer).
    The best epoch is saved with the adapters merged, so the checkpoint loads like the original.
--select dev: keep the epoch with the lowest EER on the dev split (same generators as training,
    held-out speakers). --select voxcpm: dev real clips vs VoxENES VoxCPM 1.5 (a generator not
    used in fine-tuning), so the choice favours generalisation; VoxCPM is then not a test result.

Common: 8 kHz version only; BatchNorm running statistics fixed (eval mode); balanced batches (half
real, half fake), cross-entropy; each training clip tiled and cut at a random offset (a circular
shift); dev/selection clips use the model's own deterministic padding; stop after --patience
epochs without improvement; seed 42.
Writes models/finetuned/NAME.pt and results/tables/train_NAME.csv.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src import dfarena, lora
from src.audio import MODEL_LEN, fix_length
from src.metrics import eer

ROOT = Path(__file__).resolve().parents[1]

P8 = ROOT / "data/processed/8k"
XLSR_LORA = ("attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj",
             "feed_forward.intermediate_dense", "feed_forward.output_dense")


def random_window(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = np.tile(x, MODEL_LEN // len(x) + 2)
    off = int(rng.integers(0, len(x)))
    return t[off : off + MODEL_LEN]


def setup_partial(m: dfarena.DFArena500M, a) -> list[dict]:
    for p in m.parameters():
        p.requires_grad = False
    backbone, head = [], []
    for layer in m.ssl_model.encoder.layers[a.freeze:]:
        backbone += list(layer.parameters())
    backbone += list(m.ssl_model.encoder.layer_norm.parameters())
    for mod in (m.fc0, m.attn_scores, m.first_bn, m.conformer):
        head += [p for n, p in mod.named_parameters() if not n.endswith("positional_emb")]
    for p in backbone + head:
        p.requires_grad = True
    return [{"params": backbone, "lr": a.lr_backbone}, {"params": head, "lr": a.lr_head}]


def setup_lora(m: dfarena.DFArena500M, a) -> list[dict]:
    for p in m.parameters():
        p.requires_grad = False

    def xlsr_sel(name: str) -> bool:
        parts = name.split(".")
        return name.endswith(XLSR_LORA) and int(parts[1]) >= a.lora_from  # "layers.<k>.attention..."

    lp = lora.apply(m.ssl_model.encoder.layers, lambda n: xlsr_sel("layers." + n), r=a.lora_rank, alpha=2 * a.lora_rank)
    lp += lora.apply(m.conformer.encoder_blocks, lambda n: True, r=a.lora_rank, alpha=2 * a.lora_rank)
    small = list(m.fc0.parameters()) + list(m.attn_scores.parameters()) + list(m.first_bn.parameters())
    small += [m.conformer.class_token] + list(m.conformer.fc5.parameters())
    for p in lp + small:
        p.requires_grad = True
    return [{"params": lp, "lr": a.lr_lora}, {"params": small, "lr": a.lr_head}]


def merged_state(m) -> dict:
    c = copy.deepcopy(m).to("cpu")
    lora.merge_all(c)
    return {k: v.detach().clone() for k, v in c.state_dict().items()}


@torch.no_grad()
def eval_eer(m, df: pd.DataFrame, device: str, batch: int = 16) -> float:
    m.eval()
    scores = []
    ids = df.id.tolist()
    for k in range(0, len(ids), batch):
        x = torch.from_numpy(np.stack([fix_length(np.load(P8 / f"{i}.npy")) for i in ids[k : k + batch]])).to(device)
        scores.append(dfarena.score(m, x)[1].cpu().numpy())
    s = np.concatenate(scores)
    lab = df.label.to_numpy()
    return eer(s[lab == 1], s[lab == 0])[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--method", choices=["partial", "lora"], default="lora")
    ap.add_argument("--gens", default="breeze,openvoice_v2")
    ap.add_argument("--select", choices=["dev", "voxcpm", "voxcpm+vibevoice"], default="voxcpm")
    ap.add_argument("--freeze", type=int, default=16)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-from", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-minutes", type=float, default=30.0, help="per-epoch cap")
    ap.add_argument("--patience", type=int, default=2)
    a = ap.parse_args()

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    gens = a.gens.split(",")
    tv = pd.read_csv(ROOT / "data/manifests/trainval.csv")
    tv = tv[(tv.label == 1) | tv.generator.isin(gens)]
    tr, dev = tv[tv.split == "train"], tv[tv.split == "dev"]
    evals = {"dev": dev}
    test = pd.read_csv(ROOT / "data/manifests/test.csv") if (ROOT / "data/manifests/test.csv").exists() else None
    if test is not None and (test.generator == "voxcpm").any():
        evals["voxcpm"] = pd.concat([dev[dev.label == 1], test[test.generator == "voxcpm"]])
        evals["voxcpm+vibevoice"] = pd.concat([dev[dev.label == 1], test[test.generator.isin(["voxcpm", "vibevoice"])]])
    if a.select not in evals:
        raise SystemExit(f"--select {a.select}: no data for it")
    real_ids = tr[tr.label == 1].id.to_numpy()
    fake_ids = tr[tr.label == 0].id.to_numpy()
    print(f"train real {len(real_ids)} fake {len(fake_ids)} ({tr[tr.label == 0].generator.value_counts().to_dict()}); "
          f"eval sets {[(k, len(v)) for k, v in evals.items()]}; select by {a.select}", flush=True)
    cache = {i: np.load(P8 / f"{i}.npy") for i in tr.id}

    m = dfarena.load(a.device)
    groups = (setup_lora if a.method == "lora" else setup_partial)(m, a)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    trainable = [p for g in groups for p in g["params"]]
    print(f"{a.method}: trainable params {sum(p.numel() for p in trainable) / 1e6:.2f} M", flush=True)

    row = {f"eer_{k}": eval_eer(m, v, a.device) for k, v in evals.items()}
    log = [dict(epoch=0, train_loss=np.nan, minutes=0.0, steps=0, **row)]
    print("epoch 0 (as downloaded):", {k: round(v, 4) for k, v in row.items()}, flush=True)
    best, best_epoch, bad = row[f"eer_{a.select}"], 0, 0
    half = a.batch // 2
    steps_per_epoch = max(len(real_ids), len(fake_ids)) // half
    out = ROOT / "models/finetuned"
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(1, a.epochs + 1):
        m.set_train_mode()
        rp, fp = rng.permutation(real_ids), rng.permutation(fake_ids)
        t0, losses = time.time(), []
        for s in range(steps_per_epoch):
            r = [rp[(s * half + j) % len(rp)] for j in range(half)]
            f = [fp[(s * half + j) % len(fp)] for j in range(half)]
            x = torch.from_numpy(np.stack([random_window(cache[i], rng) for i in r + f])).to(a.device)
            y = torch.tensor([1] * half + [0] * half, device=a.device)
            loss = F.cross_entropy(m(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            losses.append(loss.item())
            if (s + 1) % 25 == 0:
                print(f"  ep {ep} step {s + 1}/{steps_per_epoch} loss {np.mean(losses[-25:]):.4f} "
                      f"{(time.time() - t0) / (s + 1):.2f} s/step", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                print(f"  epoch capped at {a.max_minutes} min after {s + 1} steps", flush=True)
                break
        row = {f"eer_{k}": eval_eer(m, v, a.device) for k, v in evals.items()}
        mins = (time.time() - t0) / 60
        log.append(dict(epoch=ep, train_loss=float(np.mean(losses)), minutes=mins, steps=len(losses), **row))
        print(f"epoch {ep}: loss {np.mean(losses):.4f}", {k: round(v, 4) for k, v in row.items()}, f"({mins:.1f} min)", flush=True)
        pd.DataFrame(log).to_csv(ROOT / f"results/tables/train_{a.name}.csv", index=False)
        if row[f"eer_{a.select}"] < best:
            best, best_epoch, bad = row[f"eer_{a.select}"], ep, 0
            torch.save(merged_state(m), out / f"{a.name}.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("no improvement for", bad, "epochs: stop", flush=True)
                break
    print(f"best epoch {best_epoch}, {a.select} EER {best:.4f}", flush=True)
    if best_epoch == 0:
        print("fine-tuning never beat the downloaded model on the selection set; no checkpoint saved", flush=True)


if __name__ == "__main__":
    main()
