"""DF Arena 500M V1, loaded from the reviewed local code (no remote code execution).

Same module and attribute names as the authors' backbone.py, so their state dict loads as is.
Three changes from the authors' forward (report, section 4):
  1. batched: ssl_model(x) on (B, T), not ssl_model(x.unsqueeze(0)), which only works at B=1
  2. the wav2vec2 positional conv's weight norm is folded into a plain weight (MPS has no
     _weight_norm_interface kernel); call fold_weight_norm() after loading, on CPU
  3. set_train_mode() keeps every BatchNorm in eval mode while the rest trains

Labels: logit index 1 = bona fide, 0 = spoof. score = softmax[:, 1] = P(bona fide).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

from src.vendor.dfarena_conformer import FinalConformer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models/DF_Arena_500M_V_1"
XLSR_CONFIG = ROOT / "models/xlsr300m_config.json"


def _xlsr_config() -> Wav2Vec2Config:
    if not XLSR_CONFIG.exists():  # the authors' code reads it from the hub each time; keep one copy
        from huggingface_hub import hf_hub_download

        p = hf_hub_download("facebook/wav2vec2-xls-r-300m", "config.json")
        XLSR_CONFIG.write_text(Path(p).read_text())
    return Wav2Vec2Config.from_json_file(str(XLSR_CONFIG))


class DFArena500M(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ssl_model = Wav2Vec2Model(_xlsr_config())
        self.ssl_model.config.output_hidden_states = True
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.fc0 = nn.Linear(1024, 1)
        self.sig = nn.Sigmoid()
        self.conformer = FinalConformer(emb_size=1024, heads=4, ffmult=4, exp_fac=2, kernel_size=31, n_encoders=4)
        self.attn_scores = nn.Linear(1024, 1, bias=False)

    # --- identical maths to the authors' get_attenF1Dpooling / get_attenF1D ---
    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn_scores(x), dim=1)  # (B, T, 1)
        return torch.sum(w * x, dim=1, keepdim=True)  # (B, 1, D)

    def gated_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T) waveform -> (B, frames, 1024): the gated sum of the 25 XLS-R hidden states."""
        hs = self.ssl_model(x, output_hidden_states=True).hidden_states  # 25 x (B, frames, D)
        pooled = torch.cat([self._pool(h) for h in hs], dim=1)  # (B, 25, D)
        full = torch.stack(hs, dim=1)  # (B, 25, frames, D)
        g = self.sig(self.fc0(pooled))  # (B, 25, 1)
        g = g.view(g.shape[0], g.shape[1], g.shape[2], -1)  # (B, 25, 1, 1)
        return torch.sum(full * g, dim=1)  # (B, frames, D)

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, frames, 1024) gated features -> (B, 2) logits (BatchNorm + SELU + Conformer)."""
        f = self.first_bn(feats.unsqueeze(1))
        f = self.selu(f)
        out, _ = self.conformer(f.squeeze(1))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.gated_features(x))

    def fold_weight_norm(self) -> None:
        conv = self.ssl_model.encoder.pos_conv_embed.conv
        if hasattr(conv, "parametrizations") and "weight" in conv.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(conv, "weight", leave_parametrized=True)
        elif hasattr(conv, "weight_g"):
            torch.nn.utils.remove_weight_norm(conv)

    def set_train_mode(self) -> None:
        """Train mode for fine-tuning: gradients flow, but every module keeps its eval behaviour.
        - XLS-R in eval mode: no SpecAugment masking (the standard SSL anti-spoofing recipe calls
          XLS-R with mask=False), no layerdrop, no dropout. Measured on 12 clips: eval loss 0.056,
          but 3.5 with only XLS-R's 0.1 hidden dropout on, so the model was trained without it.
          (Fused attention on MPS also has no dropout.)
        - BatchNorm in eval mode, so small batches don't overwrite its running statistics.
        - The Conformer's dropouts are 0 as built, so its train mode changes nothing else.
        """
        self.train()
        self.ssl_model.eval()
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def _map_pos_conv_keys(sd: dict, model: DFArena500M) -> dict:
    """Map weight-norm key names between the old (weight_g/v) and new (parametrizations) styles."""
    want = set(model.state_dict().keys())
    pre = "ssl_model.encoder.pos_conv_embed.conv."
    pairs = [("weight_g", "parametrizations.weight.original0"), ("weight_v", "parametrizations.weight.original1")]
    out = dict(sd)
    for old, new in pairs:
        if pre + old in out and pre + new in want:
            out[pre + new] = out.pop(pre + old)
        elif pre + new in out and pre + old in want:
            out[pre + old] = out.pop(pre + new)
    return out


def load(device: str = "cpu", weights: Path | None = None) -> DFArena500M:
    model = DFArena500M()
    sd = torch.load(weights or MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    sd = {k.removeprefix("backbone."): v for k, v in sd.items()}
    if "ssl_model.encoder.pos_conv_embed.conv.weight" in sd:  # our own checkpoints: already folded
        model.fold_weight_norm()
    sd = _map_pos_conv_keys(sd, model)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # positional_emb is a fixed sinusoid; it may or may not be in the checkpoint
    missing = [k for k in missing if not k.endswith("positional_emb")]
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")
    model.fold_weight_norm()
    model.eval()
    return model.to(device)


@torch.no_grad()
def score(model: DFArena500M, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (logits, P(bona fide))."""
    logits = model(x)
    return logits, torch.softmax(logits.float(), dim=-1)[:, 1]
