"""Minimal LoRA for nn.Linear (no extra dependency).

y = W x + b + (alpha / r) * B A x, with A (r x in) Kaiming-initialised and B (out x r) zero, so
training starts from the downloaded model exactly. merge_all() folds B A into W and puts the
plain nn.Linear back, so a merged model has the original state-dict layout.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        self.base.weight += (self.B @ self.A) * self.scale
        return self.base


def apply(root: nn.Module, select, r: int = 8, alpha: float = 16.0, dropout: float = 0.0) -> list[nn.Parameter]:
    """Wrap every nn.Linear whose qualified name satisfies select(name). Returns the LoRA params."""
    targets = [(n, m) for n, m in root.named_modules() if isinstance(m, nn.Linear) and select(n)]
    params: list[nn.Parameter] = []
    for name, lin in targets:
        parent = root.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root
        child = name.rsplit(".", 1)[-1]
        w = LoRALinear(lin, r, alpha, dropout)
        setattr(parent, child, w)
        params += [w.A, w.B]
    return params


def merge_all(root: nn.Module) -> int:
    n = 0
    for name, m in list(root.named_modules()):
        if isinstance(m, LoRALinear):
            parent = root.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root
            setattr(parent, name.rsplit(".", 1)[-1], m.merged())
            n += 1
    return n
