# learn a per-view colour correction that absorbs colour shifts between views
import json
import os
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file
import torch.nn as nn


class ViewColorCorrection(nn.Module):

    def __init__(self, view_names, mode: str = "affine", lr: float = 1e-3, device: str = "cuda"):
        super().__init__()
        assert mode in ("affine", "gain"), f"unknown mode {mode!r}"
        self.mode = mode
        self.index = {name: i for i, name in enumerate(view_names)}
        n = len(self.index)
        shape = (n, 3, 3) if mode == "affine" else (n, 3)
        self.delta = nn.Parameter(torch.zeros(shape, device=device))   # deviation from identity
        self.bias = nn.Parameter(torch.zeros((n, 3), device=device))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, image: torch.Tensor, name: str) -> torch.Tensor:
        """image: (3, H, W) -> corrected (3, H, W)."""
        i = self.index.get(name)
        if i is None:
            return image
        b = self.bias[i][:, None, None]
        if self.mode == "affine":
            A = torch.eye(3, device=image.device) + self.delta[i]
            return torch.einsum("cd,dhw->chw", A, image) + b
        return image * torch.exp(self.delta[i])[:, None, None] + b

    def regularization(self, name: str) -> torch.Tensor:
        i = self.index.get(name)
        if i is None:
            return torch.zeros((), device=self.bias.device)
        return self.delta[i].pow(2).mean() + self.bias[i].pow(2).mean()