# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""The mask heads.

``ObjectHead``: the object head's raw scores on LayerNorm (no affine) of a DiT block's output, for inference's
``--mask``; ``mask_postprocess.object_region`` makes the mask.

``LatentHead``: the for_training head on a clean latent, for DiT training's masks.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def topk_mask(scores, budget):
    """[T, h, w] -> [T, h, w] bool, each frame's top ``budget`` blocks."""
    flat = scores.flatten(1)
    return torch.zeros_like(flat, dtype=torch.bool).scatter_(1, flat.topk(budget).indices, True).view_as(scores)


class ObjectHead(nn.Module):
    """Object head (``path``, a ``Linear(dim, 1)`` .safetensors; dim is the DiT's width, 1536 on 1.3B and 5120 on
    14B) -> [T, h, w] raw scores over ``grid``, read on LayerNorm without affine (eps 1e-6) of a DiT block's
    output."""

    def __init__(self, path, grid):
        super().__init__()
        weights = load_file(path)
        self.feature_dim = weights["weight"].shape[1]
        self.linear = nn.Linear(self.feature_dim, 1)
        self.linear.load_state_dict(weights)
        self.requires_grad_(False)
        self.grid = tuple(grid)

    @torch.no_grad()
    def forward(self, feature):
        """[1, T*h*w, dim] block output, tokens row-major over (T, h, w) -> [T, h, w] fp32 scores."""
        assert feature.shape == (1, math.prod(self.grid), self.feature_dim), feature.shape
        return self.linear(F.layer_norm(feature[0].float(), (self.feature_dim,), eps=1e-6)).view(self.grid)


class LatentHead(nn.Module):
    """Latent head (``path``, a ``Linear(16 p^2, 1)`` .safetensors from hr_predictor/train.py --mode
    for_training: p = 4 on the clean 480 latent; p = 2 on the clean 240 latent) -> [T, h, w] bool
    high-res mask, each latent frame's top ``high_res_ratio`` of blocks. DiT training's mask: it reads a
    clean latent, which DiT training has and inference does not."""

    def __init__(self, path, high_res_ratio=0.25):
        super().__init__()
        weights = load_file(path)
        self.linear = nn.Linear(weights["weight"].shape[1], 1)
        self.linear.load_state_dict(weights)
        self.p = math.isqrt(self.linear.in_features // 16)  # 4: a 480-latent head, 2: a 240-latent head
        self.requires_grad_(False)
        self.high_res_ratio = high_res_ratio

    @torch.no_grad()
    def forward(self, z):
        """[16, T, p*h, p*w] clean latent -> [T, h, w] bool mask; block (t, i, j) reads
        z[:, t, p*i:p*i+p, p*j:p*j+p]."""
        c, t, h, w, p = z.shape[0], z.shape[1], z.shape[2] // self.p, z.shape[3] // self.p, self.p
        tokens = z.to(self.linear.weight.dtype).view(c, t, h, p, w, p).permute(1, 2, 4, 0, 3, 5)
        scores = self.linear(tokens.reshape(t * h * w, c * p * p)).view(t, h, w)
        return topk_mask(scores, round(self.high_res_ratio * h * w))
