# Copyright 2026 Roblox Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""The Wan DiT on a mixed-resolution token sequence.

``convert_dit`` gives every block's self-attention the K/V maps that join the two resolutions (``kv_maps.py``) and a
forward that reads either a plain RoPE table (one resolution) or a ``MixedRope`` (two). ``model_fn_mpeg`` is the
forward of the whole DiT: with a ``ResolutionLayout`` it takes a high-res latent and a low-res latent, packs the
tokens of both into one sequence (``layout.py``), runs the blocks, and returns one prediction per track; without a
layout it is plain Wan2.1 on the high-res latent.

State-dict names are those of the DiffSynth DiT plus ``blocks.N.self_attn.kv_maps.*`` and ``res_embedding.weight``.
"""

import types
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.utils.checkpoint
from diffsynth.models.wan_video_dit import rope_apply, sinusoidal_embedding_1d
from einops import rearrange

from ..kv_maps import KVMaps
from .layout import block_children


class MixedRope(NamedTuple):
    """Index and RoPE tables of one ``ResolutionLayout``: built once per mask, used by every block of every step.

    Packed positions: ``hr_pos`` / ``lr_pos`` are the slots of the high-res / low-res tokens, ``order`` restores
    packed order after the two attentions. ``hr_index`` is the row-major high-res token of each high-res slot,
    ``lr_tokens`` the block of each low-res slot. ``*_query`` is the phase of each query token, ``*_view`` the phase of
    each row of the key view (high-res view: own tokens, then the up-mapped low-res tokens; low-res view: own tokens,
    then the down-mapped high-res blocks).
    """

    hr_pos: torch.Tensor
    lr_pos: torch.Tensor
    hr_index: torch.Tensor
    lr_tokens: torch.Tensor
    hr_query: torch.Tensor
    lr_query: torch.Tensor
    hr_view: torch.Tensor
    lr_view: torch.Tensor
    order: torch.Tensor


def grid_freqs(freqs, f, h, w):
    """``[f * h * w, 1, head_dim / 2]`` RoPE phases of an ``f x h x w`` token grid from the DiT's three axis tables
    ``freqs`` (frame, height, width), tokens in row-major order."""
    return torch.cat([
        freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1)


def build_mixed_rope(freqs, layout, grid, device):
    """The ``MixedRope`` of ``layout`` for a high-res token grid ``grid = (f, h, w)``."""
    f, h, w = grid
    full = grid_freqs(freqs, f, h, w).to(device)
    low = grid_freqs(freqs, f, h // 2, w // 2).to(device)
    high_res_block = layout.lr_grid_mask.flatten().bool().to(device)
    packed = layout.packed_hr_positions.to(device)
    hr_index = layout.hr_block_major_index.to(device)
    lr_tokens, hr_blocks = (~high_res_block).nonzero().squeeze(1), high_res_block.nonzero().squeeze(1)
    hr_pos, lr_pos = packed.nonzero().squeeze(1), (~packed).nonzero().squeeze(1)
    return MixedRope(
        hr_pos=hr_pos, lr_pos=lr_pos, hr_index=hr_index, lr_tokens=lr_tokens,
        hr_query=full[hr_index], lr_query=low[lr_tokens],
        hr_view=torch.cat([full[hr_index], full[block_children(lr_tokens, h, w)]]),
        lr_view=torch.cat([low[lr_tokens], low[hr_blocks]]),
        order=torch.cat([hr_pos, lr_pos]).argsort(),
    )


def mixed_rope_for(dit, layout, latents, device=None):
    """``build_mixed_rope`` for the high-res latent ``latents`` [B, C, T, H, W] (a 2x2-patch token grid)."""
    grid = (latents.shape[2], latents.shape[3] // 2, latents.shape[4] // 2)
    return build_mixed_rope(dit.freqs, layout, grid, latents.device if device is None else device)


def attention_forward(self, x, freqs):
    """``SelfAttention.forward`` of one block, bound to its ``self_attn`` by ``convert_dit``.

    ``freqs`` is a RoPE table (one resolution: plain Wan attention) or a ``MixedRope``. With a ``MixedRope``, ``x`` is
    the packed sequence; high-res queries attend to the high-res keys plus the up-mapped low-res keys, low-res queries
    to the low-res keys plus the down-mapped high-res keys. RoPE rotates the keys after the maps, never before; values
    are never rotated.
    """
    q = self.norm_q(self.q(x))
    k = self.norm_k(self.k(x))
    v = self.v(x)
    heads = self.num_heads
    if not isinstance(freqs, MixedRope):
        return self.o(self.attn(rope_apply(q, freqs, heads), rope_apply(k, freqs, heads), v))

    if len(freqs.hr_pos):
        k_hr_view, v_hr_view, k_lr_view, v_lr_view = self.kv_maps.views(k, v, freqs.hr_pos, freqs.lr_pos)
    else:  # all low-res: plain Wan on the low-res grid, no maps
        k_lr_view, v_lr_view = k[:, freqs.lr_pos], v[:, freqs.lr_pos]
    outputs = []
    if len(freqs.hr_pos):
        q_hr = rope_apply(q[:, freqs.hr_pos], freqs.hr_query, heads)
        outputs.append(self.attn(q_hr, rope_apply(k_hr_view, freqs.hr_view, heads), v_hr_view))
    if len(freqs.lr_pos):
        q_lr = rope_apply(q[:, freqs.lr_pos], freqs.lr_query, heads)
        outputs.append(self.attn(q_lr, rope_apply(k_lr_view, freqs.lr_view, heads), v_lr_view))
    return self.o(torch.cat(outputs, dim=1)[:, freqs.order])


def convert_dit(dit, kv_maps=True, kv_map_type="linear", kv_map_rank=None):
    """Bind ``attention_forward`` to every block and, with ``kv_maps``, give each ``self_attn`` a ``KVMaps``.

    The maps are built on the CPU in fp32 (their constructors draw from the global CPU generator, block after block)
    and moved to the dtype and device of the DiT. Returns the number of blocks.
    """
    anchor = next(dit.parameters())
    for block in dit.blocks:
        attention = block.self_attn
        if kv_maps:
            attention.kv_maps = KVMaps(attention.dim, kv_map_type, kv_map_rank).to(device=anchor.device,
                                                                                    dtype=anchor.dtype)
        attention.forward = types.MethodType(attention_forward, attention)
    dit.kv_maps_enabled = kv_maps
    return len(dit.blocks)


def add_res_embedding(dit):
    """``dit.res_embedding``: a zero-initialised fp32 ``[2, dim]`` table, row 0 for high-res tokens and row 1 for
    low-res tokens. Built without random init, so it draws no random numbers."""
    # NOTE: inference reads the checkpoint's embedding (and K/V maps) as bf16, so their values are bf16-rounded there.
    device = next(dit.parameters()).device
    dit.res_embedding = nn.Embedding(2, dit.dim, _weight=torch.zeros(2, dit.dim, device=device))


def _run_blocks(dit, x, context, t_mod, freqs, checkpoint, offload):
    for block in dit.blocks:
        if offload:
            with torch.autograd.graph.save_on_cpu():
                x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
        elif checkpoint:
            x = torch.utils.checkpoint.checkpoint(block, x, context, t_mod, freqs, use_reentrant=False)
        else:
            x = block(x, context, t_mod, freqs)
    return x


def _tokens(dit, latents):
    """Patch-embed ``latents`` and flatten to ``[B, f * h * w, dim]``; also the token grid ``(f, h, w)``."""
    x = dit.patchify(latents)
    f, h, w = x.shape[2:]
    return rearrange(x, "b c f h w -> b (f h w) c").contiguous(), (f, h, w)


def model_fn_mpeg(dit, latents=None, timestep=None, context=None, latents_lr=None, layout=None, rope=None,
                  use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False, **ignored):
    """The DiT forward on ``latents`` [1, 16, T, H/8, W/8] (and ``latents_lr`` [1, 16, T, H/16, W/16] with a
    ``layout``), at ``timestep`` [1] (the pipeline dtype) with the T5 ``context``.

    Returns ``(pred_fine, pred_coarse)``. With a layout, each track's prediction is zero in the blocks that belong to
    the other track. Without one, ``pred_coarse`` is None. ``rope``: the layout's ``MixedRope`` when the caller has
    built it (once per mask); it is built here otherwise. Other keyword arguments are ignored, so the plain pipeline
    inputs can be passed through.
    """
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    context = dit.text_embedding(context)

    x, grid = _tokens(dit, latents)
    embedding = getattr(dit, "res_embedding", None)
    if layout is None:
        freqs = grid_freqs(dit.freqs, *grid).to(x.device)
        if embedding is not None:
            x = x + embedding.weight[0].to(x.dtype)
    else:
        assert dit.kv_maps_enabled, "a resolution layout needs a DiT converted with K/V maps"
        x_lr, _ = _tokens(dit, latents_lr)
        freqs = mixed_rope_for(dit, layout, latents) if rope is None else rope
        x_packed = torch.zeros(x.shape[0], len(freqs.order), x.shape[-1], dtype=x.dtype, device=x.device)
        x_packed[:, freqs.hr_pos] = x[:, freqs.hr_index]
        x_packed[:, freqs.lr_pos] = x_lr[:, freqs.lr_tokens]
        x = x_packed
        if embedding is not None:  # row 0 for high-res slots, row 1 for low-res slots
            slot_is_low_res = torch.ones(len(freqs.order), dtype=torch.long, device=x.device)
            slot_is_low_res[freqs.hr_pos] = 0
            x = x + embedding(slot_is_low_res).to(x.dtype)

    x = _run_blocks(dit, x, context, t_mod, freqs, use_gradient_checkpointing, use_gradient_checkpointing_offload)
    x = dit.head(x, t)

    f, h, w = grid
    if layout is None:
        return dit.unpatchify(x, (f, h, w)), None
    x_fine = torch.zeros(x.shape[0], f * h * w, x.shape[-1], dtype=x.dtype, device=x.device)
    x_coarse = torch.zeros(x.shape[0], f * (h // 2) * (w // 2), x.shape[-1], dtype=x.dtype, device=x.device)
    x_fine[:, freqs.hr_index] = x[:, freqs.hr_pos]
    x_coarse[:, freqs.lr_tokens] = x[:, freqs.lr_pos]
    return dit.unpatchify(x_fine, (f, h, w)), dit.unpatchify(x_coarse, (f, h // 2, w // 2))
