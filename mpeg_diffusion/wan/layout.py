# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""The resolution layout of one video: which 32 px blocks are high-res, and how their tokens are packed.

A *block* is one 2x2 group of high-res tokens (16 px each) that has exactly one low-res token at the same place. A
mixed-resolution sequence holds the four high-res tokens of every high-res block and one low-res token for every other
block, block after block in row-major ``(t, i, j)`` order. Its length is
``L = 4 * n_high_res_blocks + n_low_res_blocks``.

Child order inside a block is fixed everywhere: top-left, top-right, bottom-left, bottom-right.

``state_from_mask`` turns a ``[T, H / 32, W / 32]`` block mask into a ``ResolutionLayout``; the DiT forward
(``dit.py``), the loss (``loss.py``) and the mixer (``mixer/latent_mixer.py``) read its fields.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F

VAE_FACTOR = 8  # latent pixels per video pixel


class ResolutionLayout(NamedTuple):
    """The per-token resolution layout of one sequence, for a video with ``T`` latent frames and a block grid
    ``[T, Hb, Wb]`` (``Hb = height / 32``)."""

    hr_grid_mask: torch.Tensor         # [1, 1, T, 2Hb, 2Wb] float32: 1 at high-res tokens of the high-res blocks
    lr_grid_mask: torch.Tensor         # [1, 1, T, Hb, Wb] float32: 1 for a high-res block, 0 for a low-res one
    packed_hr_positions: torch.Tensor  # [L] bool: slot i of the packed sequence holds a high-res token
    latent_pixel_mask: torch.Tensor    # [1, 1, T, height / 8, width / 8] float32: 1 at high-res latent pixels
    hr_block_major_index: torch.Tensor  # [4 * n_high_res_blocks] int64: row-major high-res token of each such slot


def _block_is_high_res(token_mask):
    """``[T * Hb * Wb]`` bool: a block is high-res when any of its four tokens is set. ``token_mask``:
    [1, 1, T, Hf, Wf]."""
    frames, rows, cols = token_mask.shape[2:]
    blocks = token_mask.reshape(frames, rows // 2, 2, cols // 2, 2).permute(0, 1, 3, 2, 4)
    return (blocks.reshape(-1, 4).sum(-1) != 0)


def pack_resolution_masks(token_mask):
    """The ``packed_hr_positions`` of a ``[1, 1, T, Hf, Wf]`` high-res token mask: walking the blocks in row-major
    order, a high-res block adds four ``True`` slots and a low-res block one ``False`` slot."""
    high_res = _block_is_high_res(token_mask)
    return torch.repeat_interleave(high_res, torch.where(high_res, 4, 1))


def block_children(blocks, rows, cols):
    """Row-major token indices of the four children of each block in ``blocks`` (flat block-grid indices
    ``(t * Hb + i) * Wb + j``) on a token grid of ``rows x cols`` per frame; the four children of a block in a row."""
    blocks_per_row, blocks_per_frame = cols // 2, (rows // 2) * (cols // 2)
    t, i, j = blocks // blocks_per_frame, blocks % blocks_per_frame // blocks_per_row, blocks % blocks_per_row
    top_left = (t * rows + 2 * i) * cols + 2 * j
    return torch.stack([top_left, top_left + 1, top_left + cols, top_left + cols + 1], dim=1).flatten()


def block_major_hr_index(token_mask):
    """The ``hr_block_major_index`` of a ``[1, 1, T, Hf, Wf]`` high-res token mask: the row-major index
    ``(t * Hf + y) * Wf + x`` of each high-res token, block after block, four children of a block in a row.

    ``x[:, index]`` gathers row-major tokens into the packed high-res slots; ``out[:, index] = tokens`` scatters back.
    """
    rows, cols = token_mask.shape[3:]
    return block_children(_block_is_high_res(token_mask).nonzero().squeeze(1), rows, cols)


def _layout_from_block_mask(block_mask, height, width):
    """``block_mask``: [1, 1, T, Hb, Wb] float32, 1 for a high-res block."""
    frames, rows, cols = block_mask.shape[2:]
    token_mask = F.interpolate(block_mask, size=(frames, 2 * rows, 2 * cols), mode="nearest")
    latent_mask = F.interpolate(token_mask, size=(frames, height // VAE_FACTOR, width // VAE_FACTOR), mode="nearest")
    packed = pack_resolution_masks(token_mask)
    order = block_major_hr_index(token_mask)

    high_res_tokens = token_mask.sum()
    length = high_res_tokens + (1 - block_mask).sum()
    assert int(packed.sum()) == int(high_res_tokens), "packed high-res slots differ from the high-res tokens"
    assert packed.numel() == int(length), "packed length differs from high-res tokens + low-res blocks"
    assert int(latent_mask.sum() + (1 - token_mask).sum()) == 4 * int(length), "latent mask does not cover the video"
    assert order.numel() == int(packed.sum()), "token order differs from the packed high-res slots"
    return ResolutionLayout(token_mask, block_mask, packed, latent_mask, order)


def state_from_mask(mask, height, width, num_frames, device):
    """The layout of a ``[T, height / 32, width / 32]`` mask (``T = (num_frames - 1) // 4 + 1``) whose non-zero
    entries are the high-res blocks."""
    mask = torch.as_tensor(mask)
    expected = ((num_frames - 1) // 4 + 1, height // 32, width // 32)
    if tuple(mask.shape) != expected:
        raise ValueError(f"expected mask of shape {expected}, got {tuple(mask.shape)}")
    block_mask = (mask != 0).to(device=device, dtype=torch.float32)[None, None]
    return _layout_from_block_mask(block_mask, height, width)
