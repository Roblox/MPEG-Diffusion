# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""MPEG-Diffusion video generation with the mixed-resolution Wan2.1 pipeline.

The run is all-240 until ``switch_step``; there the object head reads LayerNorm of block ``object_layer``'s output,
``object_region`` picks the high-res blocks, and the 480 track restarts from the upscaled clean 240 guess. The latent
mixer decodes. ``generate_video`` returns the video and the mask; ``save_outputs`` writes the video, a copy with the
high-res region outlined (``_with_mask.mp4``) and the mask (``_mask.pt``, [T_lat, H/32, W/32] bool).
"""

import os
import random
import time

import numpy as np
import torch
from diffsynth.utils.data import save_video

from ..hr_predictor.mask_postprocess import object_region
from ..wan.layout import state_from_mask
from ..wan.outline import outline_mask
from ..wan.prompts import DEFAULT_NEGATIVE_PROMPT

NAME = "mpeg_diffusion"


def seed_everything(seed: int):
    """Seed torch (CPU and every GPU), numpy and ``random``, and make cuDNN deterministic: what a seed means."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate_video(pipe, head, *, prompt, negative_prompt=None, height, width, num_frames, steps, cfg_scale, seed,
                   switch_step, object_alpha, object_layer):
    """One video: ``(video, mask)``. ``video``: [T, height, width, 3] uint8 numpy array. ``mask``: [T_lat, height / 32,
    width / 32] bool tensor, the high-res blocks the object head picked at ``switch_step``. ``pipe`` is a loaded
    ``wan.pipeline.MPEGPipeline`` with a mixer, ``head`` an ``ObjectHead`` on its device."""
    length, h, w = (num_frames - 1) // 4 + 1, height // 32, width // 32
    picked = {}

    def pick_state(feature):
        """``feature``: [1, T*h*w, C] output of ``dit.blocks[object_layer]``, positive pass, all-240 state."""
        picked["mask"] = torch.from_numpy(object_region(head(feature), alpha=object_alpha))
        return state_from_mask(picked["mask"], height, width, num_frames, pipe.device)

    all_240 = state_from_mask(torch.zeros(length, h, w, dtype=torch.bool), height, width, num_frames, pipe.device)
    print(f"[generate_video] {height}x{width}x{num_frames}, {steps} steps, object head from step {switch_step}")
    t0 = time.time()
    torch.manual_seed(seed)
    frames = pipe(
        prompt=prompt, negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT,
        height=height, width=width, num_frames=num_frames,
        cfg_scale=cfg_scale, num_inference_steps=steps,
        seed=seed, tiled=True,
        layout=all_240,
        switch_step=switch_step, pick_state=pick_state, feature_layer=object_layer,
    )
    print(f"[generate_video] gen done in {time.time() - t0:.1f}s")
    return np.stack([np.asarray(frame) for frame in frames]), picked["mask"]


def save_outputs(video, mask, output_dir, *, height, width, fps=15, quality=5):
    """Write ``mpeg_diffusion.mp4``, ``mpeg_diffusion_with_mask.mp4`` and ``mpeg_diffusion_mask.pt`` to
    ``output_dir``."""
    os.makedirs(output_dir, exist_ok=True)
    torch.save(mask, os.path.join(output_dir, f"{NAME}_mask.pt"))
    out_path = os.path.join(output_dir, f"{NAME}.mp4")
    save_video(video, out_path, fps=fps, quality=quality)
    print(f"[generate_video] saved -> {out_path}")
    mask_path = os.path.join(output_dir, f"{NAME}_with_mask.mp4")
    save_video(outline_mask(video, mask, height, width), mask_path, fps=fps, quality=quality)
    print(f"[generate_video] saved -> {mask_path}")
