# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""The flow-matching training loss of the two-track DiT, on one clip.

It follows DiffSynth's ``FlowMatchSFTLoss`` with two tracks (a high-res and a low-res latent) and a resolution layout
that the head's mask gives: each track is scored only where it runs, as a mean over its region.
"""

import torch

from .layout import state_from_mask
from .pipeline import pool_noise


def region_mean_square(prediction, target, mask):
    """Sum of the squared error over ``mask`` divided by the number of mask cells, counted once for all channels.

    The error and the numerator are fp32. The denominator is a bf16 sum, so it is rounded to 8 mantissa bits (for
    example a mask of 87360 ones sums to 87552), and at least 1.
    """
    error = (prediction.float() - target.float()) ** 2
    return (error * mask).sum() / mask.sum().clamp_min(1)


def flow_match_loss(pipe, head, input_latents, input_latents_lr, context, height, width, num_frames,
                    max_timestep_boundary=1.0, min_timestep_boundary=0.0, use_gradient_checkpointing=False,
                    use_gradient_checkpointing_offload=False):
    """The loss of one clip, a 0-dim fp32 tensor on the pipeline device.

    ``input_latents`` / ``input_latents_lr``: the clean latents of the two tracks (``HighLowResEncodeUnit``);
    ``context``: the prompt encoding; ``head``: the ``LatentHead`` that picks the high-res blocks from a clean latent.
    The pipeline's scheduler must be in training mode. Random numbers: the timestep from the global CPU generator, the
    noise from the global CUDA generator, drawn directly in bf16.
    """
    scheduler = pipe.scheduler
    steps = len(scheduler.timesteps)
    timestep_id = torch.randint(int(min_timestep_boundary * steps), int(max_timestep_boundary * steps), (1,))
    # NOTE: the timestep is rounded to bf16 before use; the lookups below then find the nearest scheduled timestep.
    timestep = scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(input_latents)
    noise_lr = pool_noise(noise)
    latents = scheduler.add_noise(input_latents, noise, timestep)
    latents_lr = scheduler.add_noise(input_latents_lr, noise_lr, timestep)
    target = noise - input_latents
    target_lr = noise_lr - input_latents_lr

    mask = head(input_latents[0] if head.p == 4 else input_latents_lr[0])
    layout = state_from_mask(mask, height, width, num_frames, pipe.device)

    prediction, prediction_lr = pipe.model_fn(
        dit=pipe.dit, latents=latents, latents_lr=latents_lr, layout=layout, timestep=timestep, context=context,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload)

    high_res = layout.latent_pixel_mask.to(prediction.dtype)
    low_res = 1 - layout.hr_grid_mask.to(prediction_lr.dtype)
    loss = region_mean_square(prediction, target, high_res) + region_mean_square(prediction_lr, target_lr, low_res)
    return loss * scheduler.training_weight(timestep)
