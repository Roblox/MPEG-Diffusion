# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""The training module: the mixed-resolution pipeline with LoRA (or a full fine-tune), K/V maps, and the loss of a clip.

``MPEGTrainingModule`` is a DiffSynth ``DiffusionTrainingModule``. Its parameters are named ``pipe.dit.<name>``;
``export_trainable_state_dict`` (DiffSynth's) keeps the trainable ones and removes the prefix, which is what the logger
saves and what inference loads.
"""

import torch
from diffsynth.diffusion.training_module import DiffusionTrainingModule

from ..hr_predictor.head_mask import LatentHead
from ..mixer.latent_mixer import LatentMixer
from ..wan.loss import flow_match_loss
from ..wan.pipeline import load_mpeg_pipeline

TILE_SIZE, TILE_STRIDE = (30, 52), (15, 26)  # the VAE's tiling arguments; training encodes untiled and never reads them


class MPEGTrainingModule(DiffusionTrainingModule):
    """``module({"video": [PIL frames], "prompt": str})`` is the loss of that clip.

    ``model_id_with_origin_paths``: comma-separated ``<model_id>:<file pattern>`` of the DiT, the text encoder and the
    VAE (empty: Wan2.1-T2V-1.3B); ``tokenizer_path``: a folder or ``<model_id>:<pattern>``. ``trainable_models`` (full
    fine-tune, for example ``dit``) or ``lora_base_model`` (LoRA of ``lora_rank`` on ``lora_target_modules``, a
    comma-separated list). ``latent_head``: the head that picks the high-res blocks from the clean latent.
    ``kv_maps_checkpoint``: the fit the K/V maps start from. ``latent_mixer_ckpt``: the mixer the preview videos
    decode with (none: no previews).
    """

    def __init__(self, model_id_with_origin_paths=None, tokenizer_path=None, trainable_models=None,
                 lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32,
                 use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False, device="cpu",
                 latent_head=None, kv_maps_checkpoint=None, kv_maps_lr=1e-5, kv_map_type="linear", kv_map_rank=None,
                 res_embedding=False, latent_mixer_ckpt=None):
        super().__init__()
        model_configs = self.parse_model_configs(None, model_id_with_origin_paths, device=device)
        tokenizer_config = self.parse_path_or_model_id(tokenizer_path)
        # The loader draws from the global CPU generator (the K/V maps' initialisation), then the head's constructor
        # does (a linear layer), then LoRA's initialisation: the order decides every LoRA value.
        self.pipe = load_mpeg_pipeline(
            torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config,
            kv_maps=True, kv_maps_init=kv_maps_checkpoint, kv_map_type=kv_map_type, kv_map_rank=kv_map_rank,
            res_embedding=res_embedding)
        # The mixer and the head are set as plain attributes: not submodules, so not in the state dict, and not cast
        # or sharded by the training backend.
        if latent_mixer_ckpt is not None:
            with torch.random.fork_rng(devices=[]):  # building the mixer must not move the random streams
                mixer = LatentMixer.from_pretrained(latent_mixer_ckpt, device).requires_grad_(False).eval()
            object.__setattr__(self.pipe, "mixer", mixer)
        object.__setattr__(self, "latent_head", LatentHead(latent_head).to(device))

        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models=trainable_models, lora_base_model=lora_base_model,
            lora_target_modules=lora_target_modules, lora_rank=lora_rank)
        for block in self.pipe.dit.blocks:  # the maps are trained in fp32, from their bf16-rounded start values
            block.self_attn.kv_maps.float().requires_grad_(True)
        if res_embedding:
            self.pipe.dit.res_embedding.requires_grad_(True)

        self.kv_maps_lr = kv_maps_lr
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload

    def trainable_modules(self):
        """Optimizer groups: the LoRA (or every DiT weight) at the optimizer's learning rate and weight decay, the K/V
        maps at ``kv_maps_lr`` without weight decay, the resolution embedding without weight decay."""
        named = [(name, p) for name, p in self.named_parameters() if p.requires_grad]
        maps = [p for name, p in named if ".kv_maps." in name]
        embedding = [p for name, p in named if ".res_embedding." in name]
        rest = [p for name, p in named if ".kv_maps." not in name and ".res_embedding." not in name]
        groups = [{"params": rest}]
        if maps:
            groups.append({"params": maps, "lr": self.kv_maps_lr, "weight_decay": 0.0})
        if embedding:
            # NOTE: no "lr" here, so the embedding trains at --learning_rate, not at --kv_maps_lr.
            groups.append({"params": embedding, "weight_decay": 0.0})
        return groups

    def forward(self, data):
        """The loss of one clip, ``data = {"video": [PIL frames], "prompt": str}``."""
        pipe = self.pipe
        video = data["video"]
        width, height = video[0].size
        height, width, num_frames = pipe.check_resize_height_width(height, width, len(video))
        shape = (1, pipe.vae.model.z_dim, (num_frames - 1) // 4 + 1, height // pipe.vae.upsampling_factor,
                 width // pipe.vae.upsampling_factor)
        # NOTE: this float32 draw is never used. It advances the CUDA generator that the loss draws its noise from.
        pipe.generate_noise(shape, rand_device=pipe.device)
        context = pipe.prompt_unit.process(pipe, prompt=data["prompt"], positive=True)["context"]
        clip = pipe.encoder_unit.process(pipe, input_video=video, noise=None, tiled=False, tile_size=TILE_SIZE,
                                         tile_stride=TILE_STRIDE)
        return flow_match_loss(
            pipe, self.latent_head, clip["input_latents"], clip["input_latents_lr"], context, height, width,
            num_frames, use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload)
