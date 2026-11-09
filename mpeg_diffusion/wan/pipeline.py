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

"""The two-track Wan2.1 text-to-video pipeline: a high-res latent and a low-res latent are denoised together, the
high-res track only inside the blocks of a ``ResolutionLayout``, and a latent mixer joins them for decoding.

``load_mpeg_pipeline`` builds an ``MPEGPipeline`` (a DiffSynth ``BasePipeline``) around the Wan weights, converts
its DiT (``dit.convert_dit``) and adds the optional fitted K/V maps, resolution embedding and mixer.
``MPEGPipeline.__call__`` is the sampler. ``HighLowResEncodeUnit`` encodes a clip into both latents; DiT training and
the mixer's clip cache use it.
"""

import torch
import torch.nn.functional as F
from diffsynth.diffusion.base_pipeline import BasePipeline, PipelineUnit
from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoUnit_PromptEmbedder
from tqdm import tqdm

from ..kv_maps import load_fitted_kv_maps
from .dit import add_res_embedding, convert_dit, mixed_rope_for, model_fn_mpeg

DEFAULT_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
# The files of one Wan model: the DiT shards, the T5 text encoder, the VAE (the tokenizer folder is google/umt5-xxl/).
WAN_FILE_PATTERNS = ("diffusion_pytorch_model*.safetensors", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth")
# The T5 and VAE files are read from DiffSynth's converted copies, as ``WanVideoPipeline.from_pretrained`` does.
CONVERTED = "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
REDIRECTS = {"models_t5_umt5-xxl-enc-bf16.pth": "models_t5_umt5-xxl-enc-bf16.safetensors",
             "Wan2.1_VAE.pth": "Wan2.1_VAE.safetensors"}


def pool_2x2(x):
    """Mean of every 2x2 neighbourhood of each frame of ``x`` [B, C, T, H, W] (frames are copied), in ``x``'s dtype."""
    return F.interpolate(x, scale_factor=(1, 0.5, 0.5), mode="trilinear")


def pool_noise(noise):
    """The low-res track's noise from the high-res track's: the 2x2 mean times 2 (the mean of four unit-variance
    values has variance 1/4)."""
    return pool_2x2(noise) * 2


class HighLowResEncodeUnit(PipelineUnit):
    """Encode a clip to the high-res latent (``input_latents``, ``[1, 16, T, H/8, W/8]``) and the low-res latent
    (``input_latents_lr``, ``[1, 16, T, H/16, W/16]``: the VAE encode of the clip with each frame averaged 2x2, not
    a pooling of the high-res latent). ``latents`` is ``noise`` when the scheduler is in training mode, else the clip
    noised to the first timestep."""

    def __init__(self):
        super().__init__(input_params=("input_video", "noise", "tiled", "tile_size", "tile_stride"),
                         output_params=("latents", "input_latents", "input_latents_lr"),
                         onload_model_names=("vae",))

    def process(self, pipe, input_video, noise, tiled, tile_size, tile_stride):
        if input_video is None:
            return {"latents": noise, "input_latents": None, "input_latents_lr": None}
        pipe.load_models_to_device(self.onload_model_names)
        video = pipe.preprocess_video(input_video)
        tiling = dict(device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        input_latents = pipe.vae.encode(video, **tiling).to(dtype=pipe.torch_dtype, device=pipe.device)
        input_latents_lr = pipe.vae.encode(pool_2x2(video), **tiling).to(dtype=pipe.torch_dtype, device=pipe.device)
        if pipe.scheduler.training:
            latents = noise
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
        return {"latents": latents, "input_latents": input_latents, "input_latents_lr": input_latents_lr}


class MPEGPipeline(BasePipeline):
    """DiffSynth's Wan2.1 text-to-video pipeline with the two-track forward, sampler and mixer. Only text-to-video:
    none of DiffSynth's units for its other tasks exist here."""

    def __init__(self, device, torch_dtype):
        super().__init__(device=device, torch_dtype=torch_dtype, height_division_factor=16, width_division_factor=16,
                         time_division_factor=4, time_division_remainder=1)
        self.scheduler = FlowMatchScheduler("Wan")
        self.tokenizer = self.text_encoder = self.dit = self.vae = None
        self.prompt_unit = WanVideoUnit_PromptEmbedder()
        self.encoder_unit = HighLowResEncodeUnit()
        self.units = [self.prompt_unit, self.encoder_unit]
        self.in_iteration_models = ("dit",)
        self.model_fn = model_fn_mpeg
        self.mixer = None  # a ``LatentMixer``; ``__call__`` needs it with a ``layout``

    def embed_prompts(self, prompt, negative_prompt, cfg_scale):
        """``(context, negative_context)``: the T5 encodings, ``[1, 512, 4096]``. The negative prompt is encoded only
        when ``cfg_scale != 1``. The prompt unit runs through ``unit_runner``, which a caller may wrap (the loader's
        T5 offload)."""
        _, posi, nega = self.unit_runner(self.prompt_unit, self, {"cfg_scale": cfg_scale},
                                         {"prompt": prompt, "positive": True},
                                         {"negative_prompt": negative_prompt, "positive": False})
        return posi["context"], nega["context"]

    @torch.no_grad()
    def __call__(self, prompt, negative_prompt="", height=480, width=832, num_frames=81, cfg_scale=5.0,
                 num_inference_steps=50, sigma_shift=5.0, seed=None, rand_device="cpu", tiled=True,
                 tile_size=(30, 52), tile_stride=(15, 26), layout=None, progress_bar_cmd=tqdm, switch_step=0,
                 pick_state=None, feature_layer=None):
        """One video: a list of PIL frames.

        Without ``layout`` it is plain Wan2.1 on the high-res track. With one (it needs ``self.mixer``), both tracks
        run under it and the mixer joins them. ``pick_state`` and ``switch_step > 0`` (given together) start with the
        all-low-res ``layout``: at step ``switch_step`` the picker maps the positive pass's features (the input of
        the final linear, or the output of block ``feature_layer``) to the layout the remaining steps use, and the
        high-res track starts from the upscaled low-res prediction.
        """
        assert layout is None or self.mixer is not None, "a layout needs the mixer"
        assert (switch_step > 0) == (pick_state is not None), "switch_step and pick_state go together"
        assert switch_step == 0 or (layout is not None and not layout.lr_grid_mask.any()), (
            "a switch step starts from the all-low-res layout")
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, shift=sigma_shift)

        height, width, num_frames = self.check_resize_height_width(height, width, num_frames)
        length = (num_frames - 1) // 4 + 1
        shape = (1, self.vae.model.z_dim, length, height // self.vae.upsampling_factor,
                 width // self.vae.upsampling_factor)
        noise = self.generate_noise(shape, seed=seed, rand_device=rand_device)
        context, negative_context = self.embed_prompts(prompt, negative_prompt, cfg_scale)

        latents, latents_lr, layout = self.denoise(
            noise, context, negative_context, cfg_scale, layout, switch_step, pick_state, feature_layer,
            progress_bar_cmd)

        if layout is not None:
            latents = self.mixer(latents, latents_lr, layout)
        video = self.vae.decode(latents, device=self.device, tiled=tiled, tile_size=tile_size,
                                tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])
        return video

    def denoise(self, latents, context, negative_context, cfg_scale, layout, switch_step=0, pick_state=None,
                feature_layer=None, progress_bar_cmd=tqdm):
        """The flow-matching loop from the start noise ``latents``. Returns ``(latents, latents_lr, layout)``: the
        final latents of both tracks (``latents_lr`` is None without a layout) and the layout of the last step."""
        dit, scheduler = self.dit, self.scheduler
        self.load_models_to_device(self.in_iteration_models)
        latents_lr = None if layout is None else pool_noise(latents)
        rope = None if layout is None else mixed_rope_for(dit, layout, latents)

        def predict(timestep, features=None):
            """The guided ``(pred_fine, pred_coarse)``; the positive pass appends its feature to ``features``."""
            handle = None
            if features is not None:
                if feature_layer is None:
                    handle = dit.head.head.register_forward_pre_hook(lambda module, args: features.append(args[0]))
                else:
                    handle = dit.blocks[feature_layer].register_forward_hook(
                        lambda module, args, output: features.append(output))
            try:
                posi = self.model_fn(dit=dit, latents=latents, latents_lr=latents_lr, layout=layout, rope=rope,
                                     timestep=timestep, context=context)
            finally:
                if handle is not None:
                    handle.remove()
            if cfg_scale == 1.0:
                return posi
            nega = self.model_fn(dit=dit, latents=latents, latents_lr=latents_lr, layout=layout, rope=rope,
                                 timestep=timestep, context=negative_context)
            return tuple(None if p is None else n + cfg_scale * (p - n) for p, n in zip(posi, nega))

        for progress_id, t in enumerate(progress_bar_cmd(scheduler.timesteps)):
            timestep = t.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            if pick_state is not None and progress_id == switch_step:
                features = []
                _, pred_lr = predict(timestep, features)
                layout = pick_state(features[0])
                clean_lr = latents_lr - scheduler.sigmas[progress_id] * pred_lr
                # Until now the high-res track was the start noise: an all-low-res layout predicts exactly zero there.
                latents = scheduler.add_noise(self.mixer.upscaler(clean_lr), latents, t)
                rope = mixed_rope_for(dit, layout, latents)
            pred, pred_lr = predict(timestep)
            latents = scheduler.step(pred, t, latents)
            if layout is not None:
                latents_lr = scheduler.step(pred_lr, t, latents_lr)
        return latents, latents_lr, layout


def _redirect_to_converted_files(model_configs):
    """Point the T5 and VAE ``.pth`` entries of ``model_configs`` at DiffSynth's converted safetensors copies."""
    for config in model_configs:
        if config.model_id is None or config.origin_file_pattern not in REDIRECTS or config.model_id == CONVERTED:
            continue
        target = REDIRECTS[config.origin_file_pattern]
        print(f"To avoid repeatedly downloading model files, ({config.model_id}, {config.origin_file_pattern}) "
              f"is redirected to {(CONVERTED, target)}.")
        config.model_id, config.origin_file_pattern = CONVERTED, target


def load_mpeg_pipeline(torch_dtype=torch.bfloat16, device="cuda", model_id=DEFAULT_MODEL_ID, model_configs=None,
                       tokenizer_config=None, kv_maps=False, kv_maps_init=None, kv_map_type="linear",
                       kv_map_rank=None, res_embedding=False, latent_mixer_ckpt=None):
    """Load the Wan weights and build the ``MPEGPipeline``.

    ``model_configs``: DiffSynth ``ModelConfig``s of the DiT, the T5 encoder and the VAE (default: those of
    ``model_id``); ``tokenizer_config`` likewise (default: ``google/umt5-xxl/`` of ``model_id``).
    ``kv_maps``: give every block K/V maps (``kv_map_type``, ``kv_map_rank``: ``kv_maps.py``); ``kv_maps_init``: the
    fit folder of ``kv_map/`` to copy into them. ``res_embedding``: add the zero-initialised resolution embedding.
    ``latent_mixer_ckpt``: load the mixer from this file.
    """
    assert kv_maps or kv_maps_init is None, "kv_maps_init needs kv_maps"
    if not model_configs:
        model_configs = [ModelConfig(model_id=model_id, origin_file_pattern=pattern) for pattern in WAN_FILE_PATTERNS]
    if tokenizer_config is None:
        tokenizer_config = ModelConfig(model_id=model_id, origin_file_pattern="google/umt5-xxl/")
    _redirect_to_converted_files(model_configs)

    pipe = MPEGPipeline(device=device, torch_dtype=torch_dtype)
    models = pipe.download_and_load_models(model_configs)
    pipe.text_encoder = models.fetch_model("wan_video_text_encoder")
    pipe.dit = models.fetch_model("wan_video_dit")
    pipe.vae = models.fetch_model("wan_video_vae")
    pipe.height_division_factor = pipe.width_division_factor = pipe.vae.upsampling_factor * 2
    tokenizer_config.download_if_necessary()
    pipe.tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=512, clean="whitespace")
    pipe.vram_management_enabled = pipe.check_vram_management_state()

    print(f"Converted {convert_dit(pipe.dit, kv_maps, kv_map_type, kv_map_rank)} DiT blocks "
          f"({'K/V maps ' + kv_map_type if kv_maps else 'no K/V maps'})")
    if kv_maps_init is not None:
        load_fitted_kv_maps([block.self_attn.kv_maps for block in pipe.dit.blocks], kv_maps_init)
    if res_embedding:
        add_res_embedding(pipe.dit)
    if latent_mixer_ckpt is not None:
        from ..mixer.latent_mixer import LatentMixer
        pipe.mixer = LatentMixer.from_pretrained(latent_mixer_ckpt, device)
    return pipe
