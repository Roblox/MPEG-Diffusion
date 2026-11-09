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
# Adapted from mixed-res-dit (https://github.com/cvlab-stonybrook/mixed-res-dit),
# Copyright (c) 2026 CVLab@StonyBrook, MIT License (full text in NOTICE); modified by Roblox.

"""The learned 2x Wan latent resizers of mixed-res-dit (https://github.com/cvlab-stonybrook/mixed-res-dit,
``wan/resizer_wan.py``, MIT License, Copyright (c) 2026 CVLab@StonyBrook; arXiv 2511.19778), restructured.

Same architecture and the same ``wan_lt_up.pt`` / ``wan_lt_down.pt`` checkpoints (that repo's ``ckpt.zip``).
Each resizer is ~25.4M learned bf16 parameters -- a 1x1 bridge conv, a parameter-free nearest 2x resize,
a 3x3 conv and 3 residual blocks -- wrapped in frozen fp32 layers deep-copied from the Wan VAE. Two
deliberate differences from the original:

  - the posterior is read at its mean rather than sampled, so a decode is reproducible. The sampled
    noise is tiny (std ~6e-4 against a typical |z| of 0.65) but it makes repeated runs differ;
  - no ``no_grad`` inside ``forward``. Callers decide; the mixer keeps the downscaler frozen and can
    train the upscaler's learned layers.
"""

import copy
from pathlib import Path

import torch
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    AutoencoderKLWan,
    AvgDown3D,
    DupUp3D,
    WanCausalConv3d,
    WanResidualBlock,
)
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from torch import nn

# Relative to the repo root, like every other default path (the scripts run from there); scripts/0_setup_model.sh
# puts the files there.
DEFAULT_UPSCALER = "checkpoints/resizer/wan_lt_up.pt"
DEFAULT_DOWNSCALER = "checkpoints/resizer/wan_lt_down.pt"
DEFAULT_RESIZER_VAE = "models/Wan-AI/Wan2.1-T2V-1.3B-Diffusers"

# Sourced from the donor VAE in __init__, so a checkpoint is allowed not to carry them.
_FROZEN_PREFIXES = ("post_quant_conv.", "decoder_conv_in.", "encoder_norm_out.", "encoder_nonlinearity.",
                    "encoder_conv_out.", "quant_conv.", "_latents_mean", "_latents_inv_std")


def _encoder_mid_dim(vae: AutoencoderKLWan) -> int:
    mid_block = vae.encoder.mid_block
    if hasattr(mid_block, "dim"):
        return int(mid_block.dim)
    return int(mid_block.resnets[0].conv1.in_channels)


class _WanLatentResizer(nn.Module):
    """Shared frozen VAE stem and head; subclasses supply the resampling body.

    The stem un-normalizes the latent and lifts it into the VAE decoder's feature space; the head reads
    that space back out through the VAE encoder's output layers. Both are frozen fp32 copies, so only
    the body in between is learned.
    """

    def __init__(self, *, vae: AutoencoderKLWan, num_res_blocks: int, dropout: float,
                 non_linearity: str, dtype: torch.dtype) -> None:
        super().__init__()
        assert num_res_blocks > 1
        self._vae_dtype = next(vae.parameters()).dtype
        self._bridge_dtype = dtype
        # Enough to rebuild these layers without the VAE's weights; see build_resizer_shells.
        self.vae_config = dict(vae.config)

        self.post_quant_conv = copy.deepcopy(vae.post_quant_conv)
        self.decoder_conv_in = copy.deepcopy(vae.decoder.conv_in)
        self.encoder_norm_out = copy.deepcopy(vae.encoder.norm_out)
        self.encoder_nonlinearity = copy.deepcopy(vae.encoder.nonlinearity)
        self.encoder_conv_out = copy.deepcopy(vae.encoder.conv_out)
        self.quant_conv = copy.deepcopy(vae.quant_conv)

        decoder_dim = int(vae.decoder.conv_in.out_channels)
        self.encoder_dim = _encoder_mid_dim(vae)
        self.bridge_conv_in = WanCausalConv3d(decoder_dim, self.encoder_dim, kernel_size=1)
        self.res_blocks = nn.ModuleList(
            [WanResidualBlock(self.encoder_dim, self.encoder_dim, dropout, non_linearity)
             for _ in range(num_res_blocks)]
        )
        self.bridge_conv_in = self.bridge_conv_in.to(dtype=dtype)
        self.res_blocks = self.res_blocks.to(dtype=dtype)

        mean = torch.as_tensor(vae.config.latents_mean, dtype=self._vae_dtype).view(1, vae.config.z_dim, 1, 1, 1)
        inv_std = 1.0 / torch.as_tensor(vae.config.latents_std, dtype=self._vae_dtype).view(
            1, vae.config.z_dim, 1, 1, 1)
        # Persistent: FSDP's to_empty() leaves a non-persistent buffer uninitialized.
        self.register_buffer("_latents_mean", mean)
        self.register_buffer("_latents_inv_std", inv_std)

    def learned_modules(self):
        """``(name, module)`` for the layers mixed-res-dit trained; the VAE-derived stem and head stay frozen."""
        frozen = tuple(prefix.rstrip(".") for prefix in _FROZEN_PREFIXES)
        return [(name, module) for name, module in self.named_children() if name not in frozen]

    def to_learned_dtype(self, dtype: torch.dtype):
        """Store and run the learned layers in ``dtype``, e.g. fp32 to train them (bf16 would round away
        small updates). The frozen VAE-derived layers keep their own dtype."""
        for _, module in self.learned_modules():
            module.to(dtype=dtype)
        self._bridge_dtype = dtype
        return self

    def _stem(self, latent_norm: torch.Tensor) -> torch.Tensor:
        latent_raw = latent_norm.to(dtype=self._vae_dtype) / self._latents_inv_std + self._latents_mean
        x = self.decoder_conv_in(self.post_quant_conv(latent_raw))
        return self.bridge_conv_in(x.to(dtype=self._bridge_dtype))

    def _head(self, feature: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        x = feature.to(dtype=self._vae_dtype)
        x = self.encoder_conv_out(self.encoder_nonlinearity(self.encoder_norm_out(x)))
        latent = DiagonalGaussianDistribution(self.quant_conv(x)).mode()
        return ((latent - self._latents_mean) * self._latents_inv_std).to(dtype=out_dtype)

    @staticmethod
    def _per_frame(module: nn.Module, feature: torch.Tensor) -> torch.Tensor:
        """Apply a 2D module to every latent frame of a ``[B, C, F, H, W]`` feature map."""
        b, c, t, h, w = feature.shape
        out = module(feature.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        return out.view(b, t, *out.shape[1:]).permute(0, 2, 1, 3, 4)


class WanLatentFeatureSpatialUpscaler(_WanLatentResizer):
    """Learned 2x spatial latent upscaler, 240 -> 480 token grid."""

    def __init__(self, *, vae: AutoencoderKLWan, scale: tuple = (1, 2, 2), num_res_blocks: int = 3,
                 dropout: float = 0.0, non_linearity: str = "silu", dtype: torch.dtype) -> None:
        assert scale == (1, 2, 2)
        super().__init__(vae=vae, num_res_blocks=num_res_blocks, dropout=dropout,
                         non_linearity=non_linearity, dtype=dtype)
        self.spatial_upsample = DupUp3D(self.encoder_dim, self.encoder_dim, factor_t=1, factor_s=scale[1])
        self.post_resize_conv = nn.Conv2d(self.encoder_dim, self.encoder_dim, kernel_size=3, stride=1, padding=1)
        self.spatial_upsample = self.spatial_upsample.to(dtype=dtype)
        self.post_resize_conv = self.post_resize_conv.to(dtype=dtype)

    def forward(self, latent_norm: torch.Tensor) -> torch.Tensor:
        resize_shortcut = self.spatial_upsample(self._stem(latent_norm))
        feature = self._per_frame(self.post_resize_conv, resize_shortcut)
        for block in self.res_blocks:
            feature = block(feature)
        return self._head(feature + resize_shortcut, latent_norm.dtype)


class WanLatentFeatureSpatialDownscaler(_WanLatentResizer):
    """Learned 2x spatial latent downscaler, 480 -> 240 token grid."""

    def __init__(self, *, vae: AutoencoderKLWan, scale: tuple = (1.0, 0.5, 0.5), num_res_blocks: int = 3,
                 dropout: float = 0.0, non_linearity: str = "silu", dtype: torch.dtype) -> None:
        assert scale == (1, 0.5, 0.5)
        super().__init__(vae=vae, num_res_blocks=num_res_blocks, dropout=dropout,
                         non_linearity=non_linearity, dtype=dtype)
        self.spatial_downsample = AvgDown3D(self.encoder_dim, self.encoder_dim, factor_t=1, factor_s=2)
        self.conv_down = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(self.encoder_dim, self.encoder_dim, kernel_size=3, stride=(2, 2)),
        )
        self.spatial_downsample = self.spatial_downsample.to(dtype=dtype)
        self.conv_down = self.conv_down.to(dtype=dtype)

    def forward(self, latent_norm: torch.Tensor) -> torch.Tensor:
        stem = self._stem(latent_norm)
        feature = self._per_frame(self.conv_down, stem)
        for block in self.res_blocks:
            feature = block(feature)
        return self._head(feature + self.spatial_downsample(stem), latent_norm.dtype)


def build_wan_resizer(*, mode: str, checkpoint_path: str, vae: AutoencoderKLWan, device,
                      dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Build and load the frozen resizer for ``mode`` in {``up_s``, ``down_s``}."""
    assert mode in ("up_s", "down_s"), mode
    cls = WanLatentFeatureSpatialUpscaler if mode == "up_s" else WanLatentFeatureSpatialDownscaler
    resizer = cls(vae=vae, dtype=dtype)

    path = Path(checkpoint_path)
    if path.is_dir():
        path = path / "model_state.pt"
    if not path.exists():
        raise FileNotFoundError(f"resizer checkpoint not found: {path}")
    missing, unexpected = resizer.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    invalid = [key for key in missing if not key.startswith(_FROZEN_PREFIXES)]
    if unexpected or invalid:
        raise RuntimeError(f"{path}: unexpected_keys={unexpected}, invalid_missing_keys={invalid}")
    return resizer.to(device=device).eval().requires_grad_(False)


def build_resizer_pair(device, dtype=torch.bfloat16, upscaler_ckpt=DEFAULT_UPSCALER,
                       downscaler_ckpt=DEFAULT_DOWNSCALER, resizer_vae=DEFAULT_RESIZER_VAE):
    """``(upscaler, downscaler)`` from mixed-res-dit's checkpoints, sharing one fp32 donor VAE."""
    vae = AutoencoderKLWan.from_pretrained(resizer_vae, subfolder="vae", torch_dtype=torch.float32).to(device)
    common = dict(vae=vae, device=device, dtype=dtype)
    return (build_wan_resizer(mode="up_s", checkpoint_path=upscaler_ckpt, **common),
            build_wan_resizer(mode="down_s", checkpoint_path=downscaler_ckpt, **common))


def build_resizer_shells(vae_config: dict, dtype=torch.bfloat16):
    """``(upscaler, downscaler)`` with placeholder weights, for loading a mixer file that holds them all.

    The donor VAE is built from its config alone, so no weight file is read.
    """
    vae = AutoencoderKLWan.from_config(vae_config)
    return (WanLatentFeatureSpatialUpscaler(vae=vae, dtype=dtype),
            WanLatentFeatureSpatialDownscaler(vae=vae, dtype=dtype))
