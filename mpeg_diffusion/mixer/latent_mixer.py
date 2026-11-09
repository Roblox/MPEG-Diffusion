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

"""The learned 240/480 latent mixer: one full 480 latent from the two half-valid tracks.

At the end of mixed-resolution denoising the pipeline holds a 240 background latent whose high-res region
is an unwritten hole, and a 480 latent that is only valid inside that region. Copying one into the other
leaves a seam, because a Wan latent carries context well beyond its own 8x8 pixels. The mixer replaces
that copy:

  - the resizers give the starting point -- the 240 background upscaled to 480 after its hole is
    filled with the learned-downscaled 480 high-res region. The downscaler is always frozen; the upscaler
    can be trained along with the body (``unfreeze_upscaler``);
  - a small trained body sees that starting point, the real 480 region and the region mask together, and
    predicts a correction to the background. Conditioning on the 480 region is the point: a blind
    upscaler has to invent the detail next to the edge, and whatever it invents will not line up with
    the real region pasted back beside it;
  - the correction layer starts at zero, so an untrained mixer reproduces that resizer-only latent
    exactly and training can only improve on it;
  - the real 480 region is pasted back, so the body only ever writes the background.

Both inputs are masked before the body reads them, because the regions generation never wrote hold
leftover noise of the same scale as real latents -- a mask channel, not the values, says what is valid.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from .latent_resizer import build_resizer_shells

LATENT_CHANNELS = 16


class RMSNorm3d(nn.Module):
    """Channel-wise RMS norm over ``[B, C, F, H, W]``, as the Wan VAE uses.

    Deliberately not a spatial norm: the mixer's input is part valid and part masked to zero, so any
    statistic pooled over space would move with the size and position of the high-res region.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.float().pow(2).mean(dim=1, keepdim=True).add(1e-6).rsqrt()
        return x * scale.to(x.dtype) * self.gamma.view(1, -1, 1, 1, 1)


class ResidualBlock3d(nn.Module):
    """Two 3x3x3 convs with pre-norm and a skip, padded on both sides in time.

    Non-causal on purpose. The high-res region moves, so a patch that is background now may have been inside
    the region in a neighbouring frame, and at decode time the whole clip is already denoised.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = RMSNorm3d(dim), RMSNorm3d(dim)
        self.conv1 = nn.Conv3d(dim, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(dim, dim, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        return x + self.conv2(self.act(self.norm2(h)))


class LatentMixer(nn.Module):
    """Trained correction on top of the resizers. See the module docstring."""

    def __init__(self, upscaler: nn.Module, downscaler: nn.Module, hidden: int = 128,
                 num_blocks: int = 8) -> None:
        super().__init__()
        self.upscaler, self.downscaler = upscaler, downscaler
        self.upscaler.requires_grad_(False).eval()
        self.downscaler.requires_grad_(False).eval()
        self.upscaler_trainable = False

        in_channels = LATENT_CHANNELS * 2 + 1  # upscaled 240, the 480 region, the region mask
        self.stem = nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock3d(hidden) for _ in range(num_blocks)])
        self.head = nn.Conv3d(hidden, LATENT_CHANNELS, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @property
    def config(self) -> dict:
        return {"hidden": self.stem.out_channels, "num_blocks": len(self.body)}

    @property
    def trained_layers(self):
        layers = [("stem", self.stem), ("body", self.body), ("head", self.head)]
        if self.upscaler_trainable:
            layers += [(f"upscaler.{name}", module) for name, module in self.upscaler.learned_modules()]
        return layers

    def unfreeze_upscaler(self, dtype=torch.float32):
        """Train the upscaler's learned layers too, in ``dtype`` (fp32: bf16 would round away small updates).

        The upscaler is residual all the way (a skip around its blocks, then ``upscaled + correction``),
        so the 240 background keeps an identity path to the output while it trains.
        """
        self.upscaler.to_learned_dtype(dtype)
        for _, module in self.upscaler.learned_modules():
            module.requires_grad_(True)
        self.upscaler_trainable = True
        return self

    def trainable_parameters(self):
        return [p for _, module in self.trained_layers for p in module.parameters()]

    def trainable_state_dict(self) -> dict:
        return {f"{name}.{key}": value
                for name, module in self.trained_layers
                for key, value in module.state_dict().items()}

    def forward(self, z480, z240, layout, return_baseline=False):
        """The mixed 480 latent from the two half-valid tracks and the ``ResolutionLayout`` they came from.

        ``return_baseline`` also returns the resizer-only latent this corrects, which training scores
        the mixer against.
        """
        region = layout.latent_pixel_mask.to(dtype=z480.dtype, device=z480.device)
        hole = layout.hr_grid_mask.to(dtype=z480.dtype, device=z480.device)
        with torch.no_grad():
            background = z240 * (1 - hole) + self.downscaler(z480 * region) * hole
        upscaled = self.upscaler(background)  # builds no graph unless the upscaler is unfrozen
        inputs = [upscaled, z480 * region, region]
        # The body runs at its own dtype (fp32 by default) while the latents and resizers stay bf16.
        features = torch.cat(inputs, dim=1).to(self.stem.weight.dtype)
        correction = self.head(self.body(self.stem(features))).to(upscaled.dtype)
        mixed = region * z480 + (1 - region) * (upscaled + correction)
        if return_baseline:
            return mixed, region * z480 + (1 - region) * upscaled
        return mixed

    def save(self, path) -> None:
        """Write the body and both resizers to one file, so a decode needs nothing else.

        The resizers are saved even when frozen: the body learned corrections to their exact output.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {key: str(value) for key, value in self.config.items()}
        metadata["vae_config"] = json.dumps(self.upscaler.vae_config)
        save_file({key: value.contiguous().cpu() for key, value in self.state_dict().items()},
                  path, metadata=metadata)

    @classmethod
    def from_pretrained(cls, path, device, dtype=torch.float32) -> "LatentMixer":
        """Rebuild the mixer, resizers included, from a file ``save`` wrote; ``dtype`` applies to the body only."""
        with safe_open(path, framework="pt") as handle:
            metadata = handle.metadata()
        # Older files also record this setting; only its default is supported.
        assert int(metadata.get("upscaler_blocks", 3)) == 3, f"{path}: an upscaler without 3 residual blocks"
        mixer = cls(
            *build_resizer_shells(json.loads(metadata["vae_config"])),
            hidden=int(metadata["hidden"]),
            num_blocks=int(metadata["num_blocks"]),
        )
        # Never cast the whole mixer: the resizers hold fp32 copies of VAE layers that must stay fp32.
        mixer.to(device)
        for _, module in mixer.trained_layers:
            module.to(dtype=dtype)
        state = load_file(path, device=str(device))
        # An upscaler trained with the mixer is saved in fp32; run it in the precision it was trained in.
        mixer.upscaler.to_learned_dtype(state["upscaler.bridge_conv_in.weight"].dtype)
        mixer.load_state_dict(state, strict=True)
        return mixer.eval()
