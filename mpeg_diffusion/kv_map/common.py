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

"""Shared by ``generate_data.py`` (the fit) and ``evaluate.py`` (the held-out check): clip selection, the
bidirectional K/V capture, the 2x2 packing and the full-channel least-squares accumulator.

K is captured after ``norm_k`` and before RoPE; V as projected.
"""

import hashlib
import json
from pathlib import Path

import torch
from einops import rearrange

from ..wan.dit import model_fn_mpeg

NUM_FRAMES = 81


def downsample_clip(video, res):
    """Bilinear pixel-space downsample to ``res`` height, aspect preserved.

    Downsampling the decoded clip guarantees both resolutions hold identical
    content; loading a second crop at 240 could select a different window.
    """
    batch, frames, channels, height, width = video.shape
    new_h, new_w = res, res * width // height
    return torch.nn.functional.interpolate(
        video.flatten(0, 1), size=(new_h, new_w),
        mode="bilinear", align_corners=False,
    ).reshape(batch, frames, channels, new_h, new_w)


def pack_2x2(kv, frames, height, width):
    """Group the 480 grid into [batch, coarse token, neighbor, head, feature]."""
    assert height % 2 == 0 and width % 2 == 0, (height, width)
    return rearrange(
        kv, "b (t h dy w dx) heads dim -> b (t h w) (dy dx) heads dim",
        t=frames, h=height // 2, w=width // 2, dy=2, dx=2,
    )


def unpack_2x2(tiles, frames, height, width):
    """Restore grouped neighbors to the 480 grid in row-major spatial order."""
    assert height % 2 == 0 and width % 2 == 0, (height, width)
    return rearrange(
        tiles, "b (t h w) (dy dx) heads dim -> b (t h dy w dx) heads dim",
        t=frames, h=height // 2, w=width // 2, dy=2, dx=2,
    )


class LinearKVMap:
    """Accumulate the normal equations of the full-channel map between native 240/480 K/V.

    Every grid argument describes the 480 grid, regardless of mapping direction.
    """

    def __init__(self, source_res=480, target_res=240):
        assert (source_res, target_res) in ((480, 240), (240, 480)), (
            source_res, target_res,
        )
        self.source_res = source_res
        self.target_res = target_res
        self.gram = {}    # (kind, block) -> A^T A
        self.cross = {}   # (kind, block) -> A^T B
        self.weights = None

    def _rows(self, kv, resolution, frames, height, width):
        """Flatten all batches and coarse cells into regression samples."""
        assert height % 2 == 0 and width % 2 == 0, (height, width)
        if resolution == 480:
            tiles = pack_2x2(kv, frames, height, width)
            return rearrange(tiles, "b n p h d -> (b n) (p h d)")
        assert kv.shape[1] == frames * (height // 2) * (width // 2), kv.shape
        return rearrange(kv, "b n h d -> (b n) (h d)")

    def process_train_target(self, source, target, frames, height, width):
        """Prepare aligned native source/target samples for either direction."""
        assert source.shape[0] == target.shape[0] and source.shape[2:] == target.shape[2:], (
            source.shape, target.shape,
        )
        inputs = self._rows(source, self.source_res, frames, height, width)
        targets = self._rows(target, self.target_res, frames, height, width)
        assert inputs.shape[0] == targets.shape[0], (inputs.shape, targets.shape)
        return inputs.double(), targets.double()

    def fit_clip(self, source_keys, source_values, target_keys, target_values, frames, height, width):
        assert len(source_keys) == len(source_values) == len(target_keys) == len(target_values)
        for kind, src, dst in (
            ("key", source_keys, target_keys), ("value", source_values, target_values)
        ):
            for block, (source, target) in enumerate(zip(src, dst)):
                inputs, targets = self.process_train_target(
                    source, target, frames, height, width,
                )
                key = (kind, block)
                if key not in self.gram:
                    self.gram[key] = inputs.new_zeros(
                        inputs.shape[1], inputs.shape[1]
                    )
                    self.cross[key] = inputs.new_zeros(
                        inputs.shape[1], targets.shape[1]
                    )
                self.gram[key] += inputs.T @ inputs
                self.cross[key] += inputs.T @ targets

    def solve(self, ridge):
        self.weights = {}
        for key, gram in self.gram.items():
            eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
            self.weights[key] = torch.linalg.solve(
                gram + ridge * gram.diagonal().mean() * eye, self.cross[key]
            )


# --------------------------------------------------------------------------- #
# Clip selection and bidirectional DiffSynth capture
# --------------------------------------------------------------------------- #
def iterate_split(dataset, name, start, count, audit, seen, out_dir):
    """Yield disjoint clips as [1, T, C, H, W] in [-1, 1]; no replacement for failures."""
    seen_sources, seen_hashes = seen
    for index in range(start, start + count):
        frames, prompt, source, crop_start = dataset.eval_clip(index)
        digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
        assert source not in seen_sources and digest not in seen_hashes, "duplicate fit/evaluation video"
        seen_sources.add(source)
        seen_hashes.add(digest)
        audit[name].append({"index": index, "source_id": source,
                            "frame_sha256": digest, "crop_start": crop_start})
        Path(out_dir, "accepted_splits.json").write_text(json.dumps(audit, indent=2))
        print(f"[source] {name} {len(audit[name])}/{count} index={index}", flush=True)
        yield frames.float().div(127.5).sub(1)[None], prompt


class KVCapture:
    """Record each block's self-attention K (after norm_k, before RoPE) and V; with ``blocks``, only those blocks,
    in that order (list position i is block ``blocks[i]``)."""

    def __init__(self, dit, blocks=None):
        self.heads = dit.blocks[0].self_attn.num_heads
        blocks = range(len(dit.blocks)) if blocks is None else blocks
        self.num_blocks = len(blocks)
        self.keys, self.values = [None] * self.num_blocks, [None] * self.num_blocks
        for index, block in enumerate(blocks):
            dit.blocks[block].self_attn.norm_k.register_forward_hook(self._store("keys", index))
            dit.blocks[block].self_attn.v.register_forward_hook(self._store("values", index))

    def _store(self, bucket, index):
        def hook(module, inputs, output):
            getattr(self, bucket)[index] = rearrange(output, "b s (h d) -> b s h d", h=self.heads)
        return hook

    def take(self):
        keys, values = self.keys, self.values
        self.keys, self.values = [None] * self.num_blocks, [None] * self.num_blocks
        return keys, values


@torch.no_grad()
def encode_pair(pipe, prompt_unit, capture, video, prompt, height, t=0, noise_seed=0):
    """Bidirectional encodes of one clip at 480p and 240p at diffusion timestep ``t``.

    ``height`` is the 480 height (the 240 clip is its bilinear downsample). Returns keys480, values480, keys240,
    values240 as per-block [1, n, heads, dim].
    """
    context = prompt_unit.encode_prompt(pipe, prompt)
    timestep = torch.full((1,), float(t), dtype=pipe.torch_dtype, device=pipe.device)
    sigma = t / 1000
    noise = None
    encoded = []
    for clip in (video, downsample_clip(video, height // 2)):
        pixels = rearrange(clip, "b t c h w -> b c t h w").to(dtype=pipe.torch_dtype, device=pipe.device)
        latents = pipe.vae.encode(pixels, device=pipe.device, tiled=False)
        latents = latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        if sigma > 0:
            if noise is None:  # 480 pass draws the noise; the 240 pass reuses it pooled
                noise = torch.randn(latents.shape, generator=torch.Generator().manual_seed(noise_seed))
                noise = noise.to(pipe.device)
            else:
                noise = torch.nn.functional.interpolate(noise, scale_factor=(1, 0.5, 0.5), mode="trilinear") * 2
            latents = ((1 - sigma) * latents.float() + sigma * noise).to(pipe.torch_dtype)
        model_fn_mpeg(pipe.dit, latents=latents, timestep=timestep, context=context)
        encoded.extend(capture.take())
    return encoded
