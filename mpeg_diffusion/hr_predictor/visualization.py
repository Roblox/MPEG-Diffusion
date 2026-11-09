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

"""Video | head score | mask of one mask head (--head, e.g. <run>/hr_predictor/object_detection/head.safetensors) on
held-out clips.

Per clip, eval draw 0 (noise seed = clip index): one frozen pure-240 forward at the head's step of the Wan model
(--lora_path: the kvmap LoRA the head was trained on, if any; common.HeadStepForward, with a hook on block
the preset's object_layer
for object_detection) on the real z240, then the head's scores and the mask exactly as the product
code makes it (head_mask.py, mask_postprocess.py):
  for_training      scores of the Linear(256, 1) on the clean z480 (no forward needed); mask = LatentHead, DiT
                    training's mask (each latent frame's top 25%)
  object_detection  scores = ObjectHead on the object_layer block's output (raw log-odds); mask = object_region,
                    inference's --mask
Panels at 240x416, 81 frames: the real video (decode(z480), shown at 240 by common.to_240) | the scores on inferno
(common.overlay of exp(scores): p1-p99 of the clip's scores) | the mask's blocks tinted green; the caption underneath.
Writes <out_dir>/<mode>/clip_<index>.mp4, clip_<index>_frame40.png and clip_<index>.pt {index, scores [21, 15, 26]
fp32, mask [21, 15, 26] bool}.

  CUDA_VISIBLE_DEVICES=0 python -m mpeg_diffusion.hr_predictor.visualization --model 14b --mode object_detection \
      --clips 0 5000 --head <run>/hr_predictor/object_detection/head.safetensors --lora_path <its LoRA>
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python -m mpeg_diffusion.hr_predictor.visualization --model 14b \
      --mode for_training --head <OUT>/hr_predictor/for_training/head.safetensors \
      --clips <...> --shard $i --num_shards 8 & done; wait
"""

import argparse
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

from ..checkpoints import check_head
from ..config import load_preset
from . import common
from .head_mask import LatentHead, ObjectHead
from .mask_postprocess import object_region

T = common.T
MODES = ("for_training", "object_detection")
GREEN = np.array([0, 255, 80], np.float32)
STRIP = 48


def to_frames(token_map):
    """[21, 15, 26] -> [T, 240, 416]: each token over its 16x16 px (at 240) and its latent frame's video frames."""
    return token_map.repeat(common.CELL, axis=1).repeat(common.CELL, axis=2)[(np.arange(T) + 3) // 4]


def tint(mask, frames):
    """Frames with the ``mask`` blocks tinted green."""
    out = frames.astype(np.float32)
    up = to_frames(mask)
    out[up] = 0.55 * out[up] + 0.45 * GREEN
    return out.astype(np.uint8)


def strip(text, width):
    tile = Image.new("RGB", (width, STRIP))
    draw = ImageDraw.Draw(tile)
    for i, line in enumerate(textwrap.wrap(text, width // 6)[:3]):
        draw.text((6, 4 + 13 * i), line, fill=(200, 200, 200))
    return tile


def load_head(mode, path, device, preset):
    """The head at ``path``; an object_detection head is checked against the preset (checkpoints.check_head)."""
    if mode == "for_training":
        return LatentHead(str(path)).to(device)
    head = ObjectHead(str(path), (common.LT, *preset.grid))
    check_head(path, {"model_id": preset.model_id, "height": preset.height, "width": preset.width,
                      "layer": preset.object_layer, "dim": preset.dim, "step": preset.head_step},
               feature_dim=head.feature_dim)
    return head.to(device).eval()


@torch.no_grad()
def score(mode, head, block, z480, preset):
    """``(scores [21, 15, 26] fp32, mask [21, 15, 26] bool)`` of one clip (the preset's grid)."""
    if mode == "for_training":
        return common.head_scores(head.linear, common.latent_tokens(z480, preset), preset), head(z480)
    scores = head(block[None])
    return scores, torch.from_numpy(object_region(scores))


def main():
    parser = argparse.ArgumentParser()
    common.add_run_arguments(parser)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--clips", type=int, nargs="+", default=None,
                        help="default: the split's first eval clips, common.EVAL_CLIPS when the cache has them")
    parser.add_argument("--head", required=True, help="the head, e.g. <run>/hr_predictor/<mode>/head.safetensors")
    parser.add_argument("--lora_path", default=None, help="the kvmap LoRA checkpoint of the Wan model the head was "
                        "trained on (train.py's --lora_path); default: the base Wan model")
    parser.add_argument("--out_dir", default=str(common.HR_PREDICTOR_DIR / "vis"))
    parser.add_argument("--shard", type=int, default=0, help="this shard of the clips")
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()
    out_dir = Path(args.out_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)

    preset = load_preset(args.model)
    h240, w240, block_layer = preset.low_height, preset.low_width, preset.object_layer
    split = common.load_split(args.split)
    captions = split["captions"]
    if args.clips is None:  # make_split.py puts the cached EVAL_CLIPS first in "eval"
        args.clips = split["eval"][:len(common.EVAL_CLIPS)]
    pipe = common.load_pipe(preset, args.lora_path)
    device = pipe.device
    forward = common.HeadStepForward(pipe, preset)
    hooks = common.BlockHooks(pipe, [block_layer], preset) if args.mode == "object_detection" else None
    head = load_head(args.mode, Path(args.head), device, preset)
    for index in args.clips[args.shard::args.num_shards]:
        cached = load_file(str(common.clip_path(args.cache_dir, index)))
        z480 = cached["latent_480"].to(device, pipe.torch_dtype)
        block = None
        if args.mode != "for_training":
            eps = common.pooled_eps(index, device, pipe.torch_dtype, preset)  # eval draw 0
            forward(cached["latent_240"].to(device, pipe.torch_dtype), eps,
                    common.encode_prompt(pipe, captions[str(index)]))
            block = hooks.raw()[common.key(block_layer)]
        scores, mask = (x.cpu() for x in score(args.mode, head, block, z480, preset))
        torch.save({"index": index, "scores": scores, "mask": mask}, out_dir / f"clip_{index:07d}.pt")

        with torch.no_grad():
            real = common.to_240(common.decode(pipe, z480), preset)
        heat, _ = common.overlay(np.exp(scores.numpy()), real)
        tinted = tint(mask.numpy(), real)
        bottom = strip(f"clip {index}: {captions[str(index)]}", 3 * w240)
        frames = []
        for t in range(T):
            f = (t + 3) // 4
            row = [common.caption(real[t], f"clip {index}, frame {t}"),
                   common.caption(heat[t], f"{args.mode} head score"),
                   common.caption(tinted[t], f"mask: {int(mask[f].sum())} of {preset.grid[0] * preset.grid[1]} blocks")]
            canvas = Image.new("RGB", (3 * w240, h240 + STRIP))
            for col, tile in enumerate(row):
                canvas.paste(tile, (col * w240, 0))
            canvas.paste(bottom, (0, h240))
            frames.append(canvas)
        common.save_frames(frames, out_dir / f"clip_{index:07d}.mp4")
        frames[common.FRAME].save(out_dir / f"clip_{index:07d}_frame{common.FRAME}.png")
        print(f"[visualization] {args.mode} clip {index}: scores {float(scores.min()):.3f}..{float(scores.max()):.3f}, "
              f"mask {int(mask.sum())} of {mask.numel()} blocks; saved {out_dir / f'clip_{index:07d}.mp4'}", flush=True)


if __name__ == "__main__":
    main()
