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

"""Pre-encode --data_path's clips (clips.py) into the files the mixer trains on, one file per clip:

  latent_480    [16, 21, 60, 104]  the 480x832 encode
  latent_240    [16, 21, 30, 52]   the encode of the same clip downsampled 2x

Both latents come out of the pipeline's own ``HighLowResEncodeUnit`` -- the unit that feeds DiT training -- so the
cache matches it. The encode is untiled, as in DiT training. Each file's metadata holds the clip index. Files are
written aside and renamed, so a killed run leaves no half-written file. Clips already encoded are skipped.

Run one process per GPU from the repo root (~30k clips; the encode alone took about 2 h on 8 GPUs; the cache is
~5 MB a clip at 480, so ~150 GB for 30000 clips: it needs a big disk, $WORKDIR by default):
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i python -m mpeg_diffusion.mixer.create_training_data --model 14b \
        --data_path data/openhumanvid --out_dir work/mixer_cache --num_clips 30000 --shard $i --num_shards 8 &
  done; wait

``--validation`` encodes the held-out clips instead, for train.py's ``--val_cache_dir``:
  python -m mpeg_diffusion.mixer.create_training_data --model 14b --data_path data/openhumanvid --validation \
      --num_clips 100 --out_dir work/mixer_cache_val
"""

import argparse
import os
import time
from pathlib import Path

import torch
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from safetensors.torch import save_file

from ..clips import VideoClipDataset
from ..config import add_model_argument, fill_from_preset, load_preset
from ..runtime import work_dir
from ..wan.pipeline import HighLowResEncodeUnit

SHARD_SIZE = 1000  # cache files per directory
MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"  # only its VAE is used: the same for the 1.3B and the 14B
NUM_FRAMES = 81
NUM_WORKERS = 8  # clip-fetch workers; the video decode dominates
TILING = dict(tiled=False, tile_size=(30, 52), tile_stride=(15, 26))  # untiled, as DiT training encodes


def first_item(batch):
    """The data loader's collate function: the one sample of a batch of one. At module level, not a lambda, because
    Python 3.14's default start method for loader workers (forkserver) pickles it."""
    return batch[0]


def clip_path(out_dir, index):
    return Path(out_dir) / f"{index // SHARD_SIZE:04d}" / f"{index:07d}.safetensors"


def build_encoder(model_id, device, dtype):
    """VAE-only pipeline plus the high/low-res input unit -- the exact 480/240 encode DiT training uses."""
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype, device=device,
        model_configs=[ModelConfig(model_id=model_id, origin_file_pattern="Wan2.1_VAE.pth")],
    )
    # unit.process() adds noise at timesteps[0] to build its unused `latents` output; ours is zero anyway.
    pipe.scheduler.set_timesteps(1, shift=5.0)
    return pipe, HighLowResEncodeUnit()


def encode(pipe, unit, frames, tiling):
    """``(latent_480, latent_240)`` of one clip, channels-first and without the batch axis."""
    width, height = frames[0].size
    noise = torch.zeros(1, pipe.vae.z_dim, (len(frames) - 1) // 4 + 1, height // 8, width // 8,
                        dtype=pipe.torch_dtype, device=pipe.device)
    out = unit.process(pipe, input_video=frames, noise=noise, **tiling)
    return out["input_latents"][0], out["input_latents_lr"][0]


def write(path, latent_480, latent_240, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"latent_480": latent_480.cpu(), "latent_240": latent_240.cpu()}
    save_file(tensors, f"{path}.part", metadata=metadata)
    os.replace(f"{path}.part", path)


def main():
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
    parser.add_argument("--out_dir", default=str(work_dir() / "mixer_cache"))
    parser.add_argument("--data_path", default=os.environ.get("DATA_PATH"), help="default: $DATA_PATH")
    parser.add_argument("--num_clips", type=int, default=30000)
    parser.add_argument("--shard", type=int, default=0, help="this process's slice of the clips")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--height", type=int, default=None, help="default: the --model preset's")
    parser.add_argument("--width", type=int, default=None, help="default: the --model preset's")
    parser.add_argument("--validation", action="store_true",
                        help="encode the held-out clips, for train.py --val_cache_dir")
    args = parser.parse_args()
    fill_from_preset(args, load_preset(args.model), height="height", width="width")

    dataset = VideoClipDataset(args.data_path, args.height, args.width, NUM_FRAMES, args.validation)
    indices = list(range(min(args.num_clips, len(dataset))))[args.shard::args.num_shards]
    todo = [i for i in indices if not clip_path(args.out_dir, i).exists()]
    print(f"[create_training_data] shard {args.shard}/{args.num_shards}: {len(todo)} of {len(indices)} clips to "
          f"encode ({len(dataset)} in the dataset) -> {args.out_dir}", flush=True)
    if not todo:
        return
    pipe, unit = build_encoder(MODEL_ID, "cuda", torch.bfloat16)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, todo), batch_size=1, num_workers=NUM_WORKERS,
        collate_fn=first_item,
    )
    start = time.time()
    for done, sample in enumerate(loader, start=1):
        index = todo[done - 1]
        latent_480, latent_240 = encode(pipe, unit, sample["video"], TILING)
        write(clip_path(args.out_dir, index), latent_480, latent_240, {"index": str(index), "tiled": "False"})
        if done % 50 == 0 or done == len(todo):
            rate = done / (time.time() - start)
            print(f"[create_training_data] shard {args.shard}: {done}/{len(todo)} at {rate:.2f} clip/s, "
                  f"{(len(todo) - done) / max(rate, 1e-6) / 60:.0f} min left", flush=True)
    print(f"[create_training_data] shard {args.shard} done in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
