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

"""Fit the 480<->240 K/V maps' normal equations on clean bidirectional Wan 2.1 encodes.

Fit clips come from --data_path's held-out clips, disjoint by source ID and decoded-frame hash. The full-channel
ridge maps are fitted in both directions and saved as ``linear_weights.pt`` (480 -> 240) and
``linear_240_to_480_weights.pt``. ``--save_stats`` also saves the normal equations (``stats_480_to_240.pt``,
``stats_240_to_480.pt``), which ``fit_one_map.py`` / ``fit_rank_map.py`` pool over timesteps. When the run is done it
writes an empty ``done`` file, so a rerun can tell a finished output folder from an interrupted one. K is captured
after ``norm_k`` and before RoPE; V as projected.

``--timestep t`` (default 0 = clean) instead encodes x_t = (1 - s) x_0 + s * noise
with s = t / 1000, using the pipeline's linked noise: the 240 noise is 2x the 2x2
average of the 480 noise, and the 480 noise is seeded by the clip's dataset index,
so every timestep sees the same draw per clip.

Run from the repo root (--data_path as in clips.py; --model sets the model id and --height / --width by default):
  python -m mpeg_diffusion.kv_map.generate_data --model 1.3b --data_path data/openhumanvid --fit_clips 50 \
      --out_dir work/kv_fit
Score the result on held-out clips with ``python -m mpeg_diffusion.kv_map.evaluate`` (see its docstring).
"""

import argparse
import json
import os
import random
from pathlib import Path

import torch
from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder

from ..clips import VideoClipDataset
from ..config import add_model_argument, fill_from_preset, load_preset
from ..runtime import work_dir
from ..wan.pipeline import load_mpeg_pipeline
from .common import NUM_FRAMES, KVCapture, LinearKVMap, encode_pair, iterate_split

DONE_MARKER = "done"


def save_linear_weights(args, out_dir, name, model, grid_shape, head_shape):
    """Save fitted weights and the metadata needed to interpret them."""
    if model.source_res == 240:
        name = f"{name}_240_to_480"
    path = out_dir / f"{name}_weights.pt"
    frames, height, width = grid_shape
    grids = {480: grid_shape, 240: (frames, height // 2, width // 2)}
    token_layout = "head, feature"
    layouts = {240: token_layout, 480: f"2x2 row-major neighbor, {token_layout}"}
    torch.save({
        "weights": {key: weight.detach().float().cpu() for key, weight in model.weights.items()},
        "per_head": False,
        "fit_clips": args.fit_clips,
        "ridge": args.ridge,
        "latent_source": "pixel_vae",
        "split_manifest": None,
        "grid_shape": grid_shape,  # Legacy field: always the 480 grid.
        "source_res": model.source_res,
        "target_res": model.target_res,
        "source_grid_shape": grids[model.source_res],
        "target_grid_shape": grids[model.target_res],
        "heads": head_shape[0],
        "head_dim": head_shape[1],
        "checkpoint": {"model_id": args.model_id, "blocks": args.blocks, "network": "bidirectional (DiffSynth)",
                       "timestep": args.timestep, "data_path": args.data_path,
                       "noise": "none" if args.timestep == 0 else
                                "480: N(0, I) seeded by dataset index; 240: 2x its 2x2 average"},
        "input_layout": layouts[model.source_res],
        "output_layout": layouts[model.target_res],
        "neighbor_order": ("top_left", "top_right", "bottom_left", "bottom_right"),
    }, path)
    print(f"[weights] {path}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--data_path", default=os.environ.get("DATA_PATH"), help="default: $DATA_PATH")
    parser.add_argument("--fit_clips", type=int, default=50)
    parser.add_argument("--ridge", type=float, default=1e-6,
                        help="ridge on the normal equations, relative to the mean diagonal")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default=str(work_dir() / "kv_fit"))
    parser.add_argument("--timestep", type=int, default=0, help="diffusion timestep in [0, 1000]; 0 = clean")
    parser.add_argument("--save_stats", action="store_true",
                        help="also save the full-channel normal equations (X^T X, X^T Y) of both directions")
    parser.add_argument("--model_id", default=None, help="default: the --model preset's")
    parser.add_argument("--blocks", type=int, nargs="+", default=None,
                        help="only these blocks (14B: all 40 do not fit one GPU); outputs index them by position")
    parser.add_argument("--height", type=int, default=None, help="the 480 height; default: the --model preset's")
    parser.add_argument("--width", type=int, default=None, help="the 480 width; default: the --model preset's")
    args = parser.parse_args()
    fill_from_preset(args, load_preset(args.model), model_id="model_id", height="height", width="width")
    if args.fit_clips < 1 or args.ridge < 0:
        parser.error("fit_clips must be positive; ridge must be nonnegative")
    if not 0 <= args.timestep <= 1000:
        parser.error("timestep must be in [0, 1000]")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / DONE_MARKER).unlink(missing_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    pipe = load_mpeg_pipeline(torch_dtype=torch.bfloat16, device="cuda", model_id=args.model_id)
    prompt_unit = WanVideoUnit_PromptEmbedder()
    capture = KVCapture(pipe.dit, args.blocks)
    dataset = VideoClipDataset(args.data_path, args.height, args.width, NUM_FRAMES, validation=True)
    assert len(dataset) >= args.fit_clips, f"only {len(dataset)} eval clips for {args.fit_clips} fit clips"
    grid = ((NUM_FRAMES - 1) // 4 + 1, args.height // 16, args.width // 16)  # 480 token grid
    audit = {"train": [], "evaluation": []}
    seen = (set(), set())
    print(f"[encode] bidirectional Wan at t={args.timestep} at 480p and bilinear-downsampled 240p")

    fitters = {480: LinearKVMap(480, 240), 240: LinearKVMap(240, 480)}
    head_shape = None
    for i, (video, prompt) in enumerate(iterate_split(dataset, "train", 0, args.fit_clips, audit, seen, out_dir)):
        keys480, values480, keys240, values240 = encode_pair(
            pipe, prompt_unit, capture, video.cuda(), prompt, args.height, args.timestep, noise_seed=i)
        head_shape = tuple(keys480[0].shape[-2:])
        fitters[480].fit_clip(keys480, values480, keys240, values240, *grid)
        fitters[240].fit_clip(keys240, values240, keys480, values480, *grid)
        print(f"[fit] clip {i} folded in", flush=True)

    if args.save_stats:
        for res, other in ((480, 240), (240, 480)):
            model = fitters[res]
            path = out_dir / f"stats_{res}_to_{other}.pt"
            torch.save({"gram": {key: value.cpu() for key, value in model.gram.items()},
                        "cross": {key: value.cpu() for key, value in model.cross.items()},
                        "timestep": args.timestep, "ridge": args.ridge, "fit_clips": args.fit_clips}, path)
            print(f"[stats] {path}", flush=True)

    for model in fitters.values():
        model.solve(args.ridge)
        model.weights = {key: weight.float() for key, weight in model.weights.items()}
        model.gram.clear()
        model.cross.clear()
        save_linear_weights(args, out_dir, "linear", model, grid, head_shape)
    (out_dir / DONE_MARKER).touch()


if __name__ == "__main__":
    main()
