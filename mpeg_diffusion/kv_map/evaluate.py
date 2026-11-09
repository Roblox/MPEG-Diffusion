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

"""Score a fitted set of K/V maps on held-out clips: how close is the mapped K/V to the native K/V of the other
resolution? This is the check behind the README's "up V centered cosine on held-out clips" numbers.

For each held-out clip it encodes the bidirectional Wan model at 480 and at the bilinear-downsampled 240 (the
fit's own encode, ``common.encode_pair``), maps each resolution's K and V to the other with

  fitted   the maps in --fit_dir (``fit_one_map.py`` / ``fit_rank_map.py`` output, or a ``generate_data.py`` output
           dir; ``kv_map_type`` and ``--kv_map_rank`` as in training), applied as the DiT applies them
  nearest, mean   480 -> 240: the top-left token of each 2x2 block, the 2x2 average
  repeat          240 -> 480: each token copied to its four children (the average/copy start of training)

and scores every block against the native K/V: raw cosine, centered cosine (over the token axis; the number to
read, because K and V share a large offset that makes raw cosine sit near 0.9 for unrelated tokens), MSE and norm
ratio, averaged over clips, then blocks. The held-out clips follow the fit clips (``--fit_clips`` of them, 50 by
default, as ``generate_data.py``), so the two sets are disjoint; clips whose source or frames the fit used are
rejected when the fit dir has an ``accepted_splits.json``.

Writes ``results.json`` / ``results_240_to_480.json`` and ``kv_centered_cosine.png`` /
``kv_centered_cosine_240_to_480.png`` to --out_dir (default <fit_dir>/eval_t<timestep>), and prints the
mean centered cosine of K and V per map.

1.3B, the maps fitted at all timesteps, scored on the clean encode and on noised ones:
  python -m mpeg_diffusion.kv_map.evaluate --model 1.3b --fit_dir work/wan_1_3b/kv_fit_all_t --timestep 0
  python -m mpeg_diffusion.kv_map.evaluate --model 1.3b --fit_dir work/wan_1_3b/kv_fit_all_t --timestep 600
14B (--model 14b, the default, sets the model id, 704x1280 and the rank-1024 K/V map):
  python -m mpeg_diffusion.kv_map.evaluate --fit_dir work/wan14b_720/formal_train/kv_fit_r1024 --timestep 0
  On one 183 GB GPU the 14B run scores the 480 -> 240 maps and then runs out of memory in the 240 -> 480
  direction (the 40 blocks' K/V at both resolutions, the mapped copy and the model need more than 183 GB; seen
  with --num_clips 1).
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
from ..kv_maps import KVMaps
from ..wan.pipeline import load_mpeg_pipeline
from .common import NUM_FRAMES, KVCapture, encode_pair, iterate_split, pack_2x2, unpack_2x2

METRICS = ["raw_cosine", "centered_cosine", "mse", "norm_ratio"]


def nearest_tokens(kv, frames, height, width):
    """Subsample a 480 token cache onto the 240 grid, nearest neighbour."""
    batch, _, heads, dim = kv.shape
    grid = kv.reshape(batch, frames, height, width, heads, dim)[:, :, ::2, ::2]
    return grid.reshape(batch, -1, heads, dim)


def mean_tokens(kv, frames, height, width):
    """Average each 2x2 block of the 480 grid into one 240 token (in float32)."""
    batch, _, heads, dim = kv.shape
    grid = kv.reshape(batch, frames, height // 2, 2, width // 2, 2, heads, dim)
    return grid.float().mean((3, 5)).to(kv.dtype).reshape(batch, -1, heads, dim)


def repeat_tokens(kv, frames, height, width):
    """Repeat each 240 token into its four neighbors on the given 480 grid."""
    tiles = kv.unsqueeze(2).expand(-1, -1, 4, -1, -1)
    return unpack_2x2(tiles, frames, height, width)


def fixed_kernel(kernel):
    """A mapper with ``FittedMaps``'s call signature; height/width always name the 480 grid."""
    def apply(keys, values, frames, height, width):
        return ([kernel(k, frames, height, width) for k in keys],
                [kernel(v, frames, height, width) for v in values])
    return apply


class FittedMaps:
    """The fitted ``KVMaps`` of every block, applied in one direction (``480``: down, ``240``: up)."""

    def __init__(self, maps, source_res, blocks):
        self.maps, self.source_res, self.blocks = maps, source_res, blocks

    @torch.no_grad()
    def __call__(self, keys, values, frames, height, width):
        def apply(tensors, kind):
            out = []
            for position, kv in enumerate(tensors):
                maps = self.maps[self.blocks[position]]
                batch, _, heads, dim = kv.shape
                if self.source_res == 480:
                    tiles = pack_2x2(kv, frames, height, width).flatten(3)  # [b, n, 4, heads * dim]
                    out.append(maps.down(tiles, kind).unflatten(-1, (heads, dim)))
                else:
                    tiles = maps.up(kv.flatten(2), kind).unflatten(-1, (heads, dim))  # [b, n, 4, heads, dim]
                    out.append(unpack_2x2(tiles, frames, height, width))
            return out
        return apply(keys, "key"), apply(values, "value")


def compare_kv(label, kv_a, kv_b):
    """Per-block mean token cosine between two caches on the same token grid.

    K and V share a large DC direction, so raw cosine sits near 0.9 even for
    tokens carrying unrelated content and cannot rank kernels. Centering over the
    token axis removes that offset, so ``centered`` is the number to read.
    """
    cosine = torch.nn.functional.cosine_similarity
    scores = []
    for block, (a, b) in enumerate(zip(kv_a, kv_b)):
        assert a.shape == b.shape, (
            f"block {block}: {tuple(a.shape)} vs {tuple(b.shape)}"
        )
        a, b = a.flatten(2).float(), b.flatten(2).float()
        raw = cosine(a, b, dim=-1).mean().item()
        centered = cosine(
            a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True), dim=-1
        ).mean().item()
        mse = (a - b).square().mean().item()
        norm_ratio = (a.norm(dim=-1).mean() / b.norm(dim=-1).mean().clamp_min(1e-12)).item()
        scores.append((raw, centered, mse, norm_ratio))
        print(f"[{label}] block {block:2d}  raw {raw:.4f}  centered {centered:.4f}  "
              f"mse {mse:.6g}  norm_ratio {norm_ratio:.4f}")
    raw_mean = sum(score[0] for score in scores) / len(scores)
    centered_mean = sum(score[1] for score in scores) / len(scores)
    print(
        f"[{label}] mean over {len(scores)} blocks  "
        f"raw {raw_mean:.4f}  centered {centered_mean:.4f}"
    )
    return scores


def average_scores(label, per_clip):
    """Mean each block's cosine over clips, then over blocks."""
    per_block = torch.tensor(per_clip).mean(0)  # (clips, blocks, metrics) -> (blocks, metrics)
    for block, (raw, centered, mse, norm_ratio) in enumerate(per_block.tolist()):
        print(
            f"[{label} over {len(per_clip)} clips] block {block:2d}  "
            f"raw {raw:.4f}  centered {centered:.4f}  mse {mse:.6g}  norm_ratio {norm_ratio:.4f}"
        )
    raw, centered, mse, norm_ratio = per_block.mean(0).tolist()
    print(
        f"[{label} over {len(per_clip)} clips] all blocks  "
        f"raw {raw:.4f}  centered {centered:.4f}  mse {mse:.6g}  norm_ratio {norm_ratio:.4f}"
    )


def save_cosine_graph(args, out_dir, map_from, map_to, all_keys, all_values, title):
    """Save the per-block centered-cosine PNG for one mapping direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
    styles = {
        "nearest": ("nearest", "tab:red", "o"),
        "mean": ("2x2 mean", "tab:orange", "s"),
        "repeat": ("2x2 repeat", "tab:red", "o"),
        "fitted": ("fitted", "tab:green", "D"),
    }
    for axis, kind, scores in zip(axes, ("KEY", "VALUE"), (all_keys, all_values)):
        for name, (label, color, marker) in styles.items():
            if name in scores:
                centered = torch.tensor(scores[name]).mean(0)[:, 1].tolist()
                axis.plot(centered, label=label, color=color, marker=marker, markersize=4)
        axis.set_title(f"{kind} — centered cosine vs native {map_to}")
        axis.set_xlabel("transformer block")
        axis.set_ylim(min(0, axis.get_ylim()[0]), 1)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("centered cosine")
    axes[1].legend()
    fig.suptitle(f"{title}\n{map_from} K/V mapped to {map_to} · "
                 f"{args.fit_clips} fit clips, {args.num_clips} held-out evaluation clips")
    fig.tight_layout()
    suffix = "_240_to_480" if map_from == 240 else ""
    path = out_dir / f"kv_centered_cosine{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"[output] {path}")


def load_fit_audit(fit_dir):
    """The sources and frame hashes ``generate_data.py`` fitted on, if it recorded them."""
    path = Path(fit_dir) / "accepted_splits.json"
    if not path.exists():
        return (set(), set())
    clips = json.loads(path.read_text())["train"]
    return ({clip["source_id"] for clip in clips}, {clip["frame_sha256"] for clip in clips})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--fit_dir", required=True, help="the fitted maps: linear_weights.pt and "
                        "linear_240_to_480_weights.pt (fit_one_map.py / fit_rank_map.py / generate_data.py output)")
    parser.add_argument("--data_path", default=os.environ.get("DATA_PATH"), help="default: $DATA_PATH")
    parser.add_argument("--fit_clips", type=int, default=50, help="clips the fit used; the held-out ones follow")
    parser.add_argument("--num_clips", type=int, default=50, help="held-out clips to score")
    parser.add_argument("--timestep", type=int, default=0, help="diffusion timestep in [0, 1000]; 0 = clean")
    parser.add_argument("--model_id", default=None, help="default: the --model preset's")
    parser.add_argument("--kv_map_type", default=None, choices=("linear", "average_delta"),
                        help="default: the --model preset's")
    parser.add_argument("--kv_map_rank", type=int, default=None,
                        help="average_delta only: the fit's rank; default: the preset's with its type")
    parser.add_argument("--height", type=int, default=None, help="the 480 height; default: the --model preset's")
    parser.add_argument("--width", type=int, default=None, help="the 480 width; default: the --model preset's")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", default=None, help="default: <fit_dir>/eval_t<timestep>")
    args = parser.parse_args()
    preset = load_preset(args.model)
    if args.kv_map_type is None or args.kv_map_type == preset.kv_map_type:
        fill_from_preset(args, preset, kv_map_type="kv_map_type", kv_map_rank="kv_map_rank")
    fill_from_preset(args, preset, model_id="model_id", height="height", width="width")
    if args.num_clips < 1 or not 0 <= args.timestep <= 1000:
        parser.error("num_clips must be positive; timestep must be in [0, 1000]")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = Path(args.out_dir or Path(args.fit_dir) / f"eval_t{args.timestep}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))

    pipe = load_mpeg_pipeline(torch_dtype=torch.bfloat16, device="cuda", model_id=args.model_id,
                              kv_maps=True, kv_maps_init=args.fit_dir, kv_map_type=args.kv_map_type,
                              kv_map_rank=args.kv_map_rank)
    prompt_unit = WanVideoUnit_PromptEmbedder()
    capture = KVCapture(pipe.dit)
    maps = [block.self_attn.kv_maps.float() for block in pipe.dit.blocks]  # fp32 maps, as the fit and training use
    assert all(isinstance(m, KVMaps) for m in maps)
    blocks = list(range(len(maps)))
    dataset = VideoClipDataset(args.data_path, args.height, args.width, NUM_FRAMES, validation=True)
    assert len(dataset) >= args.fit_clips + args.num_clips, (
        f"only {len(dataset)} eval clips for {args.fit_clips} fit + {args.num_clips} held-out"
    )
    grid = ((NUM_FRAMES - 1) // 4 + 1, args.height // 16, args.width // 16)  # 480 token grid
    audit = {"train": [], "evaluation": []}
    seen = load_fit_audit(args.fit_dir)
    print(f"[encode] bidirectional Wan at t={args.timestep} at 480p and bilinear-downsampled 240p")

    mappers = {
        480: {"nearest": fixed_kernel(nearest_tokens), "mean": fixed_kernel(mean_tokens),
              "fitted": FittedMaps(maps, 480, blocks)},
        240: {"repeat": fixed_kernel(repeat_tokens), "fitted": FittedMaps(maps, 240, blocks)},
    }
    scores = {res: {kind: {name: [] for name in mappers[res]} for kind in ("key", "value")} for res in (480, 240)}
    split = iterate_split(dataset, "evaluation", args.fit_clips, args.num_clips, audit, seen, out_dir)
    for i, (video, prompt) in enumerate(split):
        keys480, values480, keys240, values240 = encode_pair(
            pipe, prompt_unit, capture, video.cuda(), prompt, args.height, args.timestep,
            noise_seed=args.fit_clips + i)
        streams = {480: (keys480, values480, keys240, values240), 240: (keys240, values240, keys480, values480)}
        for res, (source_keys, source_values, target_keys, target_values) in streams.items():
            other = 240 if res == 480 else 480
            for name, mapper in mappers[res].items():
                mapped_keys, mapped_values = mapper(source_keys, source_values, *grid)
                scores[res]["key"][name].append(
                    compare_kv(f"clip {i} {res}->{other} {name} key", mapped_keys, target_keys))
                scores[res]["value"][name].append(
                    compare_kv(f"clip {i} {res}->{other} {name} value", mapped_values, target_values))

    model_name = args.model_id.split("/")[-1]
    title = (f"{model_name} bidirectional · clean t=0" if args.timestep == 0 else
             f"{model_name} bidirectional · t={args.timestep} (sigma={args.timestep / 1000:g}), linked 480/240 noise")
    summary = {}
    for res in (480, 240):
        other = 240 if res == 480 else 480
        for name in mappers[res]:
            average_scores(f"{res}->{other} {name} key", scores[res]["key"][name])
            average_scores(f"{res}->{other} {name} value", scores[res]["value"][name])
        results = {"metric_order": METRICS, "per_clip": scores[res], "averages": {}}
        for kind, per_mapper in scores[res].items():
            results["averages"][kind] = {}
            for name, values in per_mapper.items():
                values = torch.tensor(values, dtype=torch.float64)
                assert torch.isfinite(values).all()
                results["averages"][kind][name] = dict(zip(METRICS, values.mean((0, 1)).tolist()))
        suffix = "_240_to_480" if res == 240 else ""
        (out_dir / f"results{suffix}.json").write_text(json.dumps(results, indent=2))
        save_cosine_graph(args, out_dir, res, other, scores[res]["key"], scores[res]["value"], title)
        summary[f"{res}->{other}"] = {
            name: (results["averages"]["key"][name]["centered_cosine"],
                   results["averages"]["value"][name]["centered_cosine"])
            for name in mappers[res]
        }

    print(f"\n[summary] mean centered cosine over {args.num_clips} held-out clips and {capture.num_blocks} blocks "
          "(K / V)")
    for direction, per_mapper in summary.items():
        for name, (key_cos, value_cos) in per_mapper.items():
            print(f"  {direction:<9} {name:<12} K {key_cos:.4f}   V {value_cos:.4f}")


if __name__ == "__main__":
    main()
