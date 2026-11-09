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

"""Step 1's K/V maps for MODEL=14b (scripts/1_fit_kv_map.sh): fit_one_map.py's one map for all timesteps, cut to
its best rank-r correction.

Reads the normal equations generate_data.py --blocks ... --save_stats wrote in {stats_dir}/t{t}/g{g} (each a few
blocks, listed in its run_args.json). Per direction, K / V and block it pools the timesteps exactly as fit_one_map.py
(its ridge_terms and pooled Cholesky solve) into Delta, the correction of the exact average/copy A, then keeps Delta's
best rank-r part in the pooled data metric: Delta V_r V_r^T, V_r the top r right singular vectors of L^T Delta, L the
pooled Gram's Cholesky factor. That is kv_maps.AverageDelta's {"a": Delta V_r [n_in, r], "b": V_r^T [r, n_out]}
(y = A(x) + x a b), saved in the linear_weights.pt / linear_240_to_480_weights.pt format load_fitted_kv_maps reads with
kv_map_type average_delta. "captured" is the share of ||L^T Delta||^2 the rank-r part keeps.

  --shard i --num_shards n   fit every n-th map on one GPU -> {part_dir}/part{i}.pt
  --merge                    the parts -> {out_dir}/linear_weights.pt, linear_240_to_480_weights.pt, captured.json
                             (the groups' blocks may be any set of block ids; the maps are keyed by block id. Only a
                             set that covers every block of the model loads with load_fitted_kv_maps)
"""

import argparse
import json
import time
from pathlib import Path

import torch

from .fit_one_map import FILES, STATS, ridge_terms

KINDS = ("key", "value")


def groups(stats_dir, timesteps):
    """[(group name, blocks)], the same at every timestep, and the model id."""
    found = {}
    for t in timesteps:
        found[t] = {g.name: {key: json.loads((g / "run_args.json").read_text())[key] for key in ("model_id", "blocks")}
                    for g in sorted(Path(stats_dir, f"t{t}").glob("g*"))}
    first = found[timesteps[0]]
    assert first and all(found[t] == first for t in timesteps), f"{stats_dir}: groups differ between timesteps"
    model_ids = {info["model_id"] for info in first.values()}
    assert len(model_ids) == 1, model_ids
    return [(name, info["blocks"]) for name, info in first.items()], model_ids.pop()


def jobs(stats_dir, timesteps):
    """[(direction, kind, block, group, position)], one per map."""
    out = []
    for name, blocks in groups(stats_dir, timesteps)[0]:
        for position, block in enumerate(blocks):
            out += [(direction, kind, block, name, position) for direction in STATS for kind in KINDS]
    return sorted(out)


@torch.no_grad()
def fit(stats_dir, timesteps, direction, kind, group, position, rank, device):
    stats = {t: torch.load(Path(stats_dir, f"t{t}", group, STATS[direction]), map_location="cpu", mmap=True)
             for t in timesteps}
    assert all(stats[t]["timestep"] == t for t in timesteps)
    terms = [ridge_terms(stats[t], direction, (kind, position), device) for t in timesteps]
    pooled = torch.linalg.cholesky(sum(w * gram for gram, _, w in terms))
    delta = torch.cholesky_solve(sum(w * target for _, target, w in terms), pooled)
    del terms
    b = pooled.T @ delta
    del pooled
    tall = b.shape[0] >= b.shape[1]
    values, vectors = torch.linalg.eigh(b.T @ b if tall else b @ b.T)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)[:, :rank]
    right = vectors if tall else b.T @ vectors / values[:rank].sqrt()
    captured = (values[:rank].sum() / values.sum()).item()
    return {"a": (delta @ right).float().cpu().contiguous(), "b": right.T.float().cpu().contiguous()}, captured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats_dir", required=True, help="generate_data.py outputs, {stats_dir}/t{t}/g{g}")
    parser.add_argument("--timesteps", type=int, nargs="+", default=[1000, 800, 600, 400, 200, 0])
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--part_dir", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--out_dir", help="--merge: the fit dir")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    part_dir = Path(args.part_dir)

    if not args.merge:
        part_dir.mkdir(parents=True, exist_ok=True)
        weights, captured = {}, {}
        todo = jobs(args.stats_dir, args.timesteps)[args.shard::args.num_shards]
        for i, (direction, kind, block, group, position) in enumerate(todo, start=1):
            start = time.time()
            weights[(direction, kind, block)], captured[f"{direction} {kind} {block}"] = fit(
                args.stats_dir, args.timesteps, direction, kind, group, position, args.rank, torch.device("cuda"))
            torch.cuda.empty_cache()
            print(f"[fit] {i}/{len(todo)} {direction} {kind} block {block:2d}: captured "
                  f"{captured[f'{direction} {kind} {block}']:.4f} ({time.time() - start:.0f}s)", flush=True)
        torch.save({"weights": weights, "captured": captured}, part_dir / f"part{args.shard}.pt")
        return

    group_list, model_id = groups(args.stats_dir, args.timesteps)
    block_ids = sorted(block for _, blocks in group_list for block in blocks)  # any set of blocks, not only 0..N-1
    assert len(set(block_ids)) == len(block_ids), f"{args.stats_dir}: a block is in two groups: {block_ids}"
    weights, captured = {}, {}
    for path in sorted(part_dir.glob("part*.pt")):
        part = torch.load(path, map_location="cpu", mmap=True)
        weights.update(part["weights"])
        captured.update(part["captured"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_group = Path(args.stats_dir, f"t{min(args.timesteps)}", group_list[0][0])
    for direction, name in FILES.items():
        meta = torch.load(first_group / name, map_location="cpu", mmap=True)  # generate_data.py's own fit: metadata
        payload = {key: value for key, value in meta.items() if key != "weights"}
        payload["weights"] = {(kind, block): w for (d, kind, block), w in weights.items() if d == direction}
        expected = {(kind, block) for kind in KINDS for block in block_ids}
        assert set(payload["weights"]) == expected, f"{direction}: {len(payload['weights'])} maps, not {len(expected)}"
        payload["checkpoint"] = {**meta["checkpoint"], "model_id": model_id, "timestep": args.timesteps,
                                 "fit": f"average_delta rank {args.rank}, one map for all timesteps "
                                        "(mpeg_diffusion/kv_map/fit_rank_map.py)"}
        torch.save(payload, out_dir / name)
        print(f"[weights] {out_dir / name}: {len(payload['weights'])} maps", flush=True)
    (out_dir / "captured.json").write_text(json.dumps(captured, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
