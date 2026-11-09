# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fit the 480<->240 K/V maps DiT training starts from: one map per block and K / V, shared by every timestep.

Reads the normal equations generate_data.py --save_stats wrote at each of --timesteps (X^T X and X^T Y of paired
480 / 240 K or V, float64) and fits W = A + Delta, with A the exact 2x2 average (480->240) / copy (240->480).
Delta minimizes sum_t ||X_t (Delta - D_t)||^2 / ||X_t D_t||^2, D_t being timestep t's own ridge correction, so
each timestep weighs the same however large its K / V are. Writes linear_weights.pt (480->240) and
linear_240_to_480_weights.pt, the format mpeg_diffusion/kv_maps.load_fitted_kv_maps reads, with the t=0
fit's metadata.

  python -m mpeg_diffusion.kv_map.fit_one_map --out_dir work/kv_fit_all_t
"""

import argparse
from pathlib import Path

import torch

from ..runtime import work_dir

STATS = {"480->240": "stats_480_to_240.pt", "240->480": "stats_240_to_480.pt"}
FILES = {"480->240": "linear_weights.pt", "240->480": "linear_240_to_480_weights.pt"}


def average_copy(direction, dim, device, dtype=torch.float64):
    """Exact 2x2 average (480->240) / copy (240->480) in LinearKVMap's (p h d) layout."""
    eye = torch.eye(dim, dtype=dtype, device=device)
    return eye.repeat(4, 1) / 4 if direction == "480->240" else eye.repeat(1, 4)


def ridge_terms(stats, direction, key, device):
    """One timestep: ridge Gram X^T X + lambda I, target X^T (Y - X A), and its weight 1 / ||X D||^2."""
    raw = stats["gram"][key].to(device)
    cross = stats["cross"][key].to(device)
    target = cross - raw @ average_copy(direction, min(cross.shape), device)
    gram = raw + stats["ridge"] * raw.diagonal().mean() * torch.eye(raw.shape[0], dtype=raw.dtype, device=device)
    chol = torch.linalg.cholesky(gram)
    b = chol.T @ torch.cholesky_solve(target, chol)
    return gram, target, 1 / b.square().sum()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, nargs="+", default=[1000, 800, 600, 400, 200, 0])
    parser.add_argument("--stats_dir", default=str(work_dir() / "kv_stats_t{t}"),
                        help="generate_data.py --save_stats output dir of timestep {t}")
    parser.add_argument("--out_dir", default=str(work_dir() / "kv_fit_all_t"))
    args = parser.parse_args()
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for direction, name in FILES.items():
        stats = {t: torch.load(Path(args.stats_dir.format(t=t)) / STATS[direction], map_location="cpu", mmap=True)
                 for t in args.timesteps}
        assert all(stats[t]["timestep"] == t for t in args.timesteps)
        meta = torch.load(Path(args.stats_dir.format(t=0)) / name, map_location="cpu", mmap=True)
        anchor = average_copy(direction, meta["heads"] * meta["head_dim"], "cpu", torch.float32)
        weights = {}
        for key in meta["weights"]:
            terms = [ridge_terms(stats[t], direction, key, device) for t in args.timesteps]
            pooled = torch.linalg.cholesky(sum(w * gram for gram, _, w in terms))
            delta = torch.cholesky_solve(sum(w * target for _, target, w in terms), pooled)
            weights[key] = anchor + delta.float().cpu()
        payload = {key: value for key, value in meta.items() if key != "weights"}
        payload["weights"] = weights
        payload["checkpoint"] = {**meta["checkpoint"], "fit": "one map for all timesteps (fit_one_map.py)",
                                 "timestep": args.timesteps}
        torch.save(payload, out_dir / name)
        print(f"[weights] {out_dir / name}: {len(weights)} maps", flush=True)


if __name__ == "__main__":
    main()
