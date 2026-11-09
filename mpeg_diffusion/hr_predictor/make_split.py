# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fixed-seed train / eval split of the clip-cache clips, with their captions -> --split
(default $WORKDIR/hr_predictor/split.json).

Eval: clips 0, 5000, 10000, 15000, 20000 (common.EVAL_CLIPS) plus random others, 100 in total. Train: 3000 random
clips from the rest. Both come from one seeded permutation of every cached index; clips whose source is known to have
fewer than 81 frames are skipped. scripts/2_train_hr_predictor_for_training.sh runs it once the cache is built:
  python -m mpeg_diffusion.hr_predictor.make_split --model 14b --cache_dir <cache> --split <split.json>
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ..config import load_preset
from . import common


def main():
    parser = argparse.ArgumentParser()
    common.add_run_arguments(parser)
    parser.add_argument("--data_path", default=os.environ.get("DATA_PATH"), help="default: $DATA_PATH")
    parser.add_argument("--n_train", type=int, default=3000)
    parser.add_argument("--n_eval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    preset = load_preset(args.model)
    cached = sorted(int(p.stem) for p in Path(args.cache_dir).glob("*/*.safetensors"))
    fixed = [i for i in common.EVAL_CLIPS if i in set(cached)]
    rest = np.random.default_rng(args.seed).permutation([i for i in cached if i not in fixed]).tolist()
    need = args.n_train + args.n_eval - len(fixed)
    candidates = rest[:need + 200]
    meta = common.captions(fixed + candidates, preset, args.data_path)
    short = [i for i in fixed + candidates if meta[i][1] is not None and meta[i][1] < common.T]
    ok = [i for i in candidates if i not in short]
    eval_clips = [i for i in fixed if i not in short] + ok[:args.n_eval - len(fixed)]
    train_clips = ok[args.n_eval - len(fixed):need]
    assert len(train_clips) == args.n_train and not set(train_clips) & set(eval_clips), (
        f"{len(cached)} cached clips: too few for {args.n_train} train + {args.n_eval} eval")
    split = {
        "seed": args.seed, "cached": len(cached), "skipped_short": short,
        "train": train_clips, "eval": eval_clips,
        "captions": {str(i): meta[i][0] for i in eval_clips + train_clips},
        "source_frames": {str(i): meta[i][1] for i in eval_clips + train_clips},
    }
    split_path = Path(args.split)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(json.dumps(split, indent=1))
    print(f"[make_split] {len(cached)} cached clips; train {len(train_clips)}, eval {len(eval_clips)}, "
          f"skipped short {len(short)}; saved {split_path}")


if __name__ == "__main__":
    main()
