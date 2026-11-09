#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 1. The high<->low-res K/V maps on the base Wan model, one map per block and K / V shared by every timestep
#    -> $OUT/$KV_FIT. generate_data.py reads the --model preset (size, model id) and the clips at DATA_PATH (env.sh).
#    1.3b: the full linear maps (fit_one_map.py), one timestep per GPU.
#    14b: average/copy + the best rank-$PRESET_KV_MAP_RANK correction (fit_rank_map.py); all 40 blocks do not fit one GPU, so
#    each timestep runs as 8 groups of 5 blocks (every 8th), one group per GPU. generate_data.py writes a `done` file
#    last, so a statistics folder with one is skipped and a rerun picks up where one stopped.
#    Check the fit on held-out clips afterwards: python -m mpeg_diffusion.kv_map.evaluate (its docstring).
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
need_data
F=mpeg_diffusion.kv_map

# The fit's normal equations at 6 timesteps
if [ "$MODEL" = 1.3b ]; then
  for t in 0 200 400 600 800 1000; do
    [ -f "$STATS/kv_stats_t$t/done" ] && continue
    on_gpu python -m $F.generate_data --model "$MODEL" --timestep $t --save_stats --out_dir "$STATS/kv_stats_t$t"
  done
  gpu_wait

  python -m $F.fit_one_map --stats_dir "$STATS/kv_stats_t{t}" --out_dir "$OUT/$KV_FIT"
else
  for t in 0 200 400 600 800 1000; do
    for g in $(seq 0 7); do
      [ -f "$STATS/t$t/g$g/done" ] && continue
      # shellcheck disable=SC2046  # one word per block
      on_gpu python -m $F.generate_data --model "$MODEL" --blocks $(seq "$g" 8 39) \
        --timestep $t --save_stats --out_dir "$STATS/t$t/g$g"
    done
  done
  gpu_wait

  # 160 maps over the GPUs, then merged
  rm -rf "${STATS:?}/fit_r$PRESET_KV_MAP_RANK"
  for g in $(seq 0 $((NUM_GPUS - 1))); do
    on_gpu python -m $F.fit_rank_map --stats_dir "$STATS" --rank "$PRESET_KV_MAP_RANK" \
      --part_dir "$STATS/fit_r$PRESET_KV_MAP_RANK" --shard "$g" --num_shards "$NUM_GPUS"
  done
  gpu_wait
  python -m $F.fit_rank_map --stats_dir "$STATS" --rank "$PRESET_KV_MAP_RANK" \
    --part_dir "$STATS/fit_r$PRESET_KV_MAP_RANK" --merge \
    --out_dir "$OUT/$KV_FIT"
fi
