#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 2. The for_training head on the base Wan model: each latent frame's top 25% of blocks by the clip's clean
#    high-res latent, the masks the mixer (step 3) and the DiT (step 4) train on -> $OUT/hr_predictor/for_training/,
#    its masks on held-out clips -> $OUT/hr_predictor/vis/for_training/.
#    First the clip caches it trains on, encoded from DATA_PATH (~3 h on 8 GPUs for 30000 clips; clips already
#    encoded are skipped): $MIXER_CACHE, and the held-out clips' $MIXER_CACHE_VAL for step 3's validation. Then
#    make_split.py's train / eval split of the cache -> $SPLIT. HEAD_ARGS: more train.py arguments (as step 5).
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
need_data

for i in $(seq 0 $((NUM_GPUS - 1))); do
  on_gpu python -m mpeg_diffusion.mixer.create_training_data --model "$MODEL" \
    ${NUM_CLIPS:+--num_clips "$NUM_CLIPS"} --out_dir "$MIXER_CACHE" --shard "$i" --num_shards "$NUM_GPUS"
done
gpu_wait
python -m mpeg_diffusion.mixer.create_training_data --model "$MODEL" --validation --num_clips 100 \
  --out_dir "$MIXER_CACHE_VAL"
[ -f "$SPLIT" ] || python -m mpeg_diffusion.hr_predictor.make_split --model "$MODEL" --cache_dir "$MIXER_CACHE" --split "$SPLIT"

export HF_HUB_OFFLINE=1
# shellcheck disable=SC2086  # HEAD_ARGS: several words
python -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" -m mpeg_diffusion.hr_predictor.train \
  --model "$MODEL" --cache_dir "$MIXER_CACHE" --split "$SPLIT" --mode for_training --out_dir "$OUT/hr_predictor/for_training" ${HEAD_ARGS:-}

python -m mpeg_diffusion.hr_predictor.visualization --model "$MODEL" --cache_dir "$MIXER_CACHE" --split "$SPLIT" \
  --mode for_training --head "$OUT/hr_predictor/for_training/head.safetensors" --out_dir "$OUT/hr_predictor/vis"
