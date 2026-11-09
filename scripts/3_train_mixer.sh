#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 3. The mixer, on each frame's top 25% of blocks by step 2's for_training head,
#    starting from and training along mixed-res-dit's pretrained upscaler (checkpoints/resizer/wan_lt_up.pt), on
#    step 2's clip caches. Its checkpoints and sample videos -> $OUT/mixer/. 4000 steps on 8 GPUs (one clip per GPU);
#    on fewer GPUs the steps, warmup, validations and checkpoints scale to see the same 32000 clips.
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
S=$((8 / NUM_GPUS))

# shellcheck disable=SC2086  # MIXER_OPTS: several key=value words
python -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" -m mpeg_diffusion.mixer.train \
  --config_path configs/mixer_config.yaml --opts model="$MODEL" cache_dir="$MIXER_CACHE" val_cache_dir="$MIXER_CACHE_VAL" \
  latent_head="$OUT/hr_predictor/for_training/head.safetensors" out_dir="$OUT/mixer" \
  steps=$((4000 * S)) warmup=$((500 * S)) val_every=$((500 * S)) save_every=$((500 * S)) \
  ${WANDB:+wandb_project=mpeg-diffusion-mixer wandb_name="$MIXER"} $MIXER_OPTS
