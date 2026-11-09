#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 6. One video from the trained pipeline: step 4's MPEG diffusion ($DIT_CKPT), all low-res until the preset's head_step, then
#    step 5's object_detection head picking the high-res blocks, and step 3's mixer decoding -> $RUN/inference/.
#    Options (or the same names as env vars, upper case): --model 14b|1.3b, --dit_ckpt (default step 4's), --head
#    (default step 5's), --mixer (default step 3's), --prompt, --seed (default 0 on 14b, 1 on 1.3b), --output_dir
#    (default $RUN/inference).
while [ $# -gt 0 ]; do
  case $1 in
    --model | --dit_ckpt | --head | --mixer | --prompt | --seed | --output_dir) ;;
    *) echo "unknown option $1 (--model, --dit_ckpt, --head, --mixer, --prompt, --seed, --output_dir)" >&2; exit 1 ;;
  esac
  [ $# -ge 2 ] || { echo "option $1 needs a value" >&2; exit 1; }
  case $1 in
    --model) export MODEL=$2 ;;
    --dit_ckpt) export DIT_CKPT=$2 ;;
    --head) HEAD=$2 ;;
    --mixer) MIXER_CKPT=$2 ;;
    --prompt) PROMPT=$2 ;;
    --seed) SEED=$2 ;;
    --output_dir) OUTPUT_DIR=$2 ;;
  esac
  shift 2
done
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
PROMPT=${PROMPT:-"A young woman in a red coat walks along a quiet city sidewalk on a sunny afternoon."}
HEAD=${HEAD:-$RUN/hr_predictor/object_detection/head.safetensors}
MIXER_CKPT=${MIXER_CKPT:-$OUT/mixer/mixer.safetensors}
OUTPUT_DIR=${OUTPUT_DIR:-$RUN/inference}

# the size, K/V map, switch step and (without --seed) seed come from the --model preset, or the DiT's config.json
python inference.py \
  --model "$MODEL" --lora_checkpoint "$DIT_CKPT" --mask "$HEAD" --mixer_ckpt "$MIXER_CKPT" \
  --num_frames 81 --num_inference_steps 50 --cfg_scale 5.0 ${SEED:+--seed "$SEED"} \
  --quality 9 --prompt "$PROMPT" --output_dir "$OUTPUT_DIR"
