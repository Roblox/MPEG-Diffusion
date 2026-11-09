#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 5. The inference head, object_detection (inference --mask), on the features the model it runs
#    with has at the preset's head_step (LN of its object_layer block), step 4's DiT ($DIT_CKPT): the subject labels on the
#    cache's clips -> $OUT/hr_predictor/data/ (shared by every DiT run), then the head ->
#    $RUN/hr_predictor/object_detection/, its masks on held-out clips -> $RUN/hr_predictor/vis/object_detection/.
#    Needs the labelling models: TRAIN=1 bash scripts/0_setup_model.sh downloads them (run_all.sh does).
#    HEAD_ARGS: more train.py arguments.
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
D=$OUT/hr_predictor/data   # the labels are cut from the cache's clips, so each cache gets its own
# the step the head reads is the preset's head_step; train.py saves it in train_config.json for inference's check
COMMON=(--model "$MODEL" --cache_dir "$MIXER_CACHE" --split "$SPLIT")

export HF_HUB_OFFLINE=1
# Subject phrases from the captions (the same at every resolution), then labels from the real clips (skips clips
# already labelled)
[ -f "$D/subjects.json" ] ||
  CUDA_VISIBLE_DEVICES=$FIRST_GPU python -m mpeg_diffusion.hr_predictor.preprocess "${COMMON[@]}" --stage subjects --out_dir "$D"
for i in $(seq 0 $((NUM_GPUS - 1))); do
  on_gpu python -m mpeg_diffusion.hr_predictor.preprocess "${COMMON[@]}" --stage labels --out_dir "$D" --shard "$i" --num_shards "$NUM_GPUS"
done
gpu_wait

# shellcheck disable=SC2086  # HEAD_ARGS: several words
python -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" -m mpeg_diffusion.hr_predictor.train \
  "${COMMON[@]}" --mode object_detection --lora_path "$DIT_CKPT" --labels_dir "$D/subject_labels" \
  --out_dir "$RUN/hr_predictor/object_detection" ${HEAD_ARGS:-}

CUDA_VISIBLE_DEVICES=$FIRST_GPU python -m mpeg_diffusion.hr_predictor.visualization "${COMMON[@]}" --mode object_detection \
  --head "$RUN/hr_predictor/object_detection/head.safetensors" --lora_path "$DIT_CKPT" --out_dir "$RUN/hr_predictor/vis"
