#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 4. The MPEG diffusion, on $NUM_GPUS GPUs: the DiT with each frame's top 25% of blocks by step 2's for_training head
#    and step 1's K/V maps, on the clips at DATA_PATH. Previews decode with step 3's mixer.
#    Checkpoints and preview videos -> $RUN/dit/.
#    TUNE=full (default): every DiT weight and the 480/240 embedding at the main learning rate LR, the K/V maps at
#    KV_LR, after a linear warmup over WARMUP steps. DeepSpeed ZeRO-2 through accelerate's ACCELERATE_* env vars (the
#    `train` extra: see the README). Mixed precision "no", not bf16:
#    DeepSpeed's bf16 mode casts every weight to bf16. Without it the DiT keeps the LoRA run's dtypes (bf16, the K/V
#    maps and the 480/240 embedding fp32); ZeRO still keeps fp32 master weights and AdamW states, and reduces the
#    gradients in fp32. A checkpoint is every DiT weight in those dtypes (1.3b ~7.4 GB, 14b ~45 GB: 28.6 GB of bf16
#    DiT plus 16.8 GB of K/V maps) plus rank 0's ZeRO optimizer shard: the run can't resume from it. inference.py
#    loads it with --lora_checkpoint like a LoRA.
#    TUNE=lora: configs/dit_config.yaml's LoRA, the K/V maps at 1e-5.
#    LOCAL_STEPS=N instead runs N steps, without wandb -> $WORKDIR/${DIT}_local, to check memory and speed first.
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
need_data

if [ "$TUNE" = full ]; then
  python -c "import deepspeed" 2> /dev/null || { echo "DeepSpeed is missing: see the README's Setup, step 4" >&2; exit 1; }
  export ACCELERATE_USE_DEEPSPEED=true ACCELERATE_DEEPSPEED_ZERO_STAGE=2 ACCELERATE_MIXED_PRECISION=no
fi

# The options every run shares, as one key=value word each
# (model= gives the model files, the size and the K/V map type and rank, from configs/models/)
OPTS=("model=$MODEL" "kv_maps_checkpoint=$OUT/$KV_FIT/" res_embedding=true)
if [ "$TUNE" = full ]; then
  OPTS+=(trainable_models=dit lora_base_model=null "learning_rate=$LR" "kv_maps_lr=$KV_LR" "lr_warmup_steps=$WARMUP")
else
  OPTS+=(kv_maps_lr=1.0e-5)
fi

local_train() {  # the DiT training on this machine, one process per GPU; $@: more options, last wins
  python -m torch.distributed.run --standalone --nproc_per_node "$NUM_GPUS" -m mpeg_diffusion.train.dit \
    --config_path configs/dit_config.yaml --opts "${OPTS[@]}" "dataset_base_path=$DATA_PATH" \
    "latent_head=$OUT/hr_predictor/for_training/head.safetensors" "mixer_ckpt=$OUT/mixer/mixer.safetensors" "$@"
}
if [ -n "${LOCAL_STEPS:-}" ]; then
  local_train use_wandb=false "output_path=$WORKDIR/${DIT}_local" "max_training_steps=$LOCAL_STEPS" \
    "save_steps=$LOCAL_STEPS" "log_video_steps=$LOCAL_STEPS" "sample_num_inference_steps=${LOCAL_SAMPLE_STEPS:-10}"
  exit
fi
local_train "output_path=$RUN/dit" ${WANDB:+use_wandb=true "wandb_run_name=$DIT"} "max_training_steps=$DIT_STEP" \
  "save_steps=$SAVE_STEPS" "log_video_steps=$PREVIEW_STEPS"
