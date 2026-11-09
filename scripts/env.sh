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

# shellcheck shell=bash
# shellcheck disable=SC2034  # the variables are read by the scripts that source this file
# Shared by the numbered scripts. Run them in order (run_all.sh runs them all); each one needs the earlier ones' outputs:
#   0_setup_model.sh                       the model weights (models/, and 14b's DiT in $MODELS)
#   1_fit_kv_map.sh                        high<->low-res K/V maps on the base Wan model
#   2_train_hr_predictor_for_training.sh   the clip cache, then the for_training head: the masks of steps 3 and 4
#   3_train_mixer.sh                       the mixer on the for_training head's masks (mask: linear)
#   4_train_mpeg_diffusion.sh              the DiT on the for_training head's masks (mask: linear)
#   5_train_hr_predictor_for_inference.sh  object_detection labels + head on step 4's DiT (inference's mask)
#   6_inference.sh                         one video from steps 3-5: the MPEG diffusion, its mask head, the mixer
# Choose with:
#   MODEL  14b (default): Wan2.1-T2V-14B at 704x1280, average/copy + a rank-1024 K/V map correction
#          1.3b: Wan2.1-T2V-1.3B at 480x832, the full linear K/V maps
#          Every model-dependent value (model id, size, DiT width, head block and step, K/V map, seed, mixer window,
#          the GPUs and steps of step 4) is in configs/models/wan14b.yaml and wan1.3b.yaml; this file reads it as
#          PRESET_* and the scripts pass --model "$MODEL" to every command, so edit the yaml to change one.
#   TUNE   full (default): every DiT weight (DeepSpeed ZeRO-2; 14B needs 4 GPUs with 183 GB, see the README)
#          | lora: a LoRA (step 4)
#   DATA_PATH  the training clips: a CSV (columns path, caption) or a folder of them, as OpenHumanVid ships
#              (mpeg_diffusion/clips.py). Default data/openhumanvid.
#   WANDB  unset (default): no wandb | 1: log steps 3 and 4 to wandb
#   WORKDIR  where the large and generated files go (default ./work). Needs a big disk: the K/V statistics of step 1
#          (~31 GB per timestep on 1.3B, ~490 GB on 14B: ~2.9 TB for the 6 timesteps), the clip caches of step 2
#          (~5 MB a clip at 480, ~12 MB at 704, 30000 clips), the 14B DiT (54 GB) and one checkpoint per saved step of
#          step 4 (1.3B ~7.4 GB; 14B 17.1 GB with TUNE=lora, measured; ~45 GB with TUNE=full, derived from the weight
#          sizes: see the README's "DiT checkpoints").
#   NUM_GPUS  1, 2, 4 or 8 (default: the GPUs found, rounded down to one of those). The GPUs used are the first ones of
#          CUDA_VISIBLE_DEVICES when you set it, else GPUs 0, 1, ...
# More variables you can set, all optional (README, "Script variables"): OUT, STATS, MODELS, MIXER_CACHE,
# MIXER_CACHE_VAL, SPLIT, MIXER (wandb name), MIXER_OPTS, DIT (run name), DIT_STEP, SAVE_STEPS, PREVIEW_STEPS, WARMUP,
# LR, KV_LR, DIT_CKPT, HEAD_ARGS, NUM_CLIPS, LOCAL_STEPS, LOCAL_SAMPLE_STEPS, START (run_all.sh).
# Steps 1-3 write to $OUT; steps 4-6 to $RUN ($OUT/$DIT, one folder per DiT run). In the repo code "480" / "240" name
# the high / low resolution, set by the preset's height and width.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .venv/bin/activate ] || { echo "no .venv in $PWD: see the README's 'Setup'"; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate
export WORKDIR=${WORKDIR:-./work}   # mpeg_diffusion.runtime.work_dir() reads it too

MODEL=${MODEL:-14b}
TUNE=${TUNE:-full}
export DATA_PATH=${DATA_PATH:-data/openhumanvid}
WANDB=${WANDB:-}

# The model preset (configs/models/): PRESET_MODEL_ID, _HEIGHT, _WIDTH, _DIM, _OBJECT_LAYER, _HEAD_STEP, _KV_MAP_TYPE,
# _KV_MAP_RANK, _SEED, _MIXER_WINDOW and, for TUNE, _REF_GPUS, _REF_STEPS, _REF_SAVE, _REF_PREVIEW. Not `eval "$(...)"`:
# that would hide a failure of the command (a bad MODEL or TUNE).
PRESET=$(python -m mpeg_diffusion.config --model "$MODEL" --tune "$TUNE" --shell) || exit 1
eval "$PRESET"

case $MODEL in
  1.3b)
    KV_FIT=kv_fit_all_t
    OUT=${OUT:-$WORKDIR/wan_1_3b}
    STATS=${STATS:-$WORKDIR/kv_stats}   # ~31 GB per timestep
    MIXER_CACHE=${MIXER_CACHE:-$WORKDIR/mixer_cache}   # the clips' latents (step 2)
    MIXER_CACHE_VAL=${MIXER_CACHE_VAL:-$WORKDIR/mixer_cache_val}
    MIXER=${MIXER:-formal-train-mixer}   # the mixer run's wandb name
    ;;
  14b)
    KV_FIT=kv_fit_r$PRESET_KV_MAP_RANK
    OUT=${OUT:-$WORKDIR/wan14b_720/formal_train}
    MODELS=${MODELS:-$WORKDIR/wan14b_models}       # 54 GB of DiT
    export DIFFSYNTH_MODEL_BASE_PATH=$MODELS DIFFSYNTH_SKIP_DOWNLOAD=true
    STATS=${STATS:-$WORKDIR/kv_stats_14b_720}      # ~490 GB per timestep, ~2.9 TB in all
    # The 704 clip caches (~12 MB a clip, 2.3x the 480 ones)
    MIXER_CACHE=${MIXER_CACHE:-$WORKDIR/mixer_cache_720}
    MIXER_CACHE_VAL=${MIXER_CACHE_VAL:-$WORKDIR/mixer_cache_val_720}
    MIXER=${MIXER:-formal-train-mixer-14b-720}
    ;;
  *) echo "MODEL must be 1.3b or 14b, got $MODEL"; exit 1 ;;
esac
# MIXER_OPTS: more mixer_config.yaml options (key=value ...), added after the defaults, so they win
MIXER_OPTS=${MIXER_OPTS:-}
SPLIT=${SPLIT:-$OUT/hr_predictor/split.json}   # step 2's train / eval split of the clip cache, with captions

# Step 4 as we ran it (the preset's tune: REF_GPUS x REF_STEPS). full: the DiT, the K/V maps and the 480/240
# embedding at LR after a linear warmup of 100 steps. lora: dit_config.yaml's LoRA, the K/V maps at 1e-5.
REF_GPUS=$PRESET_REF_GPUS REF_STEPS=$PRESET_REF_STEPS REF_SAVE=$PRESET_REF_SAVE REF_PREVIEW=$PRESET_REF_PREVIEW
case $MODEL/$TUNE in   # the run's folder name
  1.3b/full) DIT=${DIT:-formal-train-dit-1-3b-full-lr2e-6} ;;
  14b/full)  DIT=${DIT:-formal-train-dit-14b-720-full-lr2e-6} ;;
  1.3b/lora) DIT=${DIT:-formal-train-dit} ;;
  14b/lora)  DIT=${DIT:-formal-train-dit-14b-720} ;;
esac
# The GPUs: your CUDA_VISIBLE_DEVICES list when set, else every GPU nvidia-smi finds.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=, read -r -a GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
else
  GPU_LIST=()
  for ((i = 0; i < $(nvidia-smi -L 2> /dev/null | grep -c '^GPU' || true); i++)); do GPU_LIST+=("$i"); done
fi
# NUM_GPUS: the GPUs every step uses. 1, 2, 4 or 8: the heads (steps 2 and 5) train at batch 8 split over the GPUs.
# With other GPU counts the batch differs (one clip per GPU), so the steps, checkpoints, previews and warmup scale to
# see the same clips as our run (8 GPUs, full: 10000 steps)
if [ -z "${NUM_GPUS:-}" ]; then
  NUM_GPUS=1
  for n in 2 4 8; do [ "${#GPU_LIST[@]}" -ge $n ] && NUM_GPUS=$n; done
  [ "${#GPU_LIST[@]}" -le 1 ] || [ "${#GPU_LIST[@]}" -eq "$NUM_GPUS" ] ||
    echo "found ${#GPU_LIST[@]} GPUs; using $NUM_GPUS (1, 2, 4 or 8); set NUM_GPUS to change" >&2
fi
[ $((8 % NUM_GPUS)) -eq 0 ] || { echo "NUM_GPUS must be 1, 2, 4 or 8, got $NUM_GPUS"; exit 1; }
[ "${#GPU_LIST[@]}" -eq 0 ] || [ "$NUM_GPUS" -le "${#GPU_LIST[@]}" ] ||
  { echo "NUM_GPUS=$NUM_GPUS but only ${#GPU_LIST[@]} GPUs are visible (${GPU_LIST[*]})"; exit 1; }
FIRST_GPU=${GPU_LIST[0]:-0}
DIT_STEP=${DIT_STEP:-$((REF_STEPS * REF_GPUS / NUM_GPUS))}
SAVE_STEPS=${SAVE_STEPS:-$((REF_SAVE * REF_GPUS / NUM_GPUS))}
PREVIEW_STEPS=${PREVIEW_STEPS:-$((REF_PREVIEW * REF_GPUS / NUM_GPUS))}
WARMUP=${WARMUP:-$((100 * REF_GPUS / NUM_GPUS))}   # full only
LR=${LR:-2.0e-6}        # full only: the DiT's learning rate
KV_LR=${KV_LR:-$LR}     # full only: the K/V maps' and the 480/240 embedding's
RUN=$OUT/$DIT
DIT_CKPT=${DIT_CKPT:-$RUN/dit/step-$DIT_STEP.safetensors}   # step 4's last checkpoint, read by steps 5 and 6

wait_all() {  # a bare `wait` returns 0 even when a job failed
  local failed=0 pid
  for pid in $(jobs -p); do
    wait "$pid" || failed=$((failed + 1))
  done
  if [ $failed -gt 0 ]; then
    echo "$failed job(s) failed"
    exit 1
  fi
}

SLOT=0
on_gpu() {  # on_gpu <command>: in the background on the next free GPU, NUM_GPUS at a time; gpu_wait after the last
  [ "${#GPU_LIST[@]}" -gt 0 ] || { echo "no GPU found (nvidia-smi, CUDA_VISIBLE_DEVICES)"; exit 1; }
  CUDA_VISIBLE_DEVICES=${GPU_LIST[$SLOT]} "$@" &
  SLOT=$((SLOT + 1))
  if [ $SLOT -eq "$NUM_GPUS" ]; then
    wait_all
    SLOT=0
  fi
}

gpu_wait() {
  wait_all
  SLOT=0
}

need_data() {  # the training clips (steps 1, 2 and 4 read them)
  compgen -G "$DATA_PATH/*.csv" > /dev/null || [[ -f $DATA_PATH && $DATA_PATH == *.csv ]] ||
    { echo "no clips at DATA_PATH=$DATA_PATH: a CSV (columns path, caption) or a folder of them, see mpeg_diffusion/clips.py"; exit 1; }
}
