#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# Steps 0-6 in order, each once the previous one is done; each step's output goes to the screen and to
# $OUT/logs/<step>.log. START=N skips the steps before N (e.g. after a failure). MODEL / TUNE / DATA_PATH / WANDB /
# WORKDIR as in env.sh. Run it in tmux, e.g.:
#   tmux new -d -s formal_train 'MODEL=14b bash scripts/run_all.sh'
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT/logs"
export TRAIN=1   # step 0 also downloads step 5's labelling models

for step in scripts/[0-6]_*.sh; do
  n=$(basename "$step" | cut -c1)
  [ "$n" -lt "${START:-0}" ] && continue
  log=$OUT/logs/$(basename "$step" .sh).log
  echo "$(date '+%F %T') MODEL=$MODEL TUNE=$TUNE $step -> $log"
  bash "$step" 2>&1 | tee "$log" || { echo "$(date '+%F %T') $step failed, see $log"; exit 1; }
done
echo "$(date '+%F %T') done"
