#!/usr/bin/env bash
# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

# 0. The model weights, skipping the ones already there:
#    - models/ (both models): Wan2.1-T2V-1.3B and its Diffusers VAE from Hugging Face (14b uses its T5, VAE and
#      tokenizer) and DiffSynth's converted T5 / VAE from ModelScope
#    - the LPIPS backbones (AlexNet, VGG) into the torch hub cache, so the 8 ranks of steps 2, 3 and 5 do not all fetch
#      them at once
#    - checkpoints/resizer/: mixed-res-dit's latent resizers, which the mixer starts from. Not downloaded here: get
#      ckpt.zip from https://github.com/cvlab-stonybrook/mixed-res-dit and put its ckpts/wan_lt_up.pt and
#      ckpts/wan_lt_down.pt there; only step 3 (mixer training) needs them
#    - 14b: the 14B DiT (54 GB) from Hugging Face -> $MODELS/Wan-AI/Wan2.1-T2V-14B, next to links to the T5, VAE and
#      tokenizer of models/
#    - TRAIN=1 only (run_all.sh sets it): step 5's labelling models (~17 GB) into the Hugging Face cache, which step 5
#      reads with HF_HUB_OFFLINE=1: Qwen2.5-7B-Instruct, Grounding DINO (base) and SAM 2.1 (hiera-large). Skipped
#      otherwise: inference does not need them.
# shellcheck source=env.sh
source "$(dirname "$0")/env.sh"
export R=$PWD/models

python - << 'EOF2'
import os

import lpips
from huggingface_hub import snapshot_download
from modelscope.hub.snapshot_download import snapshot_download as modelscope_download


def missing(*paths):
    return not all(os.path.exists(p) for p in paths)


w = f"{os.environ['R']}/Wan-AI/Wan2.1-T2V-1.3B"
if missing(f"{w}/diffusion_pytorch_model.safetensors", f"{w}/models_t5_umt5-xxl-enc-bf16.pth", f"{w}/Wan2.1_VAE.pth",
           f"{w}/google/umt5-xxl"):
    snapshot_download("Wan-AI/Wan2.1-T2V-1.3B", local_dir=w)
d = f"{os.environ['R']}/Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
if missing(f"{d}/vae/config.json"):
    snapshot_download("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", local_dir=d, allow_patterns=["vae/*"])
c = f"{os.environ['R']}/DiffSynth-Studio/Wan-Series-Converted-Safetensors"
if missing(f"{c}/Wan2.1_VAE.safetensors", f"{c}/models_t5_umt5-xxl-enc-bf16.safetensors"):
    modelscope_download("DiffSynth-Studio/Wan-Series-Converted-Safetensors", local_dir=c,
                        allow_patterns=["Wan2.1_VAE.safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"])
for net in ("alex", "vgg"):  # the first LPIPS(net=...) downloads that backbone (steps 2 and 5: alex, step 3: vgg)
    lpips.LPIPS(net=net, verbose=False)
if os.environ.get("TRAIN") == "1":
    for repo in ("Qwen/Qwen2.5-7B-Instruct", "IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-large"):
        snapshot_download(repo)
EOF2
[ -f checkpoints/resizer/wan_lt_up.pt ] && [ -f checkpoints/resizer/wan_lt_down.pt ] ||
  echo "no checkpoints/resizer/wan_lt_{up,down}.pt (only step 3 needs them): get ckpt.zip from" \
    "https://github.com/cvlab-stonybrook/mixed-res-dit and copy its ckpts/wan_lt_*.pt there"
[ "$MODEL" = 14b ] || exit 0

M=$MODELS/Wan-AI/Wan2.1-T2V-14B
mkdir -p "$MODELS/Wan-AI"
MODEL_ID=$PRESET_MODEL_ID M=$M python - << 'EOF2'
import os

from huggingface_hub import snapshot_download

snapshot_download(os.environ["MODEL_ID"], local_dir=os.environ["M"], allow_patterns=["diffusion_pytorch_model*", "config.json"])
EOF2
ln -sfn "$R/DiffSynth-Studio" "$MODELS/DiffSynth-Studio"
for d in Wan2.1-T2V-1.3B Wan2.1-T2V-1.3B-Diffusers; do ln -sfn "$R/Wan-AI/$d" "$MODELS/Wan-AI/$d"; done
for f in models_t5_umt5-xxl-enc-bf16.pth Wan2.1_VAE.pth google; do ln -sfn "$R/Wan-AI/Wan2.1-T2V-1.3B/$f" "$M/$f"; done
