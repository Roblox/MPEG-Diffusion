# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""argparse for ``inference.py`` (Wan2.1 T2V)."""

import argparse

from ..config import add_model_argument


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MPEG diffusion inference (Wan2.1 T2V)")

    # Model
    add_model_argument(p)
    p.add_argument("--model_id", type=str, default=None,
                   help="HuggingFace model ID (default: the --model preset's).")
    p.add_argument("--wan_dir", type=str, default=None,
                   help="A folder with the Wan weights (diffusion_pytorch_model*.safetensors, "
                        "models_t5_umt5-xxl-enc-bf16.pth, Wan2.1_VAE.pth, google/umt5-xxl/) to use instead of a "
                        "download.")
    p.add_argument("--path", type=str, default=None,
                   help="A release folder (config.json, dit.safetensors, head.safetensors + train_config.json, "
                        "mixer.safetensors) or a run folder of the scripts, instead of "
                        "--lora_checkpoint, --mask and --mixer_ckpt (see mpeg_diffusion/api.py).")
    p.add_argument("--lora_checkpoint", default=None, type=str,
                   help="Step 4's checkpoint: the LoRA plus every block's K/V maps, or a full fine-tune's every "
                        "DiT weight. Required without --path.")

    # Generation
    p.add_argument("--height", type=int, default=None,
                   help="A multiple of 32. Default: the --model preset's (480 on 1.3B, 704 on 14B).")
    p.add_argument("--width", type=int, default=None,
                   help="A multiple of 32. Default: the --model preset's (832 on 1.3B, 1280 on 14B).")
    p.add_argument("--num_frames", type=int, default=81,
                   help="Number of output video frames, 4k + 1. 81 is Wan2.1's canonical length.")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--prompt", type=str, default=None,
                   help="Single-prompt input. If omitted, DEFAULT_PROMPT (canonical Wan demo).")
    p.add_argument("--seed", type=int, default=None, help="Default: the --model preset's (0 on 14B, 1 on 1.3B).")

    # Output
    p.add_argument("--output_dir", type=str, default="./outputs/video")

    p.add_argument("--negative_prompt", type=str, default=None,
                   help="Negative prompt. Defaults to the canonical Wan Chinese negative.")
    p.add_argument("--cfg_scale", type=float, default=5.0,
                   help="CFG scale. Wan default is 5.0.")
    p.add_argument("--kv_map_type", type=str, default=None, choices=["linear", "average_delta"],
                   help="The K/V maps the checkpoint holds: linear (full, 1.3B) or average_delta "
                        "(average/copy plus a rank --kv_map_rank delta, 14B). Default: the checkpoint's config.json, "
                        "else the --model preset's.")
    p.add_argument("--kv_map_rank", type=int, default=None,
                   help="Rank of the delta; required by, and only accepted for, --kv_map_type average_delta. "
                        "Default: as --kv_map_type.")
    p.add_argument("--mixer_ckpt", type=str, default="checkpoints/mixer/mixer.safetensors",
                   help="Trained latent mixer from mixer/train.py, resizers included; it "
                        "decodes the mixed-resolution latents.")
    p.add_argument("--mask", type=str, default=None,
                   help="The object head .safetensors (step 5: hr_predictor/train.py --mode object_detection). At "
                        "--switch_step it reads LN(the output of the preset's object_layer block: 12 of 30 on 1.3B, "
                        "16 of 40 on 14B) and mask_postprocess.object_region picks the high-res blocks. Required "
                        "without --path.")
    p.add_argument("--object_alpha", type=float, default=0.4,
                   help="object_region's cut: background + alpha * "
                        "(peak - background); lower = larger region.")
    p.add_argument("--switch_step", type=int, default=None,
                   help="First mixed-res step; the steps before it run pure 240. Must be the step the "
                        "--mask head was trained on (its train_config.json). Default: the --model preset's "
                        "(40 on 1.3B, 25 on 14B).")
    p.add_argument("--fps", type=int, default=15, help="Output FPS.")
    p.add_argument("--quality", type=int, default=5, help="Output MP4 quality 1-10.")

    return p
