# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""``inference.py``'s command line: one Wan2.1 T2V video per run. A thin wrapper over ``mpeg_diffusion.api``:
it builds ``MPEGPipeline.from_files`` (or ``from_pretrained`` with ``--path``), calls it once and saves the outputs."""

import torch

from ..api import MPEGPipeline, find_files
from ..wan.prompts import DEFAULT_PROMPT
from .args import build_parser
from .generate import save_outputs


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.path is not None:
        if args.lora_checkpoint or args.mask:
            parser.error("--path replaces --lora_checkpoint and --mask: give one or the other")
        files = find_files(args.path)
        dit, head, mixer = str(files.dit), str(files.head), str(files.mixer)
    else:
        if args.lora_checkpoint is None or args.mask is None:
            parser.error("--lora_checkpoint (step 4's checkpoint) and --mask (step 5's head) are required "
                         "without --path")
        dit, head, mixer = args.lora_checkpoint, args.mask, args.mixer_ckpt
    prompt = args.prompt or DEFAULT_PROMPT

    print(f"Output dir: {args.output_dir}")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    pipe = MPEGPipeline.from_files(
        dit, head, mixer, model=args.model, wan_dir=args.wan_dir, height=args.height, width=args.width,
        kv_map_type=args.kv_map_type, kv_map_rank=args.kv_map_rank, model_id=args.model_id,
        switch_step=args.switch_step)
    pipe.object_alpha = args.object_alpha
    video, mask = pipe(prompt, seed=args.seed, negative_prompt=args.negative_prompt, num_frames=args.num_frames,
                       steps=args.num_inference_steps, cfg_scale=args.cfg_scale, switch_step=args.switch_step)
    save_outputs(video, mask, args.output_dir, height=pipe.height, width=pipe.width, fps=args.fps,
                 quality=args.quality)
    print("Done.")


if __name__ == "__main__":
    main()
