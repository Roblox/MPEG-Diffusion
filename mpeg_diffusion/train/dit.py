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
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""MPEG Diffusion DiT training: the Wan2.1 T2V DiT's LoRA (or full fine-tune) and K/V maps, on the for_training
head's masks (``--latent_head``).

  python -m torch.distributed.run --standalone --nproc_per_node 8 -m mpeg_diffusion.train.dit \
      --config_path configs/dit_config.yaml --opts model=14b key=value ...

``--model 14b|1.3b`` (default 14b) gives the model files, the resolution and the K/V map type and rank; explicit
flags override them. ``<output_path>/config.json`` records the model id, K/V map type and rank and the resolution next
to the checkpoints (checkpoints.py); inference checks it. ``scripts/4_train_mpeg_diffusion.sh`` builds the command for
each model.
"""

import json
from pathlib import Path

import accelerate

from ..checkpoints import DIT_CONFIG, check_latent_head, write_dit_config
from ..clips import VideoClipDataset
from ..wan.logger import PreviewLogger
from ..wan.runner import launch_training_task
from .args import parse_args
from .module import MPEGTrainingModule


def _make_logger(args):
    # PreviewLogger always prints per-step loss to stdout. WandB upload is gated on --use_wandb. The preview
    # videos are rendered every `--log_video_steps` steps and land on disk under {output_path}/samples/
    # (plus wandb.Video upload when WandB is on).
    return PreviewLogger(
        output_path=args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_config=vars(args),
        log_video_steps=args.log_video_steps,
        sample_prompts=args.sample_prompts,
        sample_num_inference_steps=args.sample_num_inference_steps,
        sample_seed=args.sample_seed,
        sample_cfg_scale=args.sample_cfg_scale,
        sample_height=args.height,
        sample_width=args.width,
        sample_num_frames=args.num_frames,
    )


def _write_dit_config(args, accelerator):
    """``<output_path>/config.json``: the settings that loading this run's checkpoints needs (checkpoints.py)."""
    model_id = args.model_id_with_origin_paths.split(",")[0].split(":")[0]
    settings = dict(model_id=model_id, kv_map_type=args.kv_map_type, kv_map_rank=args.kv_map_rank,
                    height=args.height, width=args.width, res_embedding=args.res_embedding)
    path = Path(args.output_path) / DIT_CONFIG
    if path.is_file():  # a resumed run: its settings must not change under the checkpoints it already saved
        saved = json.loads(path.read_text())
        changed = {key: (saved.get(key), value) for key, value in settings.items() if saved.get(key) != value}
        if changed:
            raise ValueError(f"{path} already holds this run's {DIT_CONFIG} with other settings (saved, now): "
                             f"{changed}; use another --output_path")
    elif accelerator.is_main_process:
        write_dit_config(args.output_path, **settings)
    return settings


def main():
    args = parse_args()

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(
            find_unused_parameters=args.find_unused_parameters,
        )],
        # Stateful loader: a resumed run fast-forwards to the saved data position.
        dataloader_config=accelerate.utils.DataLoaderConfiguration(use_stateful_dataloader=True),
    )
    accelerate.utils.set_seed(args.seed, device_specific=True)
    settings = _write_dit_config(args, accelerator)
    check_latent_head(args.latent_head, {key: settings[key] for key in ("model_id", "height", "width")})

    dataset = VideoClipDataset(args.dataset_base_path, args.height, args.width, args.num_frames)
    model = MPEGTrainingModule(
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        device=accelerator.device,
        latent_head=args.latent_head,
        kv_maps_checkpoint=args.kv_maps_checkpoint,
        kv_maps_lr=args.kv_maps_lr,
        kv_map_type=args.kv_map_type,
        kv_map_rank=args.kv_map_rank,
        res_embedding=args.res_embedding,
        latent_mixer_ckpt=args.mixer_ckpt,
    )
    logger = _make_logger(args)

    # Restores every trainable tensor (LoRA and the K/V maps). The
    # runner restores the optimizer, scheduler, step, data position and RNG saved next to it.
    model.resume_from_checkpoint(args.resume_from_checkpoint, args.remove_prefix_in_ckpt)
    launch_training_task(accelerator, dataset, model, logger, args)


if __name__ == "__main__":
    main()
