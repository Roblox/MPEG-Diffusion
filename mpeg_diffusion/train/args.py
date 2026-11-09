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

"""Arguments of the DiT training (``python -m mpeg_diffusion.train.dit``).

Pass flags, or ``--config_path configs/dit_config.yaml`` with ``--opts key=value`` overrides (``config.py``). The
yaml holds flag names without ``--``. ``--model 14b|1.3b`` picks the preset (``configs/models/``) that gives the model
files, the resolution and the K/V-map type and rank; an explicit flag overrides it. Flag names and defaults of the
general training options follow DiffSynth's training parser.
"""

import argparse

from ..config import KV_MAP_TYPES, add_model_argument, fill_from_preset, load_preset, parse_args_with_config
from ..runtime import work_dir
from ..wan.pipeline import WAN_FILE_PATTERNS


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--config_path", default=None, help="a yaml of these flags (configs/dit_config.yaml)")
    parser.add_argument("--opts", nargs="*", default=[], help="key=value overrides of the yaml's keys")

    data = parser.add_argument_group("data and model")
    data.add_argument("--dataset_base_path", required=True, help="a CSV of clips, or a folder of CSVs (clips.py)")
    data.add_argument("--dataset_num_workers", type=int, default=0)
    data.add_argument("--height", type=int, default=None, help="default: the --model preset's")
    data.add_argument("--width", type=int, default=None, help="default: the --model preset's")
    data.add_argument("--num_frames", type=int, default=81)
    data.add_argument("--model_id_with_origin_paths", default=None,
                      help="comma-separated <model_id>:<file pattern> of the DiT, the text encoder and the VAE "
                           "(default: the --model preset's Wan files)")
    data.add_argument("--tokenizer_path", default=None,
                      help="a folder, or <model_id>:<pattern> (default: the --model preset's google/umt5-xxl/)")

    train = parser.add_argument_group("training")
    train.add_argument("--learning_rate", type=float, default=1e-4)
    train.add_argument("--weight_decay", type=float, default=0.01)
    train.add_argument("--num_epochs", type=int, default=1)
    train.add_argument("--max_training_steps", type=int, default=None, help="also stops at the end of --num_epochs")
    train.add_argument("--lr_warmup_steps", type=int, default=0,
                       help="linear warmup over this many steps; 0: none (a third of the rate for the first 5 steps)")
    train.add_argument("--seed", type=int, default=42, help="seeds every process (plus its rank) and the data order")
    train.add_argument("--gradient_accumulation_steps", type=int, default=1)
    train.add_argument("--use_gradient_checkpointing", action="store_true")
    train.add_argument("--use_gradient_checkpointing_offload", action="store_true",
                       help="keep the checkpointed activations in CPU memory")
    train.add_argument("--find_unused_parameters", action="store_true", help="DDP: allow parameters without gradient")
    train.add_argument("--trainable_models", default=None, help="full fine-tune: models to train, for example dit")
    train.add_argument("--lora_base_model", default=None, help="the model that gets LoRA, for example dit")
    train.add_argument("--lora_target_modules", default="q,k,v,o,ffn.0,ffn.2")
    train.add_argument("--lora_rank", type=int, default=32)
    train.add_argument("--kv_maps_checkpoint", required=True, help="the K/V-map fit folder the maps start from")
    train.add_argument("--kv_maps_lr", type=float, default=1e-5, help="learning rate of the K/V maps")
    train.add_argument("--kv_map_type", choices=KV_MAP_TYPES, default=None, help="default: the --model preset's")
    train.add_argument("--kv_map_rank", type=int, default=None,
                       help="average_delta only, required there; default: the --model preset's")
    train.add_argument("--res_embedding", action="store_true", help="a learnable zero-start embedding per resolution")
    train.add_argument("--latent_head", required=True,
                       help="the for_training head that picks each clip's mask (a clean latent in, blocks out)")
    train.add_argument("--mixer_ckpt", default="checkpoints/mixer/mixer.safetensors",
                       help="step 3's mixer; it decodes the preview videos")

    output = parser.add_argument_group("output")
    output.add_argument("--output_path", default=str(work_dir() / "dit"))
    output.add_argument("--save_steps", type=int, required=True,
                        help="save the weights and the resume state every N steps")
    output.add_argument("--remove_prefix_in_ckpt", default="pipe.dit.")
    output.add_argument("--resume_from_checkpoint", default=None,
                        help="<output_path>/step-N.safetensors; also restores the optimizer, step, data position "
                             "and RNG")
    output.add_argument("--log_video_steps", type=int, default=1000, help="preview-video interval; 0 turns it off")
    output.add_argument("--sample_prompts", default="configs/sample_prompts.txt", help="one prompt per line")
    output.add_argument("--sample_num_inference_steps", type=int, default=30)
    output.add_argument("--sample_seed", type=int, default=42)
    output.add_argument("--sample_cfg_scale", type=float, default=5.0)
    output.add_argument("--use_wandb", action="store_true")
    output.add_argument("--wandb_project", default="mpeg-diffusion")
    output.add_argument("--wandb_run_name", default=None)
    return parser


def _fill_from_preset(parser, args):
    preset = load_preset(args.model)
    fill_from_preset(args, preset, height="height", width="width")
    # An explicit map type keeps the preset's rank only when it is the preset's own type.
    same_type = args.kv_map_type in (None, preset.kv_map_type)
    args.kv_map_type = args.kv_map_type or preset.kv_map_type
    if args.kv_map_rank is None and same_type:
        args.kv_map_rank = preset.kv_map_rank
    if (args.kv_map_type == "average_delta") != (args.kv_map_rank is not None):
        parser.error("--kv_map_rank is required by, and only accepted for, --kv_map_type average_delta")
    fill_from_preset(
        args, preset,
        model_id_with_origin_paths=lambda p: ",".join(f"{p.model_id}:{pattern}" for pattern in WAN_FILE_PATTERNS),
        tokenizer_path=lambda p: f"{p.model_id}:google/umt5-xxl/")
    return args


def parse_args(argv=None):
    """The flags of ``build_parser()``, or a ``--config_path`` yaml plus ``--opts``, with the preset's values filled
    in for the ones left out."""
    return parse_args_with_config(build_parser(), argv, check=_fill_from_preset)
