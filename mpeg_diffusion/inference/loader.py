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

"""Load the mixed-resolution Wan2.1 video pipeline plus its LoRA / fine-tuned DiT, K/V maps and mixer.

The checkpoints are read to the CPU and copied tensor by tensor into the model, so the GPU never holds a second copy
of them next to the base DiT. ``offload_prompt_encoder`` moves the T5 text encoder to the CPU once the prompts are
encoded. Neither changes a computed number.
"""

import glob
import os

import torch
from diffsynth.core import load_state_dict
from diffsynth.pipelines.wan_video import ModelConfig

from ..checkpoints import check_dit, check_head
from ..wan.dit import add_res_embedding
from ..wan.pipeline import load_mpeg_pipeline

WAN_FILES = {"t5": "models_t5_umt5-xxl-enc-bf16.pth", "vae": "Wan2.1_VAE.pth", "tokenizer": "google/umt5-xxl"}


def check_run(*, height, width, num_frames=81, steps=None, switch_step=None):
    """Reject a size or schedule the two-phase sampler can't run, before any model loads. ``steps`` and ``switch_step``
    are checked when given."""
    if height % 32 or width % 32:
        raise ValueError(f"height and width must be multiples of 32 (each low-res token is 2x2 high-res tokens "
                         f"of 16 px), got {height}x{width}")
    if (num_frames - 1) % 4 or num_frames < 5:
        raise ValueError(f"num_frames must be 4k + 1 (the VAE packs 4 frames per latent frame), got {num_frames}")
    if steps is not None and switch_step is not None and not 0 < switch_step < steps:
        raise ValueError(f"switch_step must be in (0, {steps}), got {switch_step}")


def check_inputs(*, preset, height, width, switch_step, dit_checkpoint, head, kv_map_type, kv_map_rank,
                 model_id, object_layer, head_dim):
    """Check the files of a run against its settings; ``head`` is the head's .safetensors, ``head_dim`` its input
    width. Raises ``ValueError`` with every mismatch."""
    if dit_checkpoint is None:
        raise ValueError("the DiT checkpoint is required: step 4's (LoRA and K/V maps, or a full fine-tune)")
    if not os.path.isfile(dit_checkpoint):
        raise ValueError(f"the DiT checkpoint {dit_checkpoint} is not a file")
    if head is None or not os.path.isfile(head):
        raise ValueError(f"the head must be the object head .safetensors (step 5's), got {head}")
    check_dit(dit_checkpoint, {"model_id": model_id, "kv_map_type": kv_map_type, "kv_map_rank": kv_map_rank,
                               "height": height, "width": width})
    check_head(head, {"model_id": model_id, "height": height, "width": width, "layer": object_layer,
                      "dim": preset.dim, "step": switch_step}, feature_dim=head_dim)


def wan_model_configs(model_id, wan_dir):
    """``(model_configs, tokenizer_config)`` that read the Wan weights from ``wan_dir``, a folder laid out like the
    Hugging Face repo ``model_id`` (``diffusion_pytorch_model*.safetensors``, ``models_t5_umt5-xxl-enc-bf16.pth``,
    ``Wan2.1_VAE.pth``, ``google/umt5-xxl/``), instead of downloading them. ``(None, None)`` without ``wan_dir``."""
    if wan_dir is None:
        return None, None
    wan_dir = os.fspath(wan_dir)
    dit_files = sorted(glob.glob(os.path.join(wan_dir, "diffusion_pytorch_model*.safetensors")))
    missing = [name for name in WAN_FILES.values() if not os.path.exists(os.path.join(wan_dir, name))]
    if not dit_files or missing:
        raise ValueError(f"wan_dir {wan_dir} must hold {model_id}'s files: diffusion_pytorch_model*.safetensors "
                         f"({'found' if dit_files else 'missing'}), missing {missing}")
    configs = [ModelConfig(path=dit_files if len(dit_files) > 1 else dit_files[0]),
               ModelConfig(path=os.path.join(wan_dir, WAN_FILES["t5"])),
               ModelConfig(path=os.path.join(wan_dir, WAN_FILES["vae"]))]
    return configs, ModelConfig(path=os.path.join(wan_dir, WAN_FILES["tokenizer"]))


def _load_res_embedding(pipe, state_dict):
    """Install the 480/240 token embedding when the checkpoint was trained with --res_embedding;
    return the rest of the checkpoint."""
    weight = state_dict.pop("res_embedding.weight", None)
    if weight is not None:
        add_res_embedding(pipe.dit)
        pipe.dit.res_embedding.weight.data.copy_(weight)
        print("Loaded the 480/240 token embedding")
    return state_dict


def _load_full_dit(pipe, path, state_dict):
    """Load a full fine-tune's checkpoint: every DiT weight, K/V maps included."""
    expected = {name for name, _ in pipe.dit.named_parameters()} - {"res_embedding.weight"}  # popped by the caller
    missing, unexpected = sorted(expected - set(state_dict)), sorted(set(state_dict) - expected)
    if missing or unexpected:
        raise ValueError(f"{path}: has no LoRA tensors, so it must hold every DiT weight (a full fine-tune); "
                         f"{len(missing)} missing (e.g. {missing[:2]}), {len(unexpected)} unexpected "
                         f"(e.g. {unexpected[:2]})")
    pipe.dit.load_state_dict(state_dict, strict=False)
    print(f"Loaded {path}: full fine-tuned DiT, {len(state_dict)} tensors")


def load_dit_checkpoint(pipe, path):
    """Load a checkpoint of LoRA weights and every block's trained K/V maps, or a full fine-tune (no LoRA tensors).
    It is read to the CPU: LoRA fusing and ``load_state_dict`` copy it to the GPU one tensor at a time."""
    state_dict = _load_res_embedding(pipe, load_state_dict(path, torch_dtype=pipe.torch_dtype, device="cpu"))
    if not any(".lora_" in key for key in state_dict):
        _load_full_dit(pipe, path, state_dict)
        return
    kv_maps = {key: value for key, value in state_dict.items() if ".kv_maps." in key}
    lora = {key: value for key, value in state_dict.items() if ".kv_maps." not in key}
    expected = {key for key in pipe.dit.state_dict() if ".kv_maps." in key}
    missing = sorted(expected - set(kv_maps))
    other = sorted(key for key in lora if ".lora_" not in key)  # load_lora would drop them silently
    if missing or other:
        raise ValueError(f"{path}: needs LoRA tensors and all {len(expected)} K/V-map tensors, nothing else; "
                         f"{len(missing)} K/V-map tensors missing (e.g. {missing[:2]}), {len(other)} other "
                         f"tensors (e.g. {other[:2]})")
    pipe.load_lora(pipe.dit, state_dict=lora, alpha=1)
    _, unexpected = pipe.dit.load_state_dict(kv_maps, strict=False)
    assert not unexpected, f"unexpected K/V-map keys: {unexpected[:4]}"
    print(f"Loaded {path}: {len(lora)} LoRA tensors, {len(kv_maps)} K/V-map tensors")


def load_video_pipeline(model_id, kv_map_type, kv_map_rank, dit_checkpoint=None, mixer_ckpt=None, wan_dir=None,
                        device=None):
    """Load the MPEG pipeline (``wan/pipeline.py``) with the K/V-map attention.

    With ``dit_checkpoint`` (step 4's), it holds the LoRA and every block's trained K/V maps, or a full
    fine-tune's every DiT weight. Without it, the base model keeps exact 2x2 average/copy maps (the frozen
    model hr_predictor reads features from). ``mixer_ckpt`` loads the latent mixer. ``wan_dir``: local Wan weights
    (``wan_model_configs``). ``device``: default the current CUDA device (``cpu`` without CUDA).
    """
    if (kv_map_type == "average_delta") != (kv_map_rank is not None):
        raise ValueError("kv_map_rank is required by, and only accepted for, kv_map_type average_delta")
    if device is None:
        # safetensors maps a bare "cuda" to GPU 0, so torchrun ranks need their own index
        device = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    print("Loading the MPEG pipeline...")
    model_configs, tokenizer_config = wan_model_configs(model_id, wan_dir)
    pipe = load_mpeg_pipeline(
        torch_dtype=torch.bfloat16,
        device=device,
        model_id=model_id,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        kv_maps=True,
        kv_map_type=kv_map_type,
        kv_map_rank=kv_map_rank,
        latent_mixer_ckpt=mixer_ckpt,
    )
    if dit_checkpoint is not None:
        load_dit_checkpoint(pipe, dit_checkpoint)
    return pipe


class _PromptEncoderOffload:
    """``pipe.unit_runner`` that brings the T5 text encoder to the GPU for the prompt unit, which encodes the positive
    and the negative prompt (the only uses of T5 in one pipeline call), and sends it back to the CPU after it."""

    def __init__(self, runner):
        self.runner = runner

    def __call__(self, unit, pipe, *args):
        if unit.onload_model_names != ("text_encoder",):
            return self.runner(unit, pipe, *args)
        move_text_encoder(pipe, pipe.device)
        try:
            return self.runner(unit, pipe, *args)
        finally:
            move_text_encoder(pipe, "cpu")


def move_text_encoder(pipe, device):
    """Put T5 on ``device`` (a weight copy; the values do not change). Freed GPU memory goes back to the driver."""
    if pipe.text_encoder is not None:
        pipe.text_encoder.to(device)
        if str(device) == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def offload_prompt_encoder(pipe):
    """After this, T5 sits on the CPU, and every pipeline call brings it to the GPU only to encode the prompts, so it
    does not share the GPU with the denoising. Call it once, after loading."""
    if not isinstance(pipe.unit_runner, _PromptEncoderOffload):
        pipe.unit_runner = _PromptEncoderOffload(pipe.unit_runner)
        move_text_encoder(pipe, "cpu")
    return pipe
