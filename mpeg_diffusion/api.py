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

"""Public API: ``MPEGPipeline.from_pretrained(path)(prompt) -> (video, mask)``.

    from mpeg_diffusion import MPEGPipeline

    pipe = MPEGPipeline.from_pretrained("release/", model="14b")   # or a run folder of the scripts
    video, mask = pipe("A gray tabby cat jumps onto a sunny windowsill.", seed=0)
    pipe.save("cat.mp4")

``path`` is one of two folders.

A release folder holds the four files one model needs::

    config.json            the DiT's settings: model_id, kv_map_type, kv_map_rank, height, width, res_embedding
                           (written by train/dit.py next to the DiT checkpoints)
    dit.safetensors        step 4's checkpoint: the LoRA and every block's K/V maps, or a full fine-tune
    head.safetensors       step 5's object head, with its train_config.json next to it (model_id, height,
                           width, layer, dim, step, ...)
    train_config.json
    mixer.safetensors      step 3's latent mixer, resizers included

A run folder is ``$RUN`` of ``scripts/env.sh``: ``dit/step-<N>.safetensors`` (the highest N, with ``dit/config.json``),
``hr_predictor/object_detection/head.safetensors`` (with its ``train_config.json``) and ``mixer/mixer.safetensors``,
here or in the parent folder (steps 1-3 write the mixer to ``$OUT/mixer``, the parent of ``$RUN``).

``model`` (``"14b"`` or ``"1.3b"``) picks the preset of ``configs/models/``: the resolution, the object head's block,
the default seed and the default switch step. The files are checked against it before any model loads, and a mismatch
(a 1.3B head with ``model="14b"``, a head trained for another step) raises a ``ValueError`` that lists it. Files from
before the metadata existed still load, with a one-line warning. ``wan_dir`` is a folder holding the Wan weights
(``diffusion_pytorch_model*.safetensors``, ``models_t5_umt5-xxl-enc-bf16.pth``, ``Wan2.1_VAE.pth``,
``google/umt5-xxl/``) to use instead of a Hugging Face download.

``pipe(prompt, seed, negative_prompt, num_frames, steps, cfg_scale, switch_step)`` returns ``video``, a
[T, H, W, 3] uint8 numpy array, and ``mask``, the [T_lat, H / 32, W / 32] bool tensor of high-res blocks. Calling it
seeds torch, numpy and ``random`` with ``seed`` and turns cuDNN determinism on, so a seed reproduces a video.
The T5 text encoder sits on the CPU between calls: it is on the GPU only while the prompts are encoded.

This class wraps ``wan.pipeline.MPEGPipeline`` (the DiffSynth pipeline), which it holds as ``.pipe``.
"""

import os
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from diffsynth.utils.data import save_video

from .checkpoints import dit_metadata, head_metadata
from .config import ModelPreset, load_preset
from .hr_predictor.head_mask import ObjectHead
from .inference.generate import generate_video, seed_everything
from .inference.loader import check_inputs, check_run, load_video_pipeline, offload_prompt_encoder
from .wan.outline import outline_mask
from .wan.prompts import DEFAULT_NEGATIVE_PROMPT

RELEASE_FILES = {"dit": "dit.safetensors", "head": "head.safetensors", "mixer": "mixer.safetensors"}


class Files(NamedTuple):
    dit: Path
    head: Path
    mixer: Path


def find_files(path) -> Files:
    """The DiT checkpoint, the object head and the mixer in a release folder or a run folder (module docstring)."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"{path} is not a folder: pass a release folder or a run folder of the scripts")
    if (path / RELEASE_FILES["dit"]).is_file():
        files = Files(*(path / name for name in RELEASE_FILES.values()))
        looked = ", ".join(RELEASE_FILES.values())
    else:
        steps = sorted((p for p in (path / "dit").glob("step-*.safetensors") if re.fullmatch(r"step-\d+", p.stem)),
                       key=lambda p: int(p.stem[len("step-"):]))
        mixers = [path / "mixer" / "mixer.safetensors", path.resolve().parent / "mixer" / "mixer.safetensors"]
        files = Files(steps[-1] if steps else path / "dit" / "step-<N>.safetensors",
                      path / "hr_predictor" / "object_detection" / "head.safetensors",
                      next((m for m in mixers if m.is_file()), mixers[0]))
        looked = "dit/step-<N>.safetensors, hr_predictor/object_detection/head.safetensors, mixer/mixer.safetensors"
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise ValueError(f"{path} is neither a release folder nor a run folder: missing {missing} (looked for "
                         f"{looked})")
    return files


class MPEGPipeline:
    """Text to video with the MPEG mixed-resolution pipeline: ``MPEGPipeline.from_pretrained(path)(prompt)``."""

    def __init__(self, pipe, head_path, preset: ModelPreset, head_step=None, height=None, width=None):
        self.pipe = pipe
        self.preset = preset
        self.head_path = Path(head_path)
        self.head_step = preset.head_step if head_step is None else head_step
        self.height, self.width = height or preset.height, width or preset.width
        self.object_alpha = 0.4  # object_region's cut: background + alpha * (peak - background); lower = larger region
        self.last = None  # (video, mask) of the last call, for save()

    @classmethod
    def from_pretrained(cls, path, model="14b", device="cuda", wan_dir=None):
        """Load the pipeline from a release folder or a run folder (module docstring)."""
        files = find_files(path)
        return cls.from_files(files.dit, files.head, files.mixer, model=model, device=device, wan_dir=wan_dir)

    @classmethod
    def from_files(cls, dit, head, mixer, model="14b", device="cuda", wan_dir=None, *, height=None, width=None,
                   kv_map_type=None, kv_map_rank=None, model_id=None, switch_step=None):
        """Load the pipeline from the three files. The keyword arguments override the preset (``height``, ``width``,
        ``model_id``) or the checkpoint's ``config.json`` (``kv_map_type``, ``kv_map_rank``); ``switch_step`` is
        checked against the head before anything loads."""
        preset = load_preset(model)
        height, width = height or preset.height, width or preset.width
        model_id = model_id or preset.model_id
        sidecar = dit_metadata(dit)
        base = sidecar or {"kv_map_type": preset.kv_map_type, "kv_map_rank": preset.kv_map_rank}
        if kv_map_type is None:
            kv_map_type, kv_map_rank = base["kv_map_type"], base["kv_map_rank"] if kv_map_rank is None else kv_map_rank
        elif kv_map_rank is None and kv_map_type == base["kv_map_type"]:
            kv_map_rank = base["kv_map_rank"]
        head_step = (head_metadata(head) or {}).get("step", preset.head_step)
        check_run(height=height, width=width)
        if switch_step is not None and switch_step != head_step:
            raise ValueError(f"the head {head} reads step {head_step} features; pass switch_step={head_step}, "
                             f"got {switch_step}")
        head_dim = ObjectHead(str(head), (1, 1, 1)).feature_dim
        check_inputs(preset=preset, height=height, width=width, switch_step=head_step, dit_checkpoint=str(dit),
                     head=str(head), kv_map_type=kv_map_type, kv_map_rank=kv_map_rank, model_id=model_id,
                     object_layer=preset.object_layer, head_dim=head_dim)
        if str(device) == "cuda":  # safetensors maps a bare "cuda" to GPU 0
            device = f"cuda:{torch.cuda.current_device()}"
        pipe = load_video_pipeline(model_id, kv_map_type, kv_map_rank, dit_checkpoint=str(dit),
                                   mixer_ckpt=str(mixer), wan_dir=wan_dir, device=device)
        offload_prompt_encoder(pipe)
        return cls(pipe, head, preset, head_step=head_step, height=height, width=width)

    def __call__(self, prompt, seed=None, negative_prompt=None, num_frames=81, steps=50, cfg_scale=5.0,
                 switch_step=None):
        """One video: ``(video, mask)``. ``seed`` default: the preset's. ``negative_prompt`` default: Wan's canonical
        one. ``switch_step`` default: the preset's, which must be the step the head was trained on."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        seed = self.preset.seed if seed is None else int(seed)
        switch_step = self.head_step if switch_step is None else switch_step
        check_run(height=self.height, width=self.width, num_frames=num_frames, steps=steps, switch_step=switch_step)
        if switch_step != self.head_step:
            raise ValueError(f"the head {self.head_path} reads step {self.head_step} features; pass "
                             f"switch_step={self.head_step} (or leave it out), got {switch_step}")
        length, rows, cols = (num_frames - 1) // 4 + 1, self.height // 32, self.width // 32
        head = ObjectHead(str(self.head_path), (length, rows, cols)).to(self.pipe.device).eval()
        seed_everything(seed)
        video, mask = generate_video(
            self.pipe, head, prompt=prompt, negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT,
            height=self.height, width=self.width, num_frames=num_frames, steps=steps, cfg_scale=cfg_scale,
            seed=seed, switch_step=switch_step, object_alpha=self.object_alpha, object_layer=self.preset.object_layer)
        self.last = (video, mask)
        return video, mask

    def save(self, path, video=None, mask=None, fps=15, quality=5, outline=False):
        """Write ``video`` ([T, H, W, 3] uint8; default: the last call's) to ``path`` (mp4). With ``outline``, also
        ``<path stem>_with_mask.mp4``, the high-res region outlined (``mask`` default: the last call's)."""
        if video is None:
            if self.last is None:
                raise ValueError("nothing to save: call the pipeline first, or pass video=")
            video, last_mask = self.last
            mask = last_mask if mask is None else mask
        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        save_video(np.asarray(video), path, fps=fps, quality=quality)
        if outline:
            if mask is None:
                raise ValueError("outline=True needs the mask")
            stem, _ = os.path.splitext(path)
            save_video(outline_mask(video, mask, video.shape[1], video.shape[2]), f"{stem}_with_mask.mp4", fps=fps,
                       quality=quality)
        return path
