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

"""Training logger: loss lines, weight checkpoints and preview videos.

``PreviewLogger`` is DiffSynth's ``ModelLogger`` (``step-N.safetensors`` every ``save_steps``, ``epoch-N.safetensors``,
a last ``step-N.safetensors`` at the end) plus a printed loss, optional Weights & Biases logging and a preview video
of each sample prompt every ``log_video_steps`` steps. A preview runs the sampler with one fixed mask, the centre half
of the blocks, from step 0, and the mixer decodes it. It leaves the training scheduler and every random stream as it
found them.
"""

import os
from pathlib import Path

import torch
from diffsynth.diffusion.logger import ModelLogger
from diffsynth.utils.data import save_video

from .layout import state_from_mask
from .outline import outline_mask
from .prompts import DEFAULT_NEGATIVE_PROMPT


def preview_mask(length, height, width):
    """The preview videos' mask, ``[length, height / 32, width / 32]`` bool: the middle half of the block rows and of
    the block columns (a quarter of the blocks), in every latent frame."""
    rows, cols = height // 32, width // 32
    mask = torch.zeros(length, rows, cols, dtype=torch.bool)
    mask[:, rows // 4: rows - rows // 4, cols // 4: cols - cols // 4] = True
    return mask


def read_prompts(path):
    """The stripped, non-empty lines of the prompts file."""
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


class PreviewLogger(ModelLogger):
    def __init__(self, output_path, remove_prefix_in_ckpt="pipe.dit.", use_wandb=False, wandb_project="mpeg-diffusion",
                 wandb_run_name=None, wandb_config=None, log_video_steps=1000,
                 sample_prompts="configs/sample_prompts.txt", sample_num_inference_steps=30, sample_seed=42,
                 sample_cfg_scale=5.0, sample_height=480, sample_width=832, sample_num_frames=81):
        super().__init__(output_path, remove_prefix_in_ckpt)
        self.use_wandb, self.wandb_project, self.wandb_run_name = use_wandb, wandb_project, wandb_run_name
        self.wandb_config = wandb_config or {}
        self.wandb = None
        self.log_video_steps = log_video_steps
        self.prompts = read_prompts(sample_prompts)
        self.sample = dict(num_inference_steps=sample_num_inference_steps, seed=sample_seed, cfg_scale=sample_cfg_scale,
                           height=sample_height, width=sample_width, num_frames=sample_num_frames)
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb
            except ImportError:
                print("Weights & Biases is not installed: logging to it is off (pip install wandb)")
        self.wandb_started = False

    def on_step_end(self, accelerator, model, save_steps=None, loss=None, **kwargs):
        if self.wandb is not None and not self.wandb_started and accelerator.is_main_process:
            self.wandb.init(project=self.wandb_project, name=self.wandb_run_name, config=self.wandb_config,
                            resume="allow")
            self.wandb_started = True
        super().on_step_end(accelerator, model, save_steps, **kwargs)
        if loss is not None and accelerator.is_main_process:
            value = float(loss.detach())
            print(f"[step {self.num_steps:6d}]  loss = {value:.6f}", flush=True)
            if self.wandb_started:
                self.wandb.log({"train/loss": value}, step=self.num_steps)
        if self.log_video_steps > 0 and self.num_steps % self.log_video_steps == 0:
            self.render_previews(accelerator, accelerator.unwrap_model(model).pipe)

    def render_previews(self, accelerator, pipe):
        """One video and one outlined video per prompt, in ``<output_path>/samples/step_<N>/``, spread over the ranks
        (rank r renders prompts r, r + R, ... for R = min(prompts, ranks on this node))."""
        accelerator.wait_for_everyone()
        folder = Path(self.output_path) / "samples" / f"step_{self.num_steps:08d}"
        renderers = min(len(self.prompts), int(os.environ.get("LOCAL_WORLD_SIZE", accelerator.num_processes)))
        if accelerator.process_index < renderers:
            folder.mkdir(parents=True, exist_ok=True)
            for index in range(accelerator.process_index, len(self.prompts), renderers):
                self.render_one(pipe, index, folder)
        accelerator.wait_for_everyone()
        if self.wandb_started:
            for path in sorted(folder.glob("*.mp4")):
                self.wandb.log({f"validation/{path.stem}": self.wandb.Video(str(path), fps=15, format="mp4")},
                               step=self.num_steps)

    def render_one(self, pipe, index, folder):
        sample = self.sample
        length = (sample["num_frames"] - 1) // 4 + 1
        mask = preview_mask(length, sample["height"], sample["width"])
        layout = state_from_mask(mask, sample["height"], sample["width"], sample["num_frames"], pipe.device)
        torch.cuda.empty_cache()
        try:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(sample["seed"] + index)
                video = pipe(prompt=self.prompts[index], negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                             height=sample["height"], width=sample["width"], num_frames=sample["num_frames"],
                             cfg_scale=sample["cfg_scale"], num_inference_steps=sample["num_inference_steps"],
                             seed=sample["seed"] + index, tiled=True, layout=layout)
        finally:
            pipe.scheduler.set_timesteps(1000, training=True)
            torch.cuda.empty_cache()
        save_video(video, str(folder / f"{index + 1:04d}.mp4"), fps=15, quality=5)
        save_video(outline_mask(video, mask, sample["height"], sample["width"]),
                   str(folder / f"{index + 1:04d}_outlined.mp4"), fps=15, quality=5)
