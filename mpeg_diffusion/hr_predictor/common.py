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

"""Shared by preprocess.py, train.py and visualization.py: paths and constants; the cache clips'
captions; the frozen kvmap model (load_pipe), its pure-240 forward at the head's step (HeadStepForward: empty
high-res mask, so packed token i is 240-grid token i, row-major over 21 x 15 x 26) and block hooks; the labels L
(LPIPS) and S (subject); the target, loss and metrics; the training helpers; the drawing.

The model-dependent settings (resolution, DiT width, the head's block and step, the model id, the K/V map) come from
the ``ModelPreset`` (``config.py``, ``configs/models/``) that each function takes; the clip cache and the split are
command-line flags (``add_run_arguments``).
"""

import json
import math
from pathlib import Path

import lpips
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffsynth.pipelines.wan_video import WanVideoUnit_PromptEmbedder
from diffsynth.utils.data import save_video
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from ..clips import VideoClipDataset
from ..config import add_model_argument
from ..inference.loader import load_video_pipeline
from ..runtime import work_dir
from ..wan.layout import state_from_mask

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Paths and constants; the split and the cache of real clips
# ---------------------------------------------------------------------------

HR_PREDICTOR_DIR = work_dir() / "hr_predictor"
DATA = HR_PREDICTOR_DIR / "data"  # subjects.json, subject_labels/clip_<index>.pt (scripts/env.sh passes its own)
DEFAULT_CACHE = work_dir() / "mixer_cache"  # one file per real clip: latent_480, latent_240 (--cache_dir)
DEFAULT_SPLIT = HR_PREDICTOR_DIR / "split.json"  # make_split.py writes it (--split)
SUBJECT = DATA / "subject_labels"

T, STEPS = 81, 50
SHIFT = 5.0  # the pipeline's sigma_shift
CELL = 16    # px of a 240 token
LT = (T - 1) // 4 + 1                   # 21 latent frames
LATENT_DIM = {"z240": 64, "z480": 256}  # a 240 token's 16 channels x 2x2 (z240) / 4x4 (z480) latent px
BUDGET = 0.25
EVAL_CLIPS = (0, 5000, 10000, 15000, 20000)
TRAIN_SEED_BASE = 10_000_000           # training sample s: seed TRAIN_SEED_BASE + s (never an eval seed)
TILED = dict(tiled=True, tile_size=(30, 52), tile_stride=(15, 26))  # what the pipeline's own decode uses


def add_run_arguments(parser, cache=True, split=True):
    """``--model`` and the files of the run: ``--cache_dir`` (the clip cache) and ``--split``."""
    add_model_argument(parser)
    if cache:
        parser.add_argument("--cache_dir", default=str(DEFAULT_CACHE),
                            help="create_training_data.py's clip cache (default: $WORKDIR/mixer_cache)")
    if split:
        parser.add_argument("--split", default=str(DEFAULT_SPLIT),
                            help="make_split.py's train / eval split of the cache (default: "
                                 "$WORKDIR/hr_predictor/split.json)")


def clip_path(cache_dir, index):
    return Path(cache_dir) / f"{index // 1000:04d}" / f"{index:07d}.safetensors"


def captions(indices, preset, data_path, validation=False, frames=T):
    """``{index: (caption, source frame count)}`` of the clips the cache was encoded from, without reading video.

    The frame count flags sources shorter than ``frames`` (default 81, Wan's length; None when the dataset does not
    know it). ``validation`` reads the held-out clips, which ``create_training_data.py --validation`` encodes.
    """
    clips = VideoClipDataset(data_path, preset.height, preset.width, frames, validation)
    return {index: clips.caption(index) for index in indices}


def load_split(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Model: the frozen kvmap pipeline, its forward at the head's step, block hooks
# ---------------------------------------------------------------------------

def load_pipe(preset, lora_path=None):
    """The frozen Wan model: with ``lora_path``, that kvmap LoRA checkpoint on it (the preset's K/V maps); else the
    base model (the pure-240 forward never uses the K/V maps: plain Wan2.1)."""
    pipe = load_video_pipeline(
        preset.model_id,
        kv_map_type=preset.kv_map_type if lora_path else "linear",
        kv_map_rank=preset.kv_map_rank if lora_path else None,
        dit_checkpoint=lora_path)
    pipe.scheduler.set_timesteps(STEPS, shift=SHIFT)
    pipe.dit.requires_grad_(False)
    pipe.dit.eval()
    return pipe


def encode_prompt(pipe, prompt):
    unit = next(u for u in pipe.units if isinstance(u, WanVideoUnit_PromptEmbedder))
    pipe.load_models_to_device(unit.onload_model_names)
    with torch.no_grad():
        return unit.encode_prompt(pipe, prompt)


def latent_frames(frames):
    """Latent frames of a ``frames``-frame clip (the VAE packs 4 frames per latent frame after the first)."""
    return (frames - 1) // 4 + 1


def pooled_eps(seed, device, dtype, preset, frames=T):
    """The 240 track's noise as training draws it: 480 noise, 2x2-pooled x2 (unit variance), for a ``frames``-frame
    clip (default 81)."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(1, 16, latent_frames(frames), preset.height // 8, preset.width // 8, generator=generator)
    return (F.interpolate(noise, scale_factor=(1, 0.5, 0.5), mode="trilinear") * 2)[0].to(device, dtype)


def empty_state(device, preset, frames=T):
    """A ``preset.height`` x ``preset.width`` ResolutionLayout of ``frames`` frames with no HR token: every token is
    a 240 token."""
    return state_from_mask(torch.zeros(latent_frames(frames), *preset.grid, dtype=torch.bool), preset.height,
                           preset.width, frames, device=device)


class HeadStepForward:
    """One frozen pure-240 forward at the preset's ``head_step``; returns what the labels need (block outputs:
    BlockHooks)."""

    def __init__(self, pipe, preset, frames=T):
        self.pipe = pipe
        self.models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        pipe.load_models_to_device(pipe.in_iteration_models)
        self.state = empty_state(pipe.device, preset, frames)
        self.timestep = pipe.scheduler.timesteps[preset.head_step]
        self.sigma = float(pipe.scheduler.sigmas[preset.head_step])
        self.hr = torch.zeros(1, 16, latent_frames(frames), preset.height // 8, preset.width // 8, device=pipe.device,
                              dtype=pipe.torch_dtype)

    @torch.no_grad()
    def __call__(self, z240, eps, context):
        """``{v [16,21,30,52], x_t, sigma}`` for z240 noised with eps at the head step."""
        pipe = self.pipe
        x_t = pipe.scheduler.add_noise(z240, eps, self.timestep)
        t_in = self.timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        _, v = pipe.model_fn(**self.models, latents=self.hr, latents_lr=x_t[None], timestep=t_in, context=context,
                             layout=self.state)
        return {"v": v[0], "x_t": x_t, "sigma": self.sigma}


EPS = 1e-6


def key(block):
    return f"block{block:02d}"


class BlockHooks:
    """Keeps the outputs of ``dit.blocks[l]``, l in ``blocks``, from the last forward."""

    def __init__(self, pipe, blocks, preset, frames=T):
        self.preset = preset
        self.frames = frames
        self.outputs = {}
        self.handles = [pipe.dit.blocks[b].register_forward_hook(self._keeper(key(b))) for b in blocks]

    def _keeper(self, name):
        def hook(module, inputs, output):
            self.outputs[name] = output.detach()
        return hook

    def raw(self):
        """``{block<l>: [tokens, dim] bf16 block output}`` of the last forward (8190 tokens at 81 frames; dim: 1536 on
        1.3B, 5120 on 14B)."""
        raw = {name: x[0] for name, x in self.outputs.items()}
        for name, x in raw.items():
            assert x.shape == (self.preset.tokens(self.frames), self.preset.dim), (name, x.shape)
        return raw


def normalize(x):
    """fp32 head input of a block output: LayerNorm without affine."""
    return F.layer_norm(x.float(), (x.shape[-1],), eps=EPS)


# ---------------------------------------------------------------------------
# Labels: pixel decode, LPIPS L, subject S
# ---------------------------------------------------------------------------

CELL480 = 2 * CELL  # 32 px per 240 token at 480
NET = "alex"
CHUNK = 12


def decode_float(pipe, z):
    """[81, 3, H, W] float32 in [-1, 1] on the GPU: the pipeline's tiled decode of one [16, 21, h, w] latent."""
    with torch.no_grad():
        video = pipe.vae.decode(z[None].to(device=pipe.device, dtype=pipe.torch_dtype), device=pipe.device,
                                **TILED)
    return video[0].to(pipe.device).float().clamp(-1, 1).permute(1, 0, 2, 3).contiguous()


def upsample(frames240):
    """[81, 3, 240, 416] -> [81, 3, 480, 832], bicubic per frame, clamped to [-1, 1]."""
    return F.interpolate(frames240, scale_factor=2, mode="bicubic", align_corners=False).clamp(-1, 1)


def token_pool(per_px):
    """[F, 480, 832] -> [(F - 1) / 4 + 1, 15, 26] (F = 81: [21, 15, 26]): mean over each token's 32x32 px and its latent
    frame's video frames."""
    cells = F.avg_pool2d(per_px[:, None], CELL480)[:, 0]
    return torch.cat([cells[:1], cells[1:].unflatten(0, (latent_frames(len(per_px)) - 1, 4)).mean(1)])


def make_lpips(device):
    return lpips.LPIPS(net=NET, spatial=True, verbose=False).to(device).eval().requires_grad_(False)


@torch.no_grad()
def lpips_map(net, a, b, chunk=CHUNK):
    """[81, 1, H, W] spatial LPIPS of two [81, 3, H, W] videos in [-1, 1]."""
    return torch.cat([net(a[i:i + chunk], b[i:i + chunk], normalize=False) for i in range(0, len(a), chunk)])


def label_l(net, frames240, gt480):
    """[21, 15, 26] L of one decoded 240 video [81, 3, 240, 416] against GT480 [81, 3, 480, 832]."""
    return token_pool(lpips_map(net, upsample(frames240), gt480)[:, 0])


def load_subject(index, preset, folder=SUBJECT):
    """``(S [21, 15, 26] in {0, 1}, keep [21] bool)``: the clip's subject label (from ``folder``, preprocess.py's
    subject_labels/) and its frames with something to rank."""
    S = torch.load(Path(folder) / f"clip_{index:07d}.pt", weights_only=False)["S"]
    count = S.flatten(1).sum(1)
    return S, (count > 0) & (count < math.prod(preset.grid))


def usable_clips(indices, preset, folder=SUBJECT):
    return [i for i in indices if load_subject(i, preset, folder)[1].any()]


# ---------------------------------------------------------------------------
# Target, loss and metrics
# ---------------------------------------------------------------------------

def make_target(label, eps=1e-6):
    """log(label + eps) standardized within each latent frame."""
    log = torch.log(label + eps)
    mean = log.mean(dim=(-2, -1), keepdim=True)
    std = log.std(dim=(-2, -1), keepdim=True, unbiased=False).clamp_min(eps)
    return ((log - mean) / std).detach()


def region_selector_loss(prediction, target):
    """Train scalar values and their within-frame top-k ordering: smooth L1 plus a KL ranking term."""
    assert prediction.shape == target.shape, (prediction.shape, target.shape)
    prediction = prediction.float()
    target = target.float().detach()

    regression = F.smooth_l1_loss(prediction, target)
    pred_flat = prediction.flatten(0, 1).flatten(1)
    target_flat = target.flatten(0, 1).flatten(1)
    target_prob = F.softmax(target_flat, dim=-1)
    ranking = F.kl_div(
        F.log_softmax(pred_flat, dim=-1),
        target_prob,
        reduction="batchmean",
    )
    total = regression + ranking
    return total, {
        "selector_loss": total.detach(),
        "selector_regression": regression.detach(),
        "selector_ranking": ranking.detach(),
    }


@torch.no_grad()
def region_selector_metrics(prediction, target, raw_target, *, budget_fraction=0.25):
    """Cheap training diagnostics aligned with fixed-budget selection."""
    pred = prediction.float().flatten(0, 1).flatten(1)
    normalized = target.float().flatten(0, 1).flatten(1)
    raw = raw_target.float().flatten(0, 1).flatten(1)

    pred_centered = pred - pred.mean(-1, keepdim=True)
    target_centered = normalized - normalized.mean(-1, keepdim=True)
    correlation = (
        (pred_centered * target_centered).sum(-1)
        / (pred_centered.norm(dim=-1) * target_centered.norm(dim=-1)).clamp_min(1e-12)
    ).mean()

    budget = max(1, round(budget_fraction * pred.shape[-1]))
    pred_indices = pred.topk(budget, dim=-1).indices
    oracle_indices = raw.topk(budget, dim=-1).indices
    pred_mask = torch.zeros_like(pred, dtype=torch.bool).scatter_(-1, pred_indices, True)
    oracle_mask = torch.zeros_like(raw, dtype=torch.bool).scatter_(-1, oracle_indices, True)
    overlap = (pred_mask & oracle_mask).sum(-1).float().div(budget).mean()
    total_mass = raw.sum(-1).clamp_min(1e-12)
    captured = (raw * pred_mask).sum(-1).div(total_mass).mean()
    oracle_captured = (raw * oracle_mask).sum(-1).div(total_mass).mean()

    return {
        "selector_correlation": correlation,
        "selector_topk_overlap": overlap,
        "selector_captured_grad": captured,
        "selector_oracle_captured_grad": oracle_captured,
        "selector_prediction_std": prediction.float().std(unbiased=False),
    }


# ---------------------------------------------------------------------------
# Training helpers: the head, the logged metrics, the seeded clip order, saving a head
# ---------------------------------------------------------------------------

METRICS = ("selector_loss", "selector_regression", "selector_ranking", "selector_correlation",
           "selector_topk_overlap", "selector_captured_grad", "selector_oracle_captured_grad",
           "selector_prediction_std")


def new_head(dim):
    head = nn.Linear(dim, 1)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return head


def head_scores(head, feature, preset):
    """[N, dim] fp32 feature (or [N, 256] z480 latent tokens), N = 8190 on 1.3B at 81 frames -> [N / (h w), h, w]
    scores, [21, 15, 26] on 1.3B (token i is grid flat index i)."""
    return head(feature)[:, 0].view(-1, *preset.grid)


def latent_tokens(z, preset):
    """[16, T, 15p, 26p] latent -> [T * 15 * 26, 16 p^2] fp32 (p = 2: z240, p = 4: z480): each 240 token's 16 channels
    x pxp latent px, tokens in the feature's row-major (T, 15, 26) order (1.3B; the preset's grid; T = 21 at 81
    frames, so 8190 tokens)."""
    rows, cols = preset.grid
    length, p = z.shape[1], z.shape[-1] // cols
    return z.float().view(16, length, rows, p, cols, p).permute(1, 2, 4, 0, 3, 5).reshape(
        length * rows * cols, 16 * p * p)


def sample_clip(s, train_clips, seed):
    n = len(train_clips)
    return train_clips[int(np.random.default_rng(seed + s // n).permutation(n)[s % n])]


def save_head(head, path):
    save_file({k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}, str(path))


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

FRAME = 40
INFERNO = matplotlib.colormaps["inferno"]


def to_240(frames, preset):
    return np.stack([np.asarray(Image.fromarray(f).resize((preset.low_width, preset.low_height), Image.BICUBIC))
                     for f in frames])


def decode(pipe, z):
    """[81, 480, 832, 3] uint8 frames of one [16, 21, 60, 104] z480 latent (a z240 gives [81, 240, 416, 3])."""
    with torch.no_grad():
        video = pipe.vae.decode(z[None].to(device=pipe.device, dtype=pipe.torch_dtype), device=pipe.device, **TILED)
    return np.stack([np.asarray(f) for f in pipe.vae_output_to_video(video)])


def overlay(label_map, frames):
    """The log label, colour range p1-p99 of this map, on inferno at alpha 0.5 over frames; plus the range."""
    log = np.log10(label_map + 1e-12)
    lo, hi = np.percentile(log, [1, 99])
    heat = INFERNO(np.clip((log - lo) / (hi - lo), 0, 1))[..., :3].astype(np.float32) * 255
    heat = heat.repeat(CELL, axis=1).repeat(CELL, axis=2)
    frame_to_latent = (np.arange(len(frames)) + 3) // 4
    return (0.5 * frames + 0.5 * heat[frame_to_latent]).astype(np.uint8), (lo, hi)


def caption(frame, text):
    tile = Image.fromarray(frame)
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, 6 * len(text) + 12, 20), fill=(0, 0, 0))
    draw.text((6, 4), text, fill=(255, 255, 255))
    return tile


def save_frames(frames, path):
    save_video([f if isinstance(f, Image.Image) else Image.fromarray(f) for f in frames], path, fps=16, quality=9)
