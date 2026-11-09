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

"""Train the latent mixer on the cached (480, 240) latent pairs.

Every step takes one cached clip, takes its mask from the for_training head (``--latent_head``) on its
latent_480 -- the masks DiT training uses -- builds the two half-valid tracks generation would hand the
decode, and asks the mixer for the full 480 latent. The target is the clip's real 480 latent, scored like
mixed-res-dit's resizers were trained (arXiv 2511.19778, Appendix 0.C), with a different latent weight:

    latent_weight * L1(latent) + L1(pixels) + lpips_weight * LPIPS(pixels)     (0.5, 1, 0.1; the paper's: 0.01)

The pixel terms go through the real Wan decoder, because the seam is a property of *that* decoder. A
whole clip cannot be backpropagated through it, so each step decodes one window of latent frames, and
the target is decoded over the same window so the decoder's own error cancels. ``--edge_weight`` adds
weight in a band (EDGE_RADIUS latent cells) around the high-res region's boundary.

Only the 240 track is augmented (noise and a per-channel gain, NOISE_STD and GAIN_JITTER). Real generations
disagree slightly across the region's edge while a cached pair never does, and the mixer should learn to bend
the background towards the 480 region rather than the other way round.

Run from the repo root, one process per GPU (``python -m``: the system ``torchrun`` skips the venv):
  python -m torch.distributed.run --nproc_per_node 8 -m mpeg_diffusion.mixer.train \
      --config_path configs/mixer_config.yaml --opts model=14b cache_dir=work/mixer_cache \
      latent_head=<the for_training head.safetensors>

The upscaler's learned layers are trained too (fp32, at ``--upscaler_lr``); ``--no-train_upscaler`` freezes them.

``--val_cache_dir`` (a ``create_training_data.py --validation`` cache) validates every ``--val_every`` steps and saves
sample videos, logged to ``--wandb_project``. ``--config_path configs/mixer_config.yaml [--opts key=value ...]``
reads the flags from a yaml.
"""

import argparse
import contextlib
import functools
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffsynth.utils.data import save_video
from safetensors.torch import load_file

from ..checkpoints import check_latent_head
from ..config import add_model_argument, fill_from_preset, load_preset, parse_args_with_config
from ..hr_predictor.head_mask import LatentHead
from ..runtime import work_dir
from ..wan.layout import state_from_mask
from .create_training_data import build_encoder
from .latent_mixer import LatentMixer
from .latent_resizer import build_resizer_pair

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"  # only its VAE is used
EDGE_RADIUS = 4  # latent cells (32 px)
LPIPS_FRAMES = 4  # decoded frames per step the LPIPS term scores
NOISE_STD, GAIN_JITTER = 0.05, 0.05  # 240-track augmentation: noise, per-channel gain
NUM_WORKERS = 2


class LatentPairDataset(torch.utils.data.Dataset):
    """The (latent_480, latent_240) pairs ``create_training_data.py`` wrote, one file per clip."""

    def __init__(self, cache_dir):
        self.paths = sorted(Path(cache_dir).glob("*/*.safetensors"))
        if not self.paths:
            raise FileNotFoundError(f"no cached latents under {cache_dir}; run create_training_data.py first")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        clip = load_file(self.paths[index])
        return clip["latent_480"], clip["latent_240"]


@functools.lru_cache
def load_latent_head(path, device):
    return LatentHead(path).to(device)


def clip_layout(args, z480, device):
    """The clip's head mask: ``--latent_head`` on its [1, 16, T, H, W] latent_480, as DiT training does
    (wan/loss.py)."""
    mask = load_latent_head(args.latent_head, device)(z480[0])
    return state_from_mask(mask, args.height, args.width, args.num_frames, device)


def edge_band(region, radius):
    """1 within ``radius`` latent cells of the high-res region's boundary, on both sides, per latent frame."""
    kernel, pad = (1, 2 * radius + 1, 2 * radius + 1), (0, radius, radius)
    dilated = F.max_pool3d(region, kernel, stride=1, padding=pad)
    eroded = -F.max_pool3d(-region, kernel, stride=1, padding=pad)
    return dilated - eroded


def to_pixel_mask(mask):
    """A latent-grid mask on the pixel grid the Wan VAE decodes it to: 8x spatially, 4x in time.

    The first latent frame becomes one output frame and every later one becomes four, so the expansion
    has to drop the three frames a naive 4x repeat invents at the front.
    """
    mask = mask.repeat_interleave(8, dim=-1).repeat_interleave(8, dim=-2)
    return mask.repeat_interleave(4, dim=2)[:, :, 3:]


def augment_background(z240, noise_std=NOISE_STD, gain=GAIN_JITTER):
    """Perturb only the 240 track, so the mixer learns to trust the 480 region."""
    if noise_std > 0:
        z240 = z240 + noise_std * torch.randn_like(z240)
    if gain > 0:
        channels = torch.empty(1, z240.shape[1], 1, 1, 1, device=z240.device, dtype=z240.dtype)
        channels.uniform_(1 - gain, 1 + gain)
        z240 = z240 * channels
    return z240


def weighted_l1(prediction, target, weight):
    """L1 averaged over the weighted elements, so the value does not move with the weight's support."""
    error = (prediction.float() - target.float()).abs().mean(dim=1, keepdim=True)
    return (error * weight).sum() / weight.sum().clamp(min=1e-6)


def decode_window(vae, latents, start, frames):
    """Decode ``frames`` latent frames with the real Wan decoder, gradients intact."""
    return vae.model.decode(latents[:, :, start:start + frames].to(vae.model.conv2.weight.dtype), vae.scale)


def training_step(args, mixer, vae, lpips_net, z480, z240, layout, measure_baseline=False, augment=True):
    """One step's losses, and the pieces worth printing.

    ``measure_baseline`` also scores the resizer-only latent the mixer starts from, which costs one extra
    decode, so the loop only asks for it on the steps it logs. ``augment`` perturbs the 240 track (training).
    """
    region = layout.latent_pixel_mask.to(dtype=z480.dtype, device=z480.device)
    prediction, baseline = mixer(z480, augment_background(z240) if augment else z240,
                                 layout, return_baseline=True)

    # Emphasis on the band around the region's boundary, where the measured gap to the pixel blend sits.
    emphasis = 1 + args.edge_weight * edge_band(region, EDGE_RADIUS)
    # The latent term only covers the background: inside the region the output is z480 by construction.
    loss_latent = weighted_l1(prediction, z480, (1 - region) * emphasis)

    # The pixel term covers the whole frame. A background latent reaches pixels well inside the region
    # through the decoder's receptive field -- that leakage costs ~0.9 dB there even when every region
    # latent is exact, so masking the region out of this term would hide it from the mixer.
    start = random.randint(0, max(0, z480.shape[2] - args.window)) if args.window < z480.shape[2] else 0
    decoded = decode_window(vae, prediction, start, args.window)
    with torch.no_grad():
        target = decode_window(vae, z480, start, args.window)
    pixel_weight = to_pixel_mask(emphasis[:, :, start:start + args.window])
    loss_pixel = weighted_l1(decoded, target, pixel_weight)

    # LPIPS on a few frames only: VGG over a whole decoded window costs more than it tells us.
    picks = torch.randperm(decoded.shape[2], device=decoded.device)[:LPIPS_FRAMES]
    pair = [x[:, :, picks].transpose(1, 2).flatten(0, 1).float().clamp(-1, 1) for x in (decoded, target)]
    loss_lpips = lpips_net(pair[0], pair[1]).mean()

    loss = args.latent_weight * loss_latent + loss_pixel + args.lpips_weight * loss_lpips
    parts = {"latent": loss_latent, "pixel": loss_pixel, "lpips": loss_lpips}

    # What actually has to improve: the same terms for the resizer-only latent the mixer starts from. The
    # raw losses are dominated by content the mixer cannot change, so only these differences are readable.
    gain = {}
    if measure_baseline:
        with torch.no_grad():
            base_decoded = decode_window(vae, baseline, start, args.window)
            gain = {"d_latent": weighted_l1(baseline, z480, (1 - region) * emphasis) - loss_latent,
                    "d_pixel": weighted_l1(base_decoded, target, pixel_weight) - loss_pixel}
    return loss, parts, gain


@contextlib.contextmanager
def swapped_in(mixer, weights):
    """Run the block with ``weights`` (a ``trainable_state_dict``, e.g. the EMA) loaded, then restore the live ones."""
    live = {name: value.detach().clone() for name, value in mixer.trainable_state_dict().items()}
    mixer.load_state_dict(weights, strict=False)
    try:
        yield
    finally:
        mixer.load_state_dict(live, strict=False)


def build(args, device):
    """The mixer, the frozen Wan VAE the pixel losses go through, and LPIPS.

    The mixer starts from mixed-res-dit's resizers (checkpoints/resizer/, scripts/0_setup_model.sh) and a zero
    correction.
    """
    upscaler, downscaler = build_resizer_pair(device)
    mixer = LatentMixer(upscaler, downscaler).to(device)
    if args.train_upscaler:
        mixer.unfreeze_upscaler()

    pipe, _ = build_encoder(MODEL_ID, device, torch.bfloat16)
    vae = pipe.vae.requires_grad_(False)

    import lpips
    lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(device).requires_grad_(False).eval()
    return mixer, vae, lpips_net


@torch.no_grad()
def evaluate(args, mixer, vae, lpips_net, dataset, step, wandb_run):
    """Validation losses over the first ``--num_val_clips`` clips, then sample videos of the first four.

    Every rank calls this, with the unwrapped mixer. Clips are scored whole, under each clip's own head mask and
    without augmentation, so the losses repeat across calls but sit on a different scale from the train loss.
    """
    distributed = dist.is_initialized()
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    device = "cuda"
    latent_frames = (args.num_frames - 1) // 4 + 1
    val_args = argparse.Namespace(**{**vars(args), "window": latent_frames})
    terms = ["latent", "pixel", "lpips"]
    keys = ["loss", *terms, "d_latent", "d_pixel"]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        # Sums and counts rather than means, so ranks with fewer clips (or none) weigh in correctly.
        sums = torch.zeros(len(keys), dtype=torch.float64, device=device)
        count = torch.zeros((), dtype=torch.float64, device=device)
        for index in range(rank, min(args.num_val_clips, len(dataset)), world):
            z480, z240 = (z.unsqueeze(0).to(device) for z in dataset[index])
            layout = clip_layout(args, z480, device)
            loss, parts, gain = training_step(val_args, mixer, vae, lpips_net, z480, z240, layout,
                                              measure_baseline=True, augment=False)
            values = {"loss": loss, **parts, **gain}
            sums += torch.stack([values[key].double() for key in keys])
            count += 1
        if distributed:
            dist.all_reduce(sums)
            dist.all_reduce(count)

        if rank == 0:
            val = dict(zip(keys, (sums / count.clamp(min=1)).tolist()))
            print(f"[train_mixer] val step {step} ({int(count)} clips) loss {val['loss']:.4f} "
                  + " ".join(f"{key} {val[key]:.4f}" for key in terms)
                  + " | vs resizer: " + " ".join(f"{key[2:]} {val[key]:+.2e}" for key in ("d_latent", "d_pixel")),
                  flush=True)
            if wandb_run is not None:
                wandb_run.log({f"val/{key}": value for key, value in val.items()}, step=step)
            save_samples(args, mixer, vae, dataset, step, wandb_run)
        if distributed:
            dist.barrier()


def outline_blocks(video, layout):
    """``video`` [1, 3, F, H, W] in [-1, 1] with a 2 px red border inside the 480 blocks of ``layout``."""
    blocks = layout.lr_grid_mask[0, 0].to(video.device, torch.float32)       # [T_lat, h, w], 1 = 480 block
    frames, height = video.shape[2], video.shape[3]
    mask = blocks[(torch.arange(frames, device=video.device) + 3) // 4]    # video frame f is latent (f + 3) // 4
    size = height // blocks.shape[1]
    mask = mask.repeat_interleave(size, 1).repeat_interleave(size, 2)
    edge = (mask + F.max_pool2d(-mask[:, None], 5, 1, 2)[:, 0]) > 0        # mask minus its 2 px erosion
    out = video.clone()
    out[0][:, edge] = torch.tensor([1.0, -1.0, -1.0]).to(out)[:, None]
    return out


def save_samples(args, mixer, vae, dataset, step, wandb_run):
    """The first four val clips as 240 GT (upscaled), 480 GT and mixer output videos, plus the mixer output
    with the 480 blocks outlined in red, for wandb, under ``out_dir/samples``."""
    out_dir = Path(args.out_dir) / "samples" / f"step_{step:08d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["240 GT", "480 GT", "mixer output", "mixer, 480 blocks in red"]

    def decode(z):
        return vae.decode(z.to(vae.model.conv2.weight.dtype), device="cuda")

    samples = []
    for index in range(min(4, len(dataset))):
        z480, z240 = (z.unsqueeze(0).to("cuda") for z in dataset[index])
        layout = clip_layout(args, z480, "cuda")
        upscaled = F.interpolate(decode(z240).float(), size=(args.num_frames, args.height, args.width),
                                 mode="trilinear")
        mixed = decode(mixer(z480, z240, layout))
        videos = {"240gt": upscaled, "480gt": decode(z480), "mixer": mixed, "mask": outline_blocks(mixed, layout)}
        paths = []
        for name, video in videos.items():
            path = str(out_dir / f"{index + 1:04d}_{name}.mp4")
            frames = ((video[0].permute(1, 2, 3, 0).float() + 1) * 127.5).clamp(0, 255).to(torch.uint8)
            save_video(frames.cpu().numpy(), path, fps=16)
            paths.append(path)
        samples.append((f"val clip {dataset.paths[index].stem}", paths))

    if wandb_run is not None:
        import wandb
        table = wandb.Table(columns=["clip", *columns])
        for label, paths in samples:
            table.add_data(label, *(wandb.Video(path, format="mp4") for path in paths))
        wandb_run.log({"val/videos": table}, step=step)


def _fill_from_preset(parser, args):
    fill_from_preset(args, load_preset(args.model), height="height", width="width", window="mixer_window")
    return args


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_argument(parser)
    parser.add_argument("--config_path", default=None, help="a yaml of these flags (configs/mixer_config.yaml)")
    parser.add_argument("--opts", nargs="*", default=[], help="key=value overrides of the yaml's keys")
    parser.add_argument("--cache_dir", default=str(work_dir() / "mixer_cache"))
    parser.add_argument("--out_dir", default="checkpoints/mixer")
    parser.add_argument("--train_upscaler", action=argparse.BooleanOptionalAction, default=True,
                        help="also train the upscaler's learned layers (the downscaler stays frozen)")
    # Loss
    parser.add_argument("--latent_weight", type=float, default=0.5,
                        help="the resizer paper uses 0.01, which trained a resizer from scratch. Here the "
                             "baseline is already good, and at 0.01 a 400-step A/B traded latent fidelity "
                             "away for no extra pixel gain; 0.5 keeps both improving")
    parser.add_argument("--lpips_weight", type=float, default=0.1)
    parser.add_argument("--window", type=int, default=None,
                        help="latent frames decoded per step; 6 peaks at ~78 GiB, 9 at ~115 GiB. Default: the "
                             "--model preset's (6 on 1.3B, 3 on 14B)")
    parser.add_argument("--edge_weight", type=float, default=4.0,
                        help="extra weight in the edge band, where the measured gap to the pixel blend is")
    # Schedule
    parser.add_argument("--steps", type=int, default=4000, help="batch 8: one 8-GPU node")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--upscaler_lr", type=float, default=2e-5,
                        help="with --train_upscaler; lower than --lr because the upscaler is already trained")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--height", type=int, default=None, help="default: the --model preset's")
    parser.add_argument("--width", type=int, default=None, help="default: the --model preset's")
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--latent_head", required=True,
                        help="the for_training head that picks each clip's mask, for train and val "
                             "(<run>/hr_predictor/for_training/head.safetensors)")
    # Validation and logging
    parser.add_argument("--val_cache_dir", default=None,
                        help="create_training_data.py --validation cache; unset skips validation and the sample videos")
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--num_val_clips", type=int, default=64)
    parser.add_argument("--wandb_project", default=None, help="log to this wandb project; unset turns wandb off")
    parser.add_argument("--wandb_name", default=None)
    return parser


def parse_args(argv=None):
    """``build_parser()``'s flags, or a ``--config_path`` yaml plus ``--opts`` as in ``train/args.py``; ``--height``,
    ``--width`` and ``--window`` default to the ``--model`` preset's."""
    return parse_args_with_config(build_parser(), argv, check=_fill_from_preset)


def main():
    args = parse_args()
    check_latent_head(args.latent_head, {"model_id": load_preset(args.model).model_id, "height": args.height,
                                         "width": args.width})

    distributed = "RANK" in os.environ
    owns_group = distributed and not dist.is_initialized()  # a launcher may create the group before this runs
    rank, world = 0, 1
    if distributed:
        if owns_group:
            dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(rank % torch.cuda.device_count())
    device = "cuda"
    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    log = print if rank == 0 else (lambda *a, **k: None)

    mixer, vae, lpips_net = build(args, device)
    groups = {"body": [], "upscaler": []}
    for name, module in mixer.trained_layers:
        groups["upscaler" if name.startswith("upscaler.") else "body"] += list(module.parameters())
    log(f"[train_mixer] trained parameters: body {sum(p.numel() for p in groups['body']) / 1e6:.2f}M, "
        f"upscaler {sum(p.numel() for p in groups['upscaler']) / 1e6:.2f}M; "
        f"window={args.window} latent frames, world={world}")

    model = mixer
    if distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            mixer, device_ids=[rank % torch.cuda.device_count()], broadcast_buffers=False)

    param_groups = [{"params": groups["body"], "lr": args.lr}]
    if groups["upscaler"]:
        param_groups.append({"params": groups["upscaler"], "lr": args.upscaler_lr})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0)

    def schedule(step):  # linear warmup, then cosine decay
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    ema = {name: value.detach().clone().float() for name, value in mixer.trainable_state_dict().items()}

    dataset = LatentPairDataset(args.cache_dir)
    log(f"[train_mixer] {len(dataset)} cached clips in {args.cache_dir}, masks from {args.latent_head}")
    val_dataset = LatentPairDataset(args.val_cache_dir) if args.val_cache_dir else None
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True) \
        if distributed else torch.utils.data.RandomSampler(dataset, replacement=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, sampler=sampler,
                                         num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)

    out_dir = Path(args.out_dir)
    steps = args.steps
    step, start = 0, time.time()
    running, since_log, last_gain = {}, 0, {}
    while step < steps:
        if distributed:
            sampler.set_epoch(step)
        for z480, z240 in loader:
            if step >= steps:
                break
            z480 = z480.to(device, non_blocking=True)
            z240 = z240.to(device, non_blocking=True)
            layout = clip_layout(args, z480, device)

            loss, parts, gain = training_step(args, model, vae, lpips_net, z480, z240, layout,
                                              measure_baseline=(step + 1) % args.log_every == 0)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(mixer.trainable_parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for name, value in mixer.trainable_state_dict().items():
                    ema[name].mul_(args.ema).add_(value.float(), alpha=1 - args.ema)

            step += 1
            logged = {"loss": loss, **parts, "grad": grad_norm, "region": layout.latent_pixel_mask.mean()}
            running = {key: running.get(key, 0.0) + value.detach().item() for key, value in logged.items()}
            since_log += 1
            if gain:  # measured on the logged step only, so report it rather than averaging it
                last_gain = {key: value.item() for key, value in gain.items()}
            if step % args.log_every == 0 or step == steps:
                mean = {key: value / since_log for key, value in running.items()}
                log(f"[train_mixer] step {step}/{steps} loss {mean['loss']:.4f} "
                    + " ".join(f"{key} {mean[key]:.4f}" for key in parts)
                    + " | vs resizer: " + " ".join(f"{key[2:]} {value:+.2e}"
                                                   for key, value in last_gain.items())
                    + f" | grad {mean['grad']:.3f} region {mean['region']:.3f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e} {(time.time() - start) / step:.2f}s/step", flush=True)
                if wandb_run is not None:
                    metrics = {**mean, **last_gain, "lr": scheduler.get_last_lr()[0]}
                    wandb_run.log({f"train/{key}": value for key, value in metrics.items()}, step=step)
                running, since_log = {}, 0
            if rank == 0 and (step % args.save_every == 0 or step == steps):
                with swapped_in(mixer, ema):  # checkpoints hold the EMA weights
                    mixer.save(out_dir / "mixer.safetensors")
                    mixer.save(out_dir / f"mixer_step{step}.safetensors")
                log(f"[train_mixer] saved {out_dir}/mixer.safetensors at step {step}")
            if val_dataset is not None and step % args.val_every == 0:
                with swapped_in(mixer, ema):  # the weights the checkpoint holds, so the val curve scores them
                    evaluate(args, mixer, vae, lpips_net, val_dataset, step, wandb_run)
    log(f"[train_mixer] done, {steps} steps in {(time.time() - start) / 60:.1f} min")
    if wandb_run is not None:
        wandb_run.finish()
    if owns_group:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
