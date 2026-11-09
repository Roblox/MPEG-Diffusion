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

"""Online training of one mask head, torchrun DDP, frozen model: --mode for_training | object_detection.

Every mode runs the frozen pure-240 forward at one denoising step (common.HeadStepForward; the --model preset's
head_step: 40 on 1.3B, 25 on 14B, the inference --switch_step) on a training clip's z240 noised with the training noise,
and trains a zero-initialized fp32 Linear head with AdamW (lr 1e-4, wd 0.01, LinearLR warmup from 0.005, then
constant), batch 8 over all ranks. Per mode (MODES):

  for_training      Linear(256, 1) on the clip's clean z480 (common.latent_tokens); LPIPS label L
                    (common.label_l: decode(x0) upsampled vs GT480 = decode(real z480), one frozen alex
                    LPIPS per rank), region_selector_loss on make_target(L); the 3000 training clips, 8 noise draws
                    per clip, warmup 100, 3000 iterations
  object_detection  Linear(dim, 1) on LayerNorm (no affine, eps 1e-6) of the preset's object_layer block's output
                    (12 of 30 on 1.3B, 16 of 40 on 14B; dim 1536 / 5120); subject label S (preprocess.py), BCE with
                    logits on all 21 frames with weight 4.0 on S = 1, the 2495 training clips with a frame to rank,
                    1 draw per clip, warmup 30, 312 iterations (1 pass)

Clip / draw / seed schedule: at iteration it, rank r holds clip-sample
g = ((it - 1) // draws) * batch + r * (batch / world) + j, clip sample_clip(g) (seeded permutation), and draw
(it - 1) % draws, noise seed TRAIN_SEED_BASE + draws * g + draw. Each rank keeps a clip (and its GT480 decode) for
the draws consecutive iterations; every iteration's batch still holds 8 different clips.

Rank 0 appends window means of 'loss' (the training loss) and common.METRICS (region_selector_loss and metrics
of the scores against make_target(label); on the kept frames 0 < |S| < 390 for object_detection) to
<out_dir>/train_log.jsonl, and saves <out_dir>/head.safetensors at the end. <out_dir>/train_config.json holds the
training settings and what inference checks the head against (checkpoints.py): model_id, height, width, layer (the block
the head reads; null for for_training), dim (the head's input width) and step.

  python -m torch.distributed.run --standalone --nproc_per_node 8 -m mpeg_diffusion.hr_predictor.train \
      --mode for_training --out_dir work/for_training_run
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

from ..config import load_preset
from . import common

MODES = {  # input: the head's input; label: L (LPIPS) or S (subject); draws: noise draws per clip
    "for_training": {"input": "z480", "label": "L", "draws": 8, "warmup": 100, "iters": 3000, "log_every": 50},
    "object_detection": {"input": "block", "label": "S", "draws": 1, "warmup": 30, "iters": 312, "log_every": 10},
}
WEIGHT_DECAY, START_FACTOR, POS_WEIGHT = 0.01, 0.005, 4.0  # AdamW; LinearLR warmup start; BCE weight of S = 1
LOG_KEYS = ("loss",) + common.METRICS


def main():
    parser = argparse.ArgumentParser()
    common.add_run_arguments(parser)
    parser.add_argument("--mode", choices=tuple(MODES), required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--lora_path", default=None,
                        help="the kvmap LoRA checkpoint of the Wan model whose features the head learns, e.g. "
                             "the MPEG diffusion's; default: the base Wan model")
    parser.add_argument("--iters", type=int, default=None, help="default: the mode's")
    parser.add_argument("--warmup", type=int, default=None, help="default: the mode's")
    parser.add_argument("--batch", type=int, default=8, help="total batch over all ranks")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--labels_dir", default=str(common.SUBJECT),
                        help="object_detection: preprocess.py's subject_labels/, cut from the same cache's clips")
    parser.add_argument("--log_every", type=int, default=None, help="default: the mode's")
    parser.add_argument("--seed", type=int, default=0, help="clip-order seed")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="CPU threads of each rank (torchrun would leave OMP_NUM_THREADS at 1)")
    args = parser.parse_args()
    setting = MODES[args.mode]
    preset = load_preset(args.model)
    block = preset.object_layer
    head_input = common.key(block) if setting["input"] == "block" else setting["input"]
    head_dim = preset.dim if setting["input"] == "block" else common.LATENT_DIM[setting["input"]]
    for name in ("iters", "warmup", "log_every"):
        if getattr(args, name) is None:
            setattr(args, name, setting[name])
    draws = setting["draws"]

    torch.set_num_threads(args.num_threads)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    assert args.batch % world == 0, (args.batch, world)
    per_rank = args.batch // world
    out_dir = Path(args.out_dir)

    split = common.load_split(args.split)
    train_clips = (common.usable_clips(split["train"], preset, args.labels_dir) if setting["label"] == "S"
                   else split["train"])
    captions = split["captions"]
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_config.json").write_text(json.dumps(
            {**setting, "input": head_input, **vars(args), "weight_decay": WEIGHT_DECAY, "start_factor": START_FACTOR,
             **({"pos_weight": POS_WEIGHT} if setting["label"] == "S" else {}),
             "model_id": preset.model_id, "height": preset.height, "width": preset.width,
             "layer": block if setting["label"] == "S" else None, "dim": head_dim,
             "step": preset.head_step, "world": world, "train_clips": len(train_clips),
             **({"lpips_net": common.NET} if setting["label"] == "L" else
                {"normalization": "layer_norm without affine, eps 1e-6 (block outputs)"})}, indent=1))
        (out_dir / "train_log.jsonl").write_text("")
        print(f"[train] {args.mode}: {len(train_clips)} training clips, {draws} draws per clip, {args.iters} "
              f"iterations -> {out_dir}", flush=True)
    pipe = common.load_pipe(preset, args.lora_path)
    forward = common.HeadStepForward(pipe, preset)
    hooks = common.BlockHooks(pipe, [block], preset) if setting["label"] == "S" else None
    net = common.make_lpips(device) if setting["label"] == "L" else None
    head = common.new_head(head_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=START_FACTOR, end_factor=1.0,
                                              total_iters=args.warmup)
    dist.barrier()

    def load_clip(index):
        cached = load_file(str(common.clip_path(args.cache_dir, index)))
        clip = {"index": index, "z240": cached["latent_240"].to(device, pipe.torch_dtype),
                "context": common.encode_prompt(pipe, captions[str(index)])}
        if setting["label"] == "L":
            clip.update(z480=cached["latent_480"].to(device, pipe.torch_dtype),
                        gt480=common.decode_float(pipe, cached["latent_480"]))
        else:
            S, keep = common.load_subject(index, preset, args.labels_dir)
            clip.update(S=S.to(device), keep=keep.to(device))
        return clip

    held = {}  # j -> the rank's current clip: index, z240, context, and z480 + GT480 (L) or S + keep (S)
    window, window_start, t0, t_start = [], 1, time.time(), time.time()
    for it in range(1, args.iters + 1):
        slot, draw = divmod(it - 1, draws)
        opt.zero_grad(set_to_none=False)
        for j in range(per_rank):
            g = slot * args.batch + rank * per_rank + j
            if draw == 0:
                held[j] = load_clip(common.sample_clip(g, train_clips, args.seed))
            clip = held[j]
            eps = common.pooled_eps(common.TRAIN_SEED_BASE + draws * g + draw, device, pipe.torch_dtype, preset)
            out = forward(clip["z240"], eps, clip["context"])
            if setting["label"] == "L":
                x0 = out["x_t"].float() - out["sigma"] * out["v"].float()
                with torch.no_grad():
                    label = common.label_l(net, common.decode_float(pipe, x0), clip["gt480"])[None]
                target = common.make_target(label)
                pred = common.head_scores(head, common.latent_tokens(clip["z480"], preset), preset)[None]
                loss, logs = common.region_selector_loss(pred, target)
            else:
                label = clip["S"][clip["keep"]][None]
                target = common.make_target(label)
                scores = common.head_scores(head, common.normalize(hooks.raw()[head_input]), preset)
                loss = F.binary_cross_entropy_with_logits(scores, clip["S"].float(),
                                                          pos_weight=scores.new_tensor(POS_WEIGHT))
                pred = scores[clip["keep"]][None]
                _, logs = common.region_selector_loss(pred.detach(), target)
            (loss / per_rank).backward()
            logs.update(common.region_selector_metrics(pred.detach(), target, label, budget_fraction=common.BUDGET))
            logs["loss"] = loss.detach()
            window.append([float(logs[k]) for k in LOG_KEYS])
        for p in head.parameters():
            dist.all_reduce(p.grad)
            p.grad /= world
        lr = opt.param_groups[0]["lr"]
        opt.step()
        sched.step()

        if it == 1 or it % args.log_every == 0 or it == args.iters:
            sums = torch.tensor(window, device=device, dtype=torch.float64).sum(0)
            count = torch.tensor(float(len(window)), device=device, dtype=torch.float64)
            dist.all_reduce(sums), dist.all_reduce(count)
            if rank == 0:
                row = {"iter": it, "iters_in_window": it - window_start + 1, "samples": int(count), "lr": lr,
                       **{k: float(v) for k, v in zip(LOG_KEYS, (sums / count).tolist())},
                       "weight_norm": float(head.weight.norm()), "bias": float(head.bias),
                       "sec_per_iter": (time.time() - t0) / (it - window_start + 1),
                       "elapsed_min": (time.time() - t_start) / 60}
                with open(out_dir / "train_log.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[train] {args.mode} iter {it}/{args.iters} loss {row['loss']:.4f} corr "
                      f"{row['selector_correlation']:.3f} overlap {row['selector_topk_overlap']:.3f} captured "
                      f"{row['selector_captured_grad']:.3f}/{row['selector_oracle_captured_grad']:.3f} lr {lr:.2e} "
                      f"{row['sec_per_iter']:.2f}s/it, {row['elapsed_min']:.1f} min", flush=True)
            window, window_start, t0 = [], it + 1, time.time()

    if rank == 0:
        common.save_head(head, out_dir / "head.safetensors")
        print(f"[train] saved {out_dir / 'head.safetensors'} after {(time.time() - t_start) / 60:.1f} min", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
