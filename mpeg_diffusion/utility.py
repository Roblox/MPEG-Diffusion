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

"""Training utilities: exact resume and a resumable shuffle.

Every ``step-N.safetensors`` checkpoint also gets its resume state:
``step-N.optimizer.pt`` and ``step-N.meta.pt`` (scheduler, step, epoch)
from the main process, and ``step-N.rank{r}.pt`` (stateful dataloader position and
RNG states) from every rank. Only the latest step's state is kept, since the optimizer
file is about twice the size of the trainable weights. ``--resume_from_checkpoint
step-N.safetensors`` restores all of it when present.
"""

import glob
import os
import random

import numpy as np
import torch
from accelerate.utils import DistributedType


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def state_base(checkpoint):
    return checkpoint[: -len(".safetensors")] if checkpoint.endswith(".safetensors") else checkpoint


class SeededShuffle(torch.utils.data.Sampler):
    """Shuffle that depends only on (seed, epoch), so a resumed run replays the same order.

    accelerate's seedable sampler is not enough: with workers, torchdata's loader draws
    epoch 0 from an unseeded generator.
    """

    def __init__(self, num_samples, seed):
        self.num_samples, self.seed, self.epoch = num_samples, seed, 0

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        yield from torch.randperm(self.num_samples, generator=generator).tolist()


def save_training_state(accelerator, optimizer, scheduler, dataloader, output_path, global_step, epoch_id):
    base = os.path.join(output_path, f"step-{global_step}")
    os.makedirs(output_path, exist_ok=True)
    torch.save({"dataloader": dataloader.state_dict(), "rng": rng_state()},
               f"{base}.rank{accelerator.process_index}.pt")
    if accelerator.is_main_process:
        torch.save(optimizer.state_dict(), f"{base}.optimizer.pt")
        torch.save({"scheduler": scheduler.state_dict(), "global_step": global_step, "epoch": epoch_id,
                    "num_processes": accelerator.num_processes}, f"{base}.meta.pt")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        for path in glob.glob(os.path.join(output_path, "step-*.*.pt")):
            if not os.path.basename(path).startswith(f"step-{global_step}."):
                os.remove(path)


def load_training_state(accelerator, optimizer, scheduler, dataloader, model_logger, checkpoint):
    """Restore ``save_training_state``'s files next to ``checkpoint``.

    Returns ``(global_step, epoch, rng)``; ``rng`` is applied by the caller once the
    epoch's iterator exists, because creating it draws from the global RNG.
    """
    base = state_base(checkpoint)
    if not os.path.exists(f"{base}.meta.pt"):
        print(f"[resume] no {base}.meta.pt: weights only; optimizer, scheduler, step and data order start fresh")
        return 0, 0, None
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        raise NotImplementedError(f"{base}: a DeepSpeed run can't resume, {base}.optimizer.pt holds only rank 0's "
                                  f"ZeRO shard. Move {base}.meta.pt away to restart from the weights alone")
    meta = torch.load(f"{base}.meta.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(torch.load(f"{base}.optimizer.pt", map_location="cpu", weights_only=False))
    scheduler.load_state_dict(meta["scheduler"])
    model_logger.num_steps = meta["global_step"]
    rng = None
    if meta["num_processes"] == accelerator.num_processes:
        rank_state = torch.load(f"{base}.rank{accelerator.process_index}.pt", map_location="cpu", weights_only=False)
        dataloader.load_state_dict(rank_state["dataloader"])
        dataloader.set_epoch(meta["epoch"])
        rng = rank_state["rng"]
    else:
        print(f"[resume] saved with {meta['num_processes']} processes, running {accelerator.num_processes}: "
              "data order and RNG start fresh")
    print(f"[resume] {base}: optimizer, scheduler, step {meta['global_step']} (epoch {meta['epoch']})"
          + (", data position and RNG" if rng is not None else ""), flush=True)
    return meta["global_step"], meta["epoch"], rng
