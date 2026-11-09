# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio),
# Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.

"""The training loop: AdamW, a learning-rate schedule, a seeded data order, and resumable state.

It follows DiffSynth's ``launch_training_task`` with a fixed optimizer and schedule, a data order that depends only
on the seed and the epoch, and the resume state of ``utility.py``.
"""

import torch

from ..utility import SeededShuffle, load_training_state, save_training_state, set_rng_state


def first_item(batch):
    """The data loader's collate function: the loader batches one sample, so the batch is that sample.

    It is a module-level function, so the loader's worker processes can pickle it (a lambda cannot be)."""
    return batch[0]


def make_scheduler(optimizer, warmup_steps, num_processes):
    """No warmup: PyTorch's default ``ConstantLR``. With ``warmup_steps``: a linear rise from ``1 / warmup_steps`` to 1,
    stretched by the number of processes because accelerate steps a prepared scheduler once per process."""
    if warmup_steps <= 0:
        # NOTE: ConstantLR's default factor is 1/3: the first 5 steps run at a third of --learning_rate.
        return torch.optim.lr_scheduler.ConstantLR(optimizer)
    return torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup_steps, end_factor=1.0,
                                             total_iters=warmup_steps * num_processes)


def launch_training_task(accelerator, dataset, model, model_logger, args):
    """Train ``model`` on ``dataset`` (one clip per step) until ``args.max_training_steps`` or ``args.num_epochs``.

    ``model``: an ``MPEGTrainingModule``. ``model_logger``: ``PreviewLogger``. ``args``: ``train/args.py``'s arguments.
    Every ``args.save_steps`` steps it writes the resume state next to the logger's weights (``utility.py``).
    """
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.lr_warmup_steps, accelerator.num_processes)
    dataloader = torch.utils.data.DataLoader(dataset, sampler=SeededShuffle(len(dataset), args.seed),
                                             collate_fn=first_item, num_workers=args.dataset_num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)

    global_step, first_epoch, rng = 0, 0, None
    if args.resume_from_checkpoint is not None:
        global_step, first_epoch, rng = load_training_state(
            accelerator, optimizer, scheduler, dataloader, model_logger, args.resume_from_checkpoint)

    def finished():
        return args.max_training_steps is not None and global_step >= args.max_training_steps

    for epoch in range(first_epoch, args.num_epochs):
        if finished():
            break
        dataloader.set_epoch(epoch)
        for data in dataloader:
            if rng is not None:  # creating the loader's iterator draws random numbers, so restore them after it
                set_rng_state(rng)
                rng = None
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, args.save_steps, loss=loss)
                scheduler.step()
            global_step += 1
            if global_step % args.save_steps == 0:
                save_training_state(accelerator, optimizer, scheduler, dataloader, args.output_path, global_step, epoch)
            if finished():
                break
    model_logger.on_training_end(accelerator, model, args.save_steps)
