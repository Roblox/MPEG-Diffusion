# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Process-wide runtime setup, applied once when ``mpeg_diffusion`` is first imported.

Attention backend
    DiffSynth picks its attention kernel when ``diffsynth.models.wan_video_dit`` is imported, in this order:
    FlashAttention 3 (``flash_attn_interface``), FlashAttention 2 (``flash_attn``), SageAttention
    (``sageattention``), then PyTorch's ``scaled_dot_product_attention``. Some machines have a ``flash_attn``
    that is FlashAttention 4 (no ``flash_attn_func``, which DiffSynth mistakes for FA2) or a ``sageattention``
    built against another libtorch ABI that crashes at import. Every number we report was computed with
    PyTorch SDPA, so that is the default: the three other backends are blocked in ``sys.modules``.

    ``MPEG_ATTENTION=auto`` skips the blocking and lets DiffSynth pick. ``MPEG_ATTENTION=sdpa`` (the default)
    keeps today's behaviour. The choice has to be made before ``diffsynth`` is imported, which is why
    ``mpeg_diffusion/__init__.py`` calls ``setup()``: import ``mpeg_diffusion`` before ``diffsynth``.

Work directory
    ``work_dir()`` is ``$WORKDIR`` (default ``./work``): the default home of every large or generated file
    (clip caches, K/V statistics, head labels, run outputs). The scripts in ``scripts/`` build their defaults
    on it too.
"""

import os
import sys
from pathlib import Path

ATTENTION_ENV = "MPEG_ATTENTION"
BLOCKED_BACKENDS = ("flash_attn_interface", "flash_attn", "sageattention")


def work_dir() -> Path:
    """``$WORKDIR``, default ``./work`` (relative to the current directory)."""
    return Path(os.environ.get("WORKDIR", "work"))


def select_attention_backend(mode: str | None = None) -> None:
    """Block the optional attention kernels (``sdpa``, the default) or leave DiffSynth to pick (``auto``)."""
    mode = mode or os.environ.get(ATTENTION_ENV, "sdpa")
    if mode not in ("sdpa", "auto"):
        raise ValueError(f"{ATTENTION_ENV} must be sdpa or auto, got {mode!r}")
    if mode == "sdpa":
        for name in BLOCKED_BACKENDS:
            sys.modules[name] = None  # `import name` now raises ModuleNotFoundError, which DiffSynth catches


def setup() -> None:
    """The attention backend, and quiet tokenizers (no fork warnings in data-loader workers)."""
    select_attention_backend()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
