# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""MPEG Diffusion: mixed-resolution Wan2.1 text-to-video.

Importing the package applies ``runtime.setup()`` (the attention backend), so it must come before ``diffsynth``.

    from mpeg_diffusion import MPEGPipeline
    video, mask = MPEGPipeline.from_pretrained("release/")("A cat on a windowsill.")

See ``api.py`` for the folder format.
"""

from . import runtime

runtime.setup()

__all__ = ["MPEGPipeline"]


def __getattr__(name):
    """``mpeg_diffusion.MPEGPipeline`` (``api.py``), imported on first use: ``import mpeg_diffusion`` itself stays
    light, so ``python -m mpeg_diffusion.config`` starts without torch."""
    if name == "MPEGPipeline":
        from .api import MPEGPipeline
        return MPEGPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*globals(), *__all__])
