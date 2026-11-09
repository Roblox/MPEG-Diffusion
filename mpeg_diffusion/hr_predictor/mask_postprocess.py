# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Label-free object region from the raw [21, 15, 26] scores of the object head (train.py --mode
object_detection, on LN(the output of the preset's object_layer block)), per clip:
  1. blur the raw scores: median over 3 latent frames x 5 x 5 blocks, then a Gaussian over blocks (sigma 2
     blocks, none over latent frames)
  2. background = median, peak = p99 of the blurred map
  3. no object at all if peak < floor
  4. object = blurred > background + alpha * (peak - background), frame by frame; the cut is
     STICKY_BONUS * (peak - background) lower on the blocks that were object in the previous latent frame
  5. keep only regions (linked in space and across neighbouring latent frames) whose max reaches
     background + keep * (peak - background)
  6. fill the holes a region encloses within each frame, then grow the mask by a one-block ring within each frame
The defaults are the final method: alpha 0.4, keep 0.75, floor 0.8.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

# The object head reads LN(the output of dit.blocks[object_layer]): 12 of 30 blocks on 1.3B; 16 of 40 on 14B (the
# model preset's object_layer).
MEDIAN_SIZE = 5
GAUSSIAN_SIGMA_T, GAUSSIAN_SIGMA_S = 0.0, 2.0  # latent frames, blocks; 0 skips that axis
STICKY_BONUS = 0.3
CUBE = np.ones((3, 3, 3), bool)  # 8-neighbours in a frame and the neighbouring latent frames
CROSS = np.zeros((3, 3, 3), bool)  # 4-neighbours within a frame
CROSS[1] = ndimage.generate_binary_structure(2, 1)
SQUARE = np.zeros((3, 3, 3), bool)  # 8-neighbours within a frame
SQUARE[1] = True


def no_tf32():
    """``cudnn.flags`` with TF32 off and the other flags as they are (``flags``' defaults are not the current ones)."""
    c = torch.backends.cudnn
    return c.flags(enabled=c.enabled, benchmark=c.benchmark, benchmark_limit=c.benchmark_limit,
                   deterministic=c.deterministic, allow_tf32=False, fp32_precision=c.fp32_precision)


def gaussian_blur_3d(x, sigma_t, sigma_s):
    """[T, h, w] -> [T, h, w], separable Gaussian with replicate padding; sigma 0 skips that axis.
    The kernel spans +-3 sigma blocks / latent frames."""
    x = x[None, None]
    for dim, sigma in ((2, sigma_t), (3, sigma_s), (4, sigma_s)):
        if sigma <= 0:
            continue
        r = int(3 * sigma + 0.5)
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
        shape, pad = [1] * 5, [0] * 6
        shape[dim] = -1
        pad[2 * (4 - dim)] = pad[2 * (4 - dim) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), (k / k.sum()).view(shape))
    return x[0, 0]


def median_3d(x, k):
    """[T, h, w] -> [T, h, w], median over 3 latent frames x k x k blocks, edges repeated (ndimage's "nearest")."""
    p = F.pad(x[None, None], (k // 2,) * 4 + (1, 1), mode="replicate")[0, 0]
    return p.unfold(0, 3, 1).unfold(1, k, 1).unfold(2, k, 1).reshape(*x.shape, -1).median(-1).values


def smooth(scores):
    """[21, 15, 26] raw head scores -> numpy, filtered as in step 1, on the scores' device."""
    x = median_3d(scores.float(), MEDIAN_SIZE)
    with no_tf32():  # TF32 convs move the Gaussian by ~6e-4, enough to flip blocks at the cut
        x = gaussian_blur_3d(x, GAUSSIAN_SIGMA_T, GAUSSIAN_SIGMA_S)
    return x.cpu().numpy()


def object_region(scores, alpha=0.4, keep=0.75, floor=0.8):
    """[21, 15, 26] raw head scores -> [21, 15, 26] bool object blocks (steps 1-6 of the module docstring)."""
    blurred = smooth(scores)
    background, peak = np.median(blurred), np.percentile(blurred, 99)
    if peak < floor:
        return np.zeros(blurred.shape, bool)
    cut = background + alpha * (peak - background)
    mask = np.zeros(blurred.shape, bool)
    mask[0] = blurred[0] > cut
    for f in range(1, len(blurred)):
        mask[f] = blurred[f] > cut - STICKY_BONUS * (peak - background) * mask[f - 1]
    labels, count = ndimage.label(mask, CUBE)
    if count:
        strongest = np.asarray(ndimage.maximum(blurred, labels, np.arange(1, count + 1)))
        mask = np.r_[False, strongest >= background + keep * (peak - background)][labels]
    mask = ndimage.binary_fill_holes(mask, CROSS)
    return ndimage.binary_dilation(mask, SQUARE)
