# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Draw the high-res region's outline on video frames (inference output and training previews)."""

import cv2
import numpy as np


def outline_mask(frames, mask, height, width):
    """``frames`` (PIL images or arrays, ``height`` x ``width``) with the contour of ``mask``'s high-res blocks
    drawn in white, as a list of arrays.

    ``mask``: ``[T_lat, height // 32, width // 32]`` bool, one entry per latent frame; video frame ``i`` uses
    latent frame ``(i + 3) // 4``.
    """
    outlined = []
    for i, frame in enumerate(frames):
        m = cv2.resize(mask[(i + 3) // 4].numpy().astype(np.uint8), (width, height),
                       interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        outlined.append(cv2.drawContours(np.array(frame), contours, -1, (255, 255, 255), 2))
    return outlined
