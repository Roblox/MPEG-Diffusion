# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Local video clips listed in CSV files, in the format ``train/module.py`` reads.

Each CSV row is one clip: ``path`` (the video file, relative to the CSV's folder; ``.mp4`` is added when it has no
extension) and ``caption``. This is OpenHumanVid's metadata format (https://github.com/fudan-generative-vision/OpenHumanVid).
``data_path`` is one CSV or a folder of them, read in name order.

A clip is sampled like Wan's training clips: ``num_frames`` frames at 16 fps from a random window, padded with the last
frame if the clip is shorter, then the largest crop of the target aspect at a random position, resized to
``height`` x ``width``. The last NUM_EVAL rows are held out (``validation=True`` reads only those), and a validation
clip's window and crop are seeded by its index, so it is the same clip every time.
"""

import csv
import random
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FPS = 16
NUM_EVAL = 200  # step 1's 50 fit + 50 held-out clips, and step 2's 100-clip validation cache


class VideoClipDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, height, width, num_frames, validation=False):
        root = Path(data_path)
        files = sorted(root.glob("*.csv")) if root.is_dir() else [root]
        rows = []
        for file in files:
            with open(file, newline="") as f:
                rows += [(file.parent, row["path"], row["caption"]) for row in csv.DictReader(f)]
        if len(rows) <= NUM_EVAL:
            raise ValueError(f"{data_path}: {len(rows)} clips listed, need more than the {NUM_EVAL} held out")
        self.rows = rows[-NUM_EVAL:] if validation else rows[:-NUM_EVAL]
        self.height, self.width, self.num_frames, self.validation = height, width, num_frames, validation

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        frames, caption, _, _ = self.eval_clip(idx)
        return {"video": [Image.fromarray(f) for f in frames.permute(0, 2, 3, 1).numpy()], "prompt": caption}

    def path(self, idx):
        folder, path, _ = self.rows[idx]
        path = folder / path
        return path if path.suffix else path.with_name(path.name + ".mp4")

    def caption(self, idx):
        """``(caption, source frame count)``; the count is unknown here (None): short clips are padded."""
        return self.rows[idx][2], None

    def eval_clip(self, idx):
        """``(frames [T, C, H, W] uint8, caption, source, crop start)``."""
        rng = random.Random(idx) if self.validation else random
        path = self.path(idx)
        reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        meta = reader.__next__()
        reader.close()
        available = int(meta["duration"] * FPS)
        start = rng.randrange(max(available - self.num_frames, 0) + 1)
        reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24", input_params=["-ss", f"{start / FPS:.4f}"],
                                            output_params=["-vf", f"fps={FPS}", "-frames:v", str(self.num_frames)])
        src_w, src_h = reader.__next__()["size"]
        frames = [np.frombuffer(f, np.uint8).reshape(src_h, src_w, 3) for f in reader]
        if not frames:
            raise ValueError(f"{path}: no frames decoded")
        frames += frames[-1:] * (self.num_frames - len(frames))
        video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)

        aspect = self.width / self.height
        crop_h, crop_w = (src_h, round(src_h * aspect)) if src_w / src_h > aspect else (round(src_w / aspect), src_w)
        top, left = rng.randrange(src_h - crop_h + 1), rng.randrange(src_w - crop_w + 1)
        video = video[:, :, top:top + crop_h, left:left + crop_w].float()
        video = F.interpolate(video, size=(self.height, self.width), mode="bicubic", antialias=True)
        return video.round().clamp(0, 255).to(torch.uint8), self.rows[idx][2], str(path), start
