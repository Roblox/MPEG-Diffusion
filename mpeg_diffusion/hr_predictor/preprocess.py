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

"""Subject label S of the split clips, for the object_detection head: caption -> subject phrase -> Grounding DINO +
SAM 2 -> token label. Two stages, on --clips (default: the split's 100 eval + 3000 train clips), into --out_dir
(default data/):

  subjects  a local instruct LLM (Qwen2.5-7B-Instruct, greedy, --batch captions at a time) reads each caption and
            names the person, animal or object the video is about, as a short phrase Grounding DINO can find
            ("man", "green lizard", "man . dog"), or "none" for a landscape, city view or room with no single
            subject. "none" is stored as "", which gives the clip an empty label. -> subjects.json (merged into an
            existing one). A phrase can depend on the other captions of its batch (left padding), so rerun the same
            clip list to reproduce it.
  labels    per clip of subjects.json (or --subjects) with a phrase:
              frames  = decode(real z480) (common.decode_float: the GT480 the LPIPS label is scored against), 81 x 480
                        x 832
              detect  = Grounding DINO (base) with "<phrase>." on every DET_STRIDE-th frame; the frame whose best box
                        scores highest is the anchor, and each of its boxes above BOX_THRESHOLD (after NMS, at most
                        MAX_OBJECTS) is one object
              track   = SAM 2.1 (hiera-large) video predictor, prompted with the anchor's boxes and propagated forward
                        and backward over all 81 frames; the subject mask is the union of the objects
              S       = 1 where the subject touches the 240 token (any mask pixel in its 32x32 px at 480 and its video
                        frames, grouped exactly as the LPIPS label), else 0, [21, 15, 26]
            A clip with no phrase ("none") or no box above BOX_THRESHOLD gets S = 0. -> subject_labels/clip_<index>.pt
            {index, phrase, S, det_score, det_frame, boxes, box_scores, pixel_share, frame_share}, skipping clips
            already labelled; the --vis clips also get vis/clip_<index>.mp4 (real | pixel mask + anchor boxes | S).

  CUDA_VISIBLE_DEVICES=0 python -m mpeg_diffusion.hr_predictor.preprocess --model 14b --stage subjects
  for i in $(seq 0 7); do CUDA_VISIBLE_DEVICES=$i python -m mpeg_diffusion.hr_predictor.preprocess --model 14b \\
      --stage labels --shard $i --num_shards 8 & done; wait
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torchvision.ops import nms
from transformers import (
    AutoModelForCausalLM,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    AutoTokenizer,
    Sam2VideoModel,
    Sam2VideoProcessor,
)

from ..config import load_preset
from ..mixer.create_training_data import build_encoder
from . import common

T = common.T
LLM = "Qwen/Qwen2.5-7B-Instruct"
DINO = "IDEA-Research/grounding-dino-base"
SAM = "facebook/sam2.1-hiera-large"
DET_STRIDE = 10                     # detect on frames 0, 10, ..., 80
BOX_THRESHOLD, TEXT_THRESHOLD = 0.35, 0.25  # Grounded-SAM's defaults
NMS_IOU, MAX_OBJECTS = 0.5, 4
PROMPT = """Video description:
{caption}

What is the main subject of this video: the person, animal, vehicle or object a viewer would watch?
Rules:
- Answer with a short noun phrase of 1 to 3 words that an object detector can find, such as "man", "green lizard",
  "white sports car" or "red building".
- Use plain words for people: "man", "woman", "girl", "people", not "brown-skinned man".
- If two subjects are equally important, join them with " . ", as in "man . dog".
- Background and ground are never the subject: sky, clouds, sun, water, sea, lake, river, beach, snow, grass, field,
  forest, mountains, roads, streets, a city or a room. If nothing else stands out, answer "none".
Answer with the phrase only."""
# Background the model still names sometimes: a phrase part whose last word is one of these is dropped.
BACKGROUND = {"sky", "clouds", "cloud", "sun", "sunset", "sunrise", "water", "sea", "ocean", "lake", "river", "stream",
              "beach", "sand", "snow", "ice", "grass", "field", "fields", "forest", "woods", "vegetation", "mountain",
              "mountains", "hill", "hills", "road", "roads", "street", "streets", "city", "town", "landscape",
              "scenery", "scene", "view", "room", "waves", "coastline", "item", "items", "thing", "things", "object",
              "objects"}


# ---------------------------------------------------------------------------
# Stage subjects: caption -> phrase
# ---------------------------------------------------------------------------

def clean(answer):
    """The model's answer as a Grounding DINO phrase: lower case, no quotes or final period, background parts
    dropped; "none" (or nothing left) -> ""."""
    phrase = answer.strip().splitlines()[0].strip().strip("\"'").rstrip(".").strip().lower() if answer.strip() else ""
    parts = [p.strip() for p in phrase.split(" . ") if p.strip() and p.strip() != "none"]
    return " . ".join(p for p in parts if p.split()[-1] not in BACKGROUND)


@torch.no_grad()
def write_subjects(indices, captions, batch_size, path):
    tokenizer = AutoTokenizer.from_pretrained(LLM, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(LLM, dtype=torch.bfloat16).to("cuda").eval()
    subjects, raw = {}, {}
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        texts = [tokenizer.apply_chat_template([{"role": "user", "content": PROMPT.format(caption=captions[str(i)])}],
                                               tokenize=False, add_generation_prompt=True) for i in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to("cuda")
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        answers = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for index, answer in zip(batch, answers):
            raw[str(index)], subjects[str(index)] = answer, clean(answer)
        print(f"[subjects] {start + len(batch)}/{len(indices)}; e.g. clip {batch[0]}: {subjects[str(batch[0])]!r}",
              flush=True)
    none = sum(not s for s in subjects.values())
    old = json.loads(path.read_text()) if path.exists() else {"subjects": {}, "raw": {}}
    path.write_text(json.dumps({"model": LLM, "prompt": PROMPT, "subjects": {**old["subjects"], **subjects},
                                "raw": {**old["raw"], **raw}}, indent=1))
    print(f"[subjects] {len(subjects)} clips, {none} without a subject; saved {path}", flush=True)


# ---------------------------------------------------------------------------
# Stage labels: phrase -> Grounding DINO + SAM 2 -> S
# ---------------------------------------------------------------------------

class Segmenter:
    def __init__(self, device, preset):
        self.device = device
        self.size = (preset.height, preset.width)
        self.dino_proc = AutoProcessor.from_pretrained(DINO)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(device).eval()
        self.sam_proc = Sam2VideoProcessor.from_pretrained(SAM)
        self.sam = Sam2VideoModel.from_pretrained(SAM).to(device, dtype=torch.bfloat16).eval()

    @torch.no_grad()
    def detect(self, frames, phrase):
        """``(anchor frame, boxes [n, 4] xyxy px, scores [n], best score over all frames)``; n = 0 if nothing passes."""
        picks = list(range(0, T, DET_STRIDE))
        images = [Image.fromarray(frames[i]) for i in picks]
        inputs = self.dino_proc(images=images, text=[f"{phrase}."] * len(images), return_tensors="pt").to(self.device)
        results = self.dino_proc.post_process_grounded_object_detection(
            self.dino(**inputs), inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[self.size] * len(images))
        best = [float(r["scores"].max()) if len(r["scores"]) else 0.0 for r in results]
        k = int(np.argmax(best))
        boxes, scores = results[k]["boxes"].float(), results[k]["scores"].float()
        keep = nms(boxes, scores, NMS_IOU)[:MAX_OBJECTS]
        return picks[k], boxes[keep].cpu(), scores[keep].cpu(), best[k]

    @torch.no_grad()
    def track(self, frames, anchor, boxes):
        """[T, H, W] bool: the union of the boxed objects, SAM 2 propagated both ways from ``anchor``."""
        session = self.sam_proc.init_video_session(video=list(frames), inference_device=self.device,
                                                   dtype=torch.bfloat16)
        self.sam_proc.add_inputs_to_inference_session(inference_session=session, frame_idx=anchor,
                                                      obj_ids=list(range(1, len(boxes) + 1)),
                                                      input_boxes=[boxes.tolist()])
        masks = torch.zeros(T, *self.size, dtype=torch.bool, device=self.device)
        for reverse in (False, True):
            for out in self.sam.propagate_in_video_iterator(session, start_frame_idx=anchor, reverse=reverse):
                m = self.sam_proc.post_process_masks([out.pred_masks], original_sizes=[list(self.size)],
                                                     binarize=True)[0]
                masks[out.frame_idx] = m.to(self.device).flatten(0, 1).any(0)
        return masks


def token_max(masks):
    """[81, 480, 832] bool -> [21, 15, 26] float in {0, 1}: max over each token's 32x32 px and its video frames."""
    cells = F.max_pool2d(masks[:, None].float(), common.CELL480)[:, 0]
    return torch.cat([cells[:1], cells[1:].unflatten(0, (common.LT - 1, 4)).amax(1)])


def to_uint8(video):
    """[T, 3, H, W] float in [-1, 1] -> [T, H, W, 3] uint8."""
    return ((video + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def save_vis(path, frames, masks, rec, preset):
    """real | pixel mask (green) with the anchor boxes on the anchor frame | S (yellow, alpha = 0.6 S), at 240x416."""
    h240, w240 = preset.low_height, preset.low_width
    real = common.to_240(frames, preset).astype(np.float32)
    alpha = F.interpolate(masks[:, None].float(), size=(h240, w240), mode="area")[:, 0].cpu().numpy()[..., None]
    green = real * (1 - 0.5 * alpha) + np.array([0, 255, 0], np.float32) * 0.5 * alpha
    cell = common.CELL
    s = rec["S"].numpy().repeat(cell, axis=1).repeat(cell, axis=2)[(np.arange(T) + 3) // 4][..., None]
    yellow = real * (1 - 0.6 * s) + np.array([255, 230, 0], np.float32) * 0.6 * s
    tiles = []
    for t in range(T):
        mask_tile = common.caption(green[t].astype(np.uint8), f"SAM 2 mask, frame {t}")
        if t == rec["det_frame"]:
            draw = ImageDraw.Draw(mask_tile)
            for box in rec["boxes"].tolist():
                draw.rectangle([v / 2 for v in box], outline=(255, 0, 0), width=2)
        row = [common.caption(real[t].astype(np.uint8), f"clip {rec['index']}: {rec['phrase']!r}"), mask_tile,
               common.caption(yellow[t].astype(np.uint8), f"token mask S, {float(rec['S'].mean()):.2f} of tokens")]
        canvas = Image.new("RGB", (3 * w240, h240))
        for col, tile in enumerate(row):
            canvas.paste(tile, (col * w240, 0))
        tiles.append(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    common.save_frames(tiles, path)


def write_labels(indices, subjects, vis, out_dir, preset, cache_dir):
    (out_dir / "subject_labels").mkdir(parents=True, exist_ok=True)
    todo = [i for i in indices if not (out_dir / "subject_labels" / f"clip_{i:07d}.pt").exists()]
    print(f"[labels] {len(todo)} clips to label -> {out_dir}", flush=True)
    if not todo:
        return

    device = "cuda"
    pipe, _ = build_encoder("Wan-AI/Wan2.1-T2V-1.3B", device, torch.bfloat16)
    segmenter = Segmenter(device, preset)
    start = time.time()
    for done, index in enumerate(todo, start=1):
        phrase = subjects[str(index)]
        rec = {"index": index, "phrase": phrase, "S": torch.zeros(common.LT, *preset.grid),
               "det_score": 0.0, "det_frame": -1, "boxes": torch.zeros(0, 4), "box_scores": torch.zeros(0),
               "pixel_share": 0.0, "frame_share": torch.zeros(T)}
        frames = masks = None
        if phrase:
            latent = load_file(str(common.clip_path(cache_dir, index)))["latent_480"]
            frames = to_uint8(common.decode_float(pipe, latent))
            anchor, boxes, scores, best = segmenter.detect(frames, phrase)
            rec["det_score"] = best
            if len(boxes):
                masks = segmenter.track(frames, anchor, boxes)
                rec.update(S=token_max(masks).cpu(), det_frame=anchor, boxes=boxes, box_scores=scores,
                           pixel_share=float(masks.float().mean()), frame_share=masks.float().mean((1, 2)).cpu())
        path = out_dir / "subject_labels" / f"clip_{index:07d}.pt"
        torch.save(rec, f"{path}.part")  # written aside and renamed, so a killed run leaves no half-written file
        os.replace(f"{path}.part", path)
        if index in vis and masks is not None:
            save_vis(out_dir / "vis" / f"clip_{index:07d}.mp4", frames, masks, rec, preset)
        print(f"[labels] {done}/{len(todo)} clip {index}: {phrase!r} det {rec['det_score']:.2f} at frame "
              f"{rec['det_frame']}, {len(rec['boxes'])} objects, pixel share {rec['pixel_share']:.3f}, "
              f"min frame share {float(rec['frame_share'].min()):.3f}; {(time.time() - start) / done:.1f} s/clip",
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    common.add_run_arguments(parser)
    parser.add_argument("--stage", choices=("subjects", "labels", "all"), default="all")
    parser.add_argument("--out_dir", default=str(common.DATA))
    parser.add_argument("--clips", type=int, nargs="*", default=None, help="these clips only (default: the split)")
    parser.add_argument("--batch", type=int, default=64, help="subjects: captions per LLM batch")
    parser.add_argument("--subjects", default=None, help="labels: the phrases (default: <out_dir>/subjects.json)")
    parser.add_argument("--vis", type=int, nargs="*", default=None,
                        help="labels: clips that also get an overlay video (default: the 5 fixed eval clips + 5 train "
                             "clips)")
    parser.add_argument("--shard", type=int, default=0, help="labels: this shard of the clips")
    parser.add_argument("--num_shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage != "labels" and args.num_shards > 1:
        parser.error("--num_shards is for --stage labels; run --stage subjects once first")

    preset = load_preset(args.model)
    split = common.load_split(args.split)
    indices = args.clips if args.clips is not None else split["eval"] + split["train"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("subjects", "all"):
        write_subjects(indices, split["captions"], args.batch, out_dir / "subjects.json")
    if args.stage in ("labels", "all"):
        subjects = json.loads(Path(args.subjects or out_dir / "subjects.json").read_text())["subjects"]
        vis = set(args.vis if args.vis is not None else list(common.EVAL_CLIPS) + split["train"][:5])
        write_labels(indices[args.shard::args.num_shards], subjects, vis, out_dir, preset, args.cache_dir)


if __name__ == "__main__":
    main()
