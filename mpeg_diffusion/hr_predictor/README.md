# HR predictor

A linear head on the frozen Wan2.1 kvmap model. It scores every 240 block of the video, and the best blocks are
rendered at high resolution (480). There are 2 heads, one per `--mode`:

| mode | head input | label | used by |
|---|---|---|---|
| `for_training` | the clean 480 latent, 256 | LPIPS of the 240 decode vs the real 480 video | DiT and mixer training: each frame's top 25% (`latent_head` in `configs/dit_config.yaml`) |
| `object_detection` | LayerNorm of block 12's output on 1.3B (block 16 on 14B), 1536 (14B: 5120) | subject mask S from `preprocess.py` | inference `--mask`: the main object's region |

## Files

```
make_split.py         the fixed-seed train / eval split of the clip cache, with captions -> $SPLIT (split.json)
preprocess.py         labels for object_detection: caption -> subject phrase (Qwen2.5-7B) -> Grounding DINO + SAM 2 -> S
train.py              train one head (--mode)
visualization.py      video | head score | mask, on clips
head_mask.py          a trained head -> high-res mask (LatentHead, ObjectHead); used by inference and the mixer
common.py              shared code: model, forward at the head's step, labels, loss, drawing
mask_postprocess.py    object_detection scores -> mask (object_region); also used by inference
```

## Run

`scripts/2_train_hr_predictor_for_training.sh` builds the clip cache (`mpeg_diffusion/mixer/create_training_data.py`) and
the split (`make_split.py`), then trains and visualizes the `for_training` head;
`scripts/5_train_hr_predictor_for_inference.sh` labels the clips (`preprocess.py`) and trains the `object_detection` head
on step 4's DiT. Each script also runs on its own, e.g. `python -m mpeg_diffusion.hr_predictor.train --help`.
