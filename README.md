# MPEG Diffusion: Mixed-Resolution Video Generation

[Paper (arXiv:2611.12069)](https://arxiv.org/abs/2611.12069) | [Project Page](https://dennismenn.github.io/mpeg-diffusion/) | [Weights (Hugging Face)](https://huggingface.co/Roblox/mpeg-diffusion)

MPEG Diffusion is a mixed-resolution method for video diffusion transformers: it generates high-resolution tokens in the subject region and low-resolution tokens everywhere else. During denoising, a lightweight prediction head picks the subject region as the high-resolution blocks, per-block K/V projection maps let the two resolutions attend to each other, and a latent mixer merges both tracks into one full-resolution latent before VAE decoding.

This repository implements it on Wan2.1-T2V-14B at 704x1280 (352x640 low resolution) and Wan2.1-T2V-1.3B at 480x832 (240x416 low resolution).

## Installation

MPEG Diffusion requires Python `>=3.10,<3.15`. Create a virtual environment and install the package with its pinned dependencies:

```bash
uv venv --seed --system-site-packages && source .venv/bin/activate
uv pip install -r requirements.txt -e .
```

Download `ckpt.zip` from [mixed-res-dit](https://github.com/cvlab-stonybrook/mixed-res-dit) and copy `ckpts/wan_lt_up.pt` and `ckpts/wan_lt_down.pt` into `checkpoints/resizer/`. Step 3 (mixer training) initializes from these weights.

Download the base Wan2.1 weights and LPIPS backbones:

```bash
bash scripts/0_setup_model.sh              # 14B (default)
MODEL=1.3b bash scripts/0_setup_model.sh   # 1.3B
```

For full DiT training (`TUNE=full`) and step 5 subject labelling, install DeepSpeed and download the labelling models (~17 GB):

```bash
uv pip install setuptools   # DeepSpeed needs it on Python 3.14; `uv venv --seed` omits it on 3.12+
uv pip install --no-deps --no-build-isolation deepspeed==0.19.7 hjson==3.1.0 py-cpuinfo==9.0.0
uv pip install pydantic msgpack ninja psutil
TRAIN=1 bash scripts/0_setup_model.sh
```

## Inference

The trained weights are on Hugging Face at [Roblox/mpeg-diffusion](https://huggingface.co/Roblox/mpeg-diffusion), in a `14b/` and a `1.3b/` release folder. Download one size:

```bash
hf download Roblox/mpeg-diffusion --include "14b/*" --local-dir weights     # 14B
hf download Roblox/mpeg-diffusion --include "1.3b/*" --local-dir weights    # 1.3B
```

Generate a single video on one GPU from trained DiT, head, and mixer checkpoints:

```bash
bash scripts/6_inference.sh \
  --dit_ckpt <step 4 checkpoint> \
  --head <step 5 head> \
  --mixer <step 3 mixer> \
  --prompt "A gray tabby cat jumps onto a sunny wooden windowsill and looks outside."
```

Add `--model 1.3b` to run the 1.3B model at 480x832.

From Python, load either a training run directory (`$RUN`) or a release directory with `MPEGPipeline.from_pretrained`:

```python
from mpeg_diffusion import MPEGPipeline

pipe = MPEGPipeline.from_pretrained("weights/14b", model="14b")
video, mask = pipe("A gray tabby cat jumps onto a sunny windowsill.", seed=0)
pipe.save("cat.mp4")
```

A release folder contains four items: `dit.safetensors` and `config.json` from step 4, `head.safetensors` and `train_config.json` from step 5, and `mixer.safetensors` from step 3. See [`docs/reference.md`](docs/reference.md) for the full Python API, CLI flags, and checkpoint validation rules.

## Training

Prepare training clips at `DATA_PATH` (default `data/openhumanvid`) as one or more CSV files with columns `path` and `caption`. Provide at least 3,300 captioned `.mp4` clips so step 2 has 3,100 training and evaluation clips after holding out the last 200 rows.

Run the full pipeline inside `tmux`:

```bash
MODEL=14b TUNE=full NUM_GPUS=8 bash scripts/run_all.sh
```

At 14B, `TUNE=full` (DeepSpeed ZeRO-2) requires at least 4 GPUs with 183 GB each, while `TUNE=lora` fits on 2 GPUs. `scripts/run_all.sh` runs steps 0 through 6 in order:

| Step | Script | Description | Time on 8 B200 GPUs (14B / 1.3B) |
| --- | --- | --- | --- |
| 0 | `scripts/0_setup_model.sh` | Download Wan2.1, LPIPS, and labelling weights | minutes |
| 1 | `scripts/1_fit_kv_map.sh` | Fit per-block K/V projection maps between resolutions | 1.5 h / 10 min |
| 2 | `scripts/2_train_hr_predictor_for_training.sh` | Encode clip latents and train the `for_training` mask head | 4 h / 1 h (+3 h first encode) |
| 3 | `scripts/3_train_mixer.sh` | Train the latent mixer to merge high- and low-resolution latents | 1.7 h / 1.5 h |
| 4 | `scripts/4_train_mpeg_diffusion.sh` | Fine-tune the base DiT on mixed-resolution token sequences | 2.3 days / 9 h |
| 5 | `scripts/5_train_hr_predictor_for_inference.sh` | Segment clip subjects and train the `object_detection` head | 1.5 h / 40 min |
| 6 | `scripts/6_inference.sh` | Generate one video with the trained pipeline | 3 min / 1 min (1 GPU) |

See [`docs/reference.md`](docs/reference.md) for script environment variables, disk requirements, expected evaluation metrics per step, and resume behavior.

## Credits

- [Phase-Aligned RoPE for Mixed-Resolution Diffusion Transformer](https://arxiv.org/abs/2511.19778) (ECCV 2026) for the learned 2x Wan latent resizer architecture and the `wan_lt_up.pt` and `wan_lt_down.pt` checkpoints.
- [Wan 2.1](https://github.com/Wan-Video/Wan2.1) for the base text-to-video diffusion models.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) for the model and training framework adapted in `mpeg_diffusion/`.
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), and [SAM 2](https://github.com/facebookresearch/sam2) for the subject extraction and segmentation pipeline in step 5.

## Citation

```bibtex
@article{menn2026mpegdiffusion,
  title   = {MPEG-Diffusion: Mixed-Resolution Video Generation},
  author  = {Menn, Dennis and Gu, Tianpei and He, Guande and {V S}, Aryan and Song, Yanke and
             Liu, Nan and Xie, Desai and Huang, Xun and Xu, Chenfeng and Marculescu, Diana},
  journal = {arXiv preprint arXiv:2611.12069},
  year    = {2026}
}
```

## License

This repository is licensed under the Apache License, Version 2.0, Copyright 2026 Roblox Corporation; see `LICENSE` for the full license text. Third-party code and runtime models retain their original licenses as listed in `NOTICE`.
