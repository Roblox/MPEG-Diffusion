# MPEG Diffusion Reference

This document accompanies [`../README.md`](../README.md) with detailed configuration, API signatures, disk requirements, and training diagnostics.

## Disk Space and Work Directory

All scripts write generated files and caches under `$WORKDIR` (default `./work`, which `.gitignore` ignores). Nothing writes to the source tree or `/tmp` by default.

| Artifact | Path | Size |
| --- | --- | --- |
| Base 1.3B weights (step 0) | `models/` | ~30 GB (Wan2.1-T2V-1.3B, its Diffusers VAE, and DiffSynth's converted T5 and VAE; the 14B model also uses its T5, VAE, and tokenizer) |
| 14B DiT weights (step 0) | `$MODELS` (`$WORKDIR/wan14b_models`) | 54 GB |
| Labelling models (step 0, `TRAIN=1`) | Hugging Face cache | ~17 GB |
| K/V statistics (step 1) | `$STATS` (`$WORKDIR/kv_stats` or `$WORKDIR/kv_stats_14b_720`) | 1.3B: ~31 GB per timestep (~186 GB across 6 timesteps). 14B: ~490 GB per timestep (~2.9 TB across 6 timesteps) |
| Clip caches (step 2) | `$MIXER_CACHE`, `$MIXER_CACHE_VAL` | ~5 MB per clip at 480x832, ~12 MB per clip at 704x1280 (30,000 training clips + 100 validation clips) |
| DiT checkpoints (step 4) | `$RUN/dit/` | Per `step-<N>.safetensors`: ~7.4 GB (1.3B), 17.1 GB (14B `TUNE=lora`), ~45 GB (14B `TUNE=full`). The latest step also keeps `step-<N>.optimizer.pt` (34 GB at 14B `TUNE=lora`) |

Later steps read only the fitted K/V maps in `$OUT/$KV_FIT`, so you can delete `$STATS` after step 1 finishes.

## Step Verification Checks

Each pipeline stage produces quantitative metrics or visual samples you can check before running the next stage:

| Step | Script | Expected Check (14B / 1.3B) |
| --- | --- | --- |
| 0 | `0_setup_model.sh` | Base weights exist in `models/` (and `$MODELS` for 14B) |
| 1 | `1_fit_kv_map.sh` | Up-projected V centered cosine on held-out clips reaches `0.55 / 0.60` vs `0.36 / 0.39` for plain average/copy (`python -m mpeg_diffusion.kv_map.evaluate --fit_dir $OUT/$KV_FIT`) |
| 2 | `2_train_hr_predictor_for_training.sh` | `selector_topk_overlap` in `$OUT/hr_predictor/for_training/train_log.jsonl` reaches `0.50 / 0.50` (random baseline: `0.25`) |
| 3 | `3_train_mixer.sh` | Validation LPIPS vs ground-truth video reaches `0.122 / 0.117` (plain merge: `0.124 / 0.129`), with no seams in `$OUT/mixer/samples/` |
| 4 | `4_train_mpeg_diffusion.sh` | Training loss decreases and preview videos in `$RUN/dit/samples/` are sharp with no seams |
| 5 | `5_train_hr_predictor_for_inference.sh` | `selector_correlation` with subject masks reaches `0.36 / 0.45` (starting from `0`), and `$RUN/hr_predictor/vis/` shows the region on the subject |
| 6 | `6_inference.sh` | Generated video in `$RUN/inference/` shows no boundary artifacts, no jump at the switch step, and no temporal flicker |

## Script Environment Variables

Pass environment variables before any script, for example `MODEL=1.3b NUM_GPUS=4 bash scripts/run_all.sh`. All variables are optional.

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL` | `14b` | Model preset: `14b` (704x1280) or `1.3b` (480x832) |
| `TUNE` | `full` | Step 4 training mode: `full` (all DiT weights with DeepSpeed ZeRO-2) or `lora` (rank-32 LoRA) |
| `NUM_GPUS` | Auto (`1`, `2`, `4`, or `8`) | Number of GPUs used per step. The default is the number of entries in `CUDA_VISIBLE_DEVICES` when it is set, otherwise the number of GPUs `nvidia-smi` finds, rounded down to `1`, `2`, `4`, or `8`. The scripts use the first `NUM_GPUS` entries of `CUDA_VISIBLE_DEVICES`, or GPUs `0` through `NUM_GPUS - 1` when it is unset. Steps 3 and 4 scale step counts inversely with `NUM_GPUS` to train on the same total clips (32k in step 3; 80k in step 4, which is 10,000 steps on 8 GPUs) |
| `DATA_PATH` | `data/openhumanvid` | CSV file or directory of CSV files with `path` (`.mp4` appended if extensionless) and `caption` columns |
| `WORKDIR` | `./work` | Root directory for caches, statistics, and training outputs |
| `OUT` | `$WORKDIR/wan14b_720/formal_train` or `$WORKDIR/wan_1_3b` | Output directory shared across steps 1 through 3 |
| `STATS` | `$WORKDIR/kv_stats_14b_720` or `$WORKDIR/kv_stats` | Step 1 normal-equation statistics directory |
| `MODELS` | `$WORKDIR/wan14b_models` | Local directory for the 14B DiT weights |
| `MIXER_CACHE`, `MIXER_CACHE_VAL` | `$WORKDIR/mixer_cache_720` and `$WORKDIR/mixer_cache_val_720` (14B), or `$WORKDIR/mixer_cache` and `$WORKDIR/mixer_cache_val` (1.3B) | Step 2 encoded latent caches for training and validation |
| `SPLIT` | `$OUT/hr_predictor/split.json` | Step 2 fixed-seed train/eval split (3,000 train + 100 eval clips) |
| `MIXER`, `DIT` | Preset-dependent | Run names for steps 3 and 4 (used for `$RUN=$OUT/$DIT` and Weights & Biases) |
| `MIXER_OPTS` | Empty | Space-separated `key=value` overrides for `configs/mixer_config.yaml` (including `height`, `width`, `window`) |
| `DIT_STEP`, `SAVE_STEPS`, `PREVIEW_STEPS`, `WARMUP` | Scaled from preset by `NUM_GPUS` | Step 4 total steps, checkpoint interval, preview video interval, and linear warmup steps (`WARMUP` applies to `TUNE=full` only) |
| `LR`, `KV_LR` | `LR`: `2.0e-6`; `KV_LR`: same as `LR` | Step 4 learning rates for DiT weights/resolution embedding and K/V maps under `TUNE=full`. `TUNE=lora` ignores both and uses `1e-4` and `1e-5` |
| `DIT_CKPT` | `$RUN/dit/step-$DIT_STEP.safetensors` | DiT checkpoint loaded by steps 5 and 6 |
| `HEAD_ARGS` | Empty | Extra CLI flags passed to `mpeg_diffusion.hr_predictor.train` in steps 2 and 5 |
| `NUM_CLIPS` | `30000` | Maximum training clips encoded in step 2 |
| `LOCAL_STEPS`, `LOCAL_SAMPLE_STEPS` | Unset, `10` | Run step 4 for `LOCAL_STEPS` into `$WORKDIR/${DIT}_local` with `LOCAL_SAMPLE_STEPS` preview denoising steps to test memory and speed |
| `WANDB` | Unset | Set `WANDB=1` to log steps 3 and 4 to Weights & Biases |
| `TRAIN` | Unset (`1` in `run_all.sh`) | Set `TRAIN=1` in step 0 to download step 5's labelling models (step 5 runs with `HF_HUB_OFFLINE=1`) |
| `START` | `0` | In `scripts/run_all.sh`, skip steps before `START`; step logs write to `$OUT/logs/` |

The Python package itself reads only `WORKDIR`, `DATA_PATH`, `MPEG_ATTENTION` (`sdpa` by default, or `auto` to allow DiffSynth to select FlashAttention or SageAttention), and distributed launch variables (`RANK`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`).

## Model Presets

`configs/models/wan14b.yaml` and `configs/models/wan1.3b.yaml` define all model-specific defaults:

| Key | `14b` (`wan14b.yaml`) | `1.3b` (`wan1.3b.yaml`) | Meaning |
| --- | --- | --- | --- |
| `model_id` | `Wan-AI/Wan2.1-T2V-14B` | `Wan-AI/Wan2.1-T2V-1.3B` | Hugging Face model ID |
| `height`, `width` | `704`, `1280` | `480`, `832` | High-resolution video dimensions (low resolution is half in each axis) |
| `dim` | `5120` | `1536` | DiT hidden dimension and object head input width |
| `object_layer` | `16` | `12` | DiT block whose output feeds the `object_detection` head |
| `head_step` | `25` | `40` | Denoising step read by the head and default inference `--switch_step` |
| `kv_map_type`, `kv_map_rank` | `average_delta`, `1024` | `linear`, `null` | K/V projection parameterization and rank |
| `seed` | `0` | `1` | Default inference seed |
| `mixer_window` | `3` | `6` | Latent frames decoded per mixer training step |
| `tune` | `full`: 64x1250, `lora`: 32x2500 | `full`: 64x1250, `lora`: 8x10000 | Reference GPU and step counts for step 4 |

In internal module and variable names, `"480"` and `"240"` refer to the high-resolution and low-resolution tracks regardless of whether the preset is 704x1280 or 480x832. Inspect a preset with `python -m mpeg_diffusion.config --model 1.3b`. Every CLI accepts `--model 14b|1.3b`, and explicit flags override preset values. Keep the package installed in editable mode (`-e .`) so `mpeg_diffusion` resolves `configs/models/` from the repository root.

## Python API and CLI Inference

`mpeg_diffusion.MPEGPipeline` (defined in `mpeg_diffusion/api.py`) provides the Python interface:

- `MPEGPipeline.from_pretrained(path, model="14b", device="cuda", wan_dir=None)` loads from a release folder or a training `$RUN` folder. `wan_dir` points to a local directory containing `diffusion_pytorch_model*.safetensors`, `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.1_VAE.pth`, and `google/umt5-xxl/` to avoid downloading from Hugging Face.
- `MPEGPipeline.from_files(dit, head, mixer, model="14b", device="cuda", wan_dir=None, *, height=None, width=None, kv_map_type=None, kv_map_rank=None, model_id=None, switch_step=None)` loads from explicit checkpoint file paths with optional preset overrides.
- `pipe(prompt, seed=None, negative_prompt=None, num_frames=81, steps=50, cfg_scale=5.0, switch_step=None)` runs all tokens at low resolution until `switch_step`, predicts the high-resolution block mask with the `object_detection` head, finishes denoising at mixed resolution, merges the two tracks with the mixer, and decodes with the Wan VAE. Returns `(video, mask)` where `video` is a `[T, H, W, 3]` `uint8` NumPy array and `mask` is a `[T_latent, H/32, W/32]` boolean tensor.
- `pipe.save(path, video=None, mask=None, fps=15, quality=5, outline=False)` saves `video` (defaulting to the last generated video) as an MP4 file. Passing `outline=True` also writes `<path stem>_with_mask.mp4` with the high-resolution region outlined.

### Folder Layouts and CLI Flags

`MPEGPipeline.from_pretrained(path)` and `python inference.py --path <folder>` (also installed as the `mpeg-diffusion-inference` command) accept two folder layouts:

1. Release folder: contains `dit.safetensors`, `config.json` (keys: `model_id`, `kv_map_type`, `kv_map_rank`, `height`, `width`, `res_embedding`), `head.safetensors`, `train_config.json` (keys: `model_id`, `height`, `width`, `layer`, `dim`, `step`), and `mixer.safetensors`.
2. Run folder (`$RUN`): contains `dit/step-<N>.safetensors` (automatically selects the highest `N`) with `dit/config.json`, `hr_predictor/object_detection/head.safetensors` with `train_config.json`, and `mixer/mixer.safetensors` in `$RUN` or its parent `$OUT` directory.

You can also pass files explicitly to `inference.py`:

```bash
python inference.py --model 1.3b \
  --lora_checkpoint <dit.safetensors> \
  --mask <head.safetensors> \
  --mixer_ckpt <mixer.safetensors> \
  --prompt "A gray tabby cat jumps onto a sunny windowsill."
```

Additional `inference.py` flags include `--wan_dir`, `--model_id`, `--height`, `--width`, `--num_frames` (must be `4k + 1`, default `81`), `--num_inference_steps` (`50`), `--cfg_scale` (`5.0`), `--seed`, `--negative_prompt`, `--kv_map_type`, `--kv_map_rank`, `--object_alpha` (`0.4`; a block is in the high-resolution region when its smoothed head score is above background + alpha × (peak − background), so a lower value gives a larger region), `--switch_step`, `--fps` (`15`), `--quality` (`5`), and `--output_dir` (`./outputs/video`).

### Checkpoint Compatibility Checks

Before loading model weights, `check_inputs` verifies both `config.json` (next to the DiT checkpoint) and `train_config.json` (next to the head) against the requested `--model`, resolution, K/V map configuration, and `switch_step`. Any mismatch raises a `ValueError` listing all conflicting settings. Legacy checkpoints saved without metadata still load and fall back to the preset settings, printing up to two warnings: one from `check_dit` when `config.json` is missing next to the DiT checkpoint, and one from `check_head` when the head lacks model metadata.

### Inference Memory and Determinism

During loading, the DiT checkpoint is read into CPU RAM and copied to the GPU one tensor at a time so the GPU never holds duplicate DiT weights. The T5 text encoder stays in CPU RAM between calls and moves to the GPU only during prompt encoding. On the 1.3B model at 480x832 (81 frames), GPU memory sits at 5.3 GB between calls, peaks at 16.2 GB during loading, and peaks at 16.4 GB during generation. Calling `pipe` with the same `seed` seeds Python, NumPy, and PyTorch RNGs and enables cuDNN determinism, producing bit-identical videos.

## Training Checkpoints and Resume Behavior

Step 4 saves `step-<N>.safetensors` every `SAVE_STEPS` steps, along with `step-<N>.optimizer.pt`, `step-<N>.meta.pt`, and per-rank `step-<N>.rank<r>.pt` files for the latest step. Set `resume_from_checkpoint` in `configs/dit_config.yaml` (or via `--opts resume_from_checkpoint=...`) to a `step-<N>.safetensors` path to resume training.

- `TUNE=lora`: restores the model weights, optimizer, learning-rate scheduler, and step and epoch counters. When resumed with the same GPU count, it also restores the stateful dataloader position (`torchdata>=0.8`) and RNG states; with a different GPU count, data order and RNG start fresh.
- `TUNE=full` (DeepSpeed ZeRO-2): cannot resume optimizer state because `step-<N>.optimizer.pt` stores only rank 0's ZeRO shard. Attempting to resume raises `NotImplementedError`; move `step-<N>.meta.pt` aside to restart from the saved model weights with a fresh optimizer and schedule.

## Repository Layout

```text
mpeg_diffusion/      Python package (`python -m mpeg_diffusion.<module>`)
  runtime.py         Attention backend (`MPEG_ATTENTION`) and `WORKDIR` setup on import
  config.py          Model presets (`configs/models/`), `--model`, and `--config_path` / `--opts` parsing
  api.py             Public `MPEGPipeline` Python interface
  checkpoints.py     DiT and head metadata sidecars and compatibility checks
  kv_maps.py         Per-block K/V resolution projection maps (`linear` and `average_delta`)
  clips.py           Training clip dataset (`VideoClipDataset`: CSV loading, video decode, spatial crop)
  utility.py         Deterministic shuffle (`SeededShuffle`) and training state save/restore
  wan/               Mixed-resolution pipeline, DiT forward, flow-matching loss, preview logger, and runner;
                     `layout.py` defines high/low-resolution token packing
  inference/         CLI (`cli.py`, `args.py`), checkpoint loading (`loader.py`), and sampling (`generate.py`)
  train/             DiT training entry point (`dit.py`, `args.py`, `module.py`)
  kv_map/            Step 1 scripts: `generate_data.py`, `fit_one_map.py`, `fit_rank_map.py`, `evaluate.py`
  hr_predictor/      Mask prediction heads (`make_split.py`, `preprocess.py`, `train.py`, `visualization.py`,
                     `head_mask.py`, `mask_postprocess.py`, `common.py`); see `mpeg_diffusion/hr_predictor/README.md`
  mixer/             Latent mixer and resizers (`latent_mixer.py`, `latent_resizer.py`, `create_training_data.py`, `train.py`)
configs/             `models/wan14b.yaml`, `models/wan1.3b.yaml`, `dit_config.yaml`, `mixer_config.yaml`, `sample_prompts.txt`
scripts/             `0_setup_model.sh` through `6_inference.sh`, `run_all.sh`, `env.sh`, and `license_headers.py`
inference.py         Top-level CLI script for single-video generation
```

`pyproject.toml` pins [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) to commit `7686e54d41d25c0e8ed5f1318acc23b6bb832654` (version 2.1.8) because `mpeg_diffusion/wan/` rebinds its internal methods. Run `python scripts/license_headers.py --check` (or `--fix`) to verify or update the Apache 2.0 headers across tracked `.py` and `.sh` files.

## Known Numeric Behaviours

- DiT training keeps the K/V maps and `res_embedding` in `float32`, whereas inference reads both from the checkpoint as `bfloat16`, so their values are rounded to `bfloat16`.
- Step 2's training cache (`create_training_data.py` without `--validation`) samples each clip's temporal start frame and spatial crop using Python's unseeded `random` module, so training caches are not bit-identical across rebuilds. Validation clips (`--validation`, the last 200 CSV rows) seed `random.Random(idx)` by clip index and are deterministic.
- In `TUNE=lora` runs with `res_embedding=true`, the resolution embedding parameter group omits an explicit `lr` key and therefore trains at `--learning_rate` (`1e-4`) rather than `--kv_maps_lr` (`1e-5`).
- When `--lr_warmup_steps` is `0` (the `TUNE=lora` default), `make_scheduler` uses `torch.optim.lr_scheduler.ConstantLR(optimizer)` with PyTorch's default `factor=1/3` and `total_iters=5`, running the first 5 training steps at one-third of `--learning_rate`.
