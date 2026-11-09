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

"""The settings each checkpoint needs, stored next to it, and the check of a run against them.

Head: ``train_config.json`` next to ``head.safetensors`` (written by ``hr_predictor/train.py``) holds ``model_id``,
``height``, ``width``, ``layer`` (the DiT block the head reads; null for the for_training head), ``dim`` (the head's
input width) and ``step`` (the denoising step it reads), besides the training settings.

DiT: ``config.json`` next to the DiT checkpoints (written by ``train/dit.py`` into ``--output_path``; a release
folder has it next to ``dit.safetensors``) holds ``model_id``, ``kv_map_type``, ``kv_map_rank``, ``height``,
``width`` and ``res_embedding``.

``check_head`` and ``check_dit`` raise one ``ValueError`` that lists every mismatch with the run. A file written
before these keys existed still loads: the run's preset stands in for what is missing, with a one-line warning.
"""

import json
from pathlib import Path

HEAD_KEYS = ("model_id", "height", "width", "layer", "dim", "step")
DIT_KEYS = ("model_id", "kv_map_type", "kv_map_rank", "height", "width")
DIT_CONFIG = "config.json"
HEAD_CONFIG = "train_config.json"


def _warn(message):
    print(f"[checkpoint] warning: {message}", flush=True)


def _read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def head_metadata(head_path) -> dict | None:
    """``train_config.json`` next to the head, or None when there is none."""
    return _read(Path(head_path).parent / HEAD_CONFIG)


def dit_config_path(dit_path) -> Path:
    return Path(dit_path).parent / DIT_CONFIG


def dit_metadata(dit_path) -> dict | None:
    """``config.json`` next to the DiT checkpoint, or None when there is none."""
    return _read(dit_config_path(dit_path))


def write_dit_config(folder, *, model_id, kv_map_type, kv_map_rank, height, width, res_embedding) -> Path:
    """``<folder>/config.json``: what loading the DiT checkpoints in ``folder`` needs to know."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / DIT_CONFIG
    path.write_text(json.dumps({
        "model_id": model_id, "kv_map_type": kv_map_type, "kv_map_rank": kv_map_rank,
        "height": height, "width": width, "res_embedding": res_embedding}, indent=1) + "\n")
    return path


def _mismatches(what, found, expected, keys):
    return [f"{key}: {what} has {found[key]!r}, this run needs {expected[key]!r}"
            for key in keys if key in found and found[key] != expected[key]]


def check_head(head_path, expected, feature_dim=None, keys=HEAD_KEYS) -> dict:
    """Check the head at ``head_path`` against the run's ``expected`` {model_id, height, width, layer, dim, step}
    (only ``keys``).

    ``feature_dim`` is the input width of the head's weights (read from the weights, so it is checked even for an
    old head). A head with none of ``model_id``, ``height``, ``width``, ``layer``, ``dim`` (an old
    ``train_config.json``, or none) is taken to match the run: one warning. Returns the head's metadata.
    """
    metadata = head_metadata(head_path)
    found = dict(metadata or {})
    if not any(key in found for key in keys if key != "step"):
        parts = [str(expected["model_id"])] if "model_id" in expected else []
        if "height" in expected and "width" in expected:
            parts.append(f"{expected['height']}x{expected['width']}")
        if "layer" in expected:
            parts.append(f"block {expected['layer']}")
        _warn(f"{head_path} has no model metadata (an old head): assuming it was trained for this run's preset "
              f"({', '.join(parts)})")
    if feature_dim is not None:
        found["dim"] = feature_dim
    errors = _mismatches("the head", found, expected, keys)
    if errors:
        raise ValueError(f"the head {head_path} does not match this run:\n  " + "\n  ".join(errors)
                         + "\nPass the --model, --switch_step and size the head was trained with, or train a head "
                           "for this run.")
    return found


def check_latent_head(head_path, expected) -> dict:
    """The for_training head of DiT and mixer training: only its model and resolution must match the run."""
    return check_head(head_path, expected, keys=("model_id", "height", "width"))


def check_dit(dit_path, expected) -> dict | None:
    """Check ``config.json`` next to the DiT checkpoint against ``expected`` {model_id, kv_map_type, kv_map_rank,
    height, width}. No ``config.json`` (an old checkpoint): one warning, and the run's values stand. Returns the
    checkpoint's metadata or None."""
    metadata = dit_metadata(dit_path)
    if metadata is None:
        _warn(f"no {DIT_CONFIG} next to {dit_path} (an old checkpoint): assuming it was trained for this run's "
              f"settings ({expected['model_id']}, {expected['kv_map_type']}, rank {expected['kv_map_rank']}, "
              f"{expected['height']}x{expected['width']})")
        return None
    errors = _mismatches("the checkpoint", metadata, expected, DIT_KEYS)
    if errors:
        raise ValueError(f"the DiT checkpoint {dit_path} does not match this run (see {dit_config_path(dit_path)}):"
                         "\n  " + "\n  ".join(errors)
                         + "\nPass --model (or the flags) the checkpoint was trained with.")
    return metadata
