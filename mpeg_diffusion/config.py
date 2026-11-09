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

"""Run settings of the command lines: the model presets, and ``--config_path file.yaml [--opts key=value ...]``.

Model presets
    ``configs/models/wan14b.yaml`` and ``wan1.3b.yaml`` hold every value that depends on the Wan model: the model id,
    the resolution, the DiT width, the object head's block, the step the heads read (also inference's default
    ``--switch_step``), the K/V map type and rank, the default seed, the mixer window and the GPUs and steps the
    DiT tuning was run with. ``load_preset("14b")`` returns a ``ModelPreset``. Every command line that needs them
    takes ``--model 14b|1.3b`` (``add_model_argument``; default 14b) and reads the preset; an explicit flag overrides
    a value (``fill_from_preset``). Change a preset by editing its yaml.

    ``python -m mpeg_diffusion.config --model 1.3b --shell`` prints the preset as shell assignments, which
    ``scripts/env.sh`` evaluates.

``--config_path`` and ``--opts``
    The yaml holds flag names without ``--``; ``--opts`` overrides single keys. Used by the DiT training
    (``train/args.py``) and the mixer training (``mixer/train.py``).
"""

import argparse
import shlex
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

# --opts values stay text (argparse converts the types); only these words are translated.
OPT_LITERALS = {"true": True, "false": False, "null": None}


def config_to_argv(parser, cfg):
    """The argv that sets every key of ``cfg`` (exact flag names only: argparse would accept a shortened key)."""
    actions = {a.dest: a for a in parser._actions}
    argv = []
    for key, value in cfg.items():
        if key not in actions:
            parser.error(f"unknown config key: {key}")
        flag = f"--{key}"
        if isinstance(actions[key], argparse._StoreTrueAction):
            if not isinstance(value, bool):
                parser.error(f"{key} must be true or false, got {value!r}")
            if value:
                argv.append(flag)
        elif isinstance(actions[key], argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error(f"{key} must be true or false, got {value!r}")
            argv.append(flag if value else f"--no-{key}")
        elif value is None:
            continue
        elif isinstance(value, list):
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    return argv


def parse_args_with_config(parser, argv=None, check=None):
    """``parser``'s flags, or a ``--config_path`` yaml plus ``--opts``; ``check(parser, args)`` validates the result."""
    argv = sys.argv[1:] if argv is None else list(argv)
    run = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    run.add_argument("--config_path", type=str, default=None)
    run.add_argument("--opts", nargs="*", default=[])
    run_args, rest = run.parse_known_args(argv)
    if run_args.config_path is None:
        args = parser.parse_args(argv)
    else:
        if rest:
            run.error(f"with --config_path, pass overrides as --opts key=value (got {rest})")
        with open(run_args.config_path) as f:
            cfg = yaml.safe_load(f) or {}
        for opt in run_args.opts:
            key, sep, value = opt.partition("=")
            if not sep:
                run.error(f"--opts expects key=value, got {opt!r}")
            cfg[key] = OPT_LITERALS.get(value.lower(), value)
        args = parser.parse_args(config_to_argv(parser, cfg))
    return check(parser, args) if check else args


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------

PRESET_DIR = Path(__file__).resolve().parent.parent / "configs" / "models"
PRESET_FILES = {"14b": "wan14b.yaml", "1.3b": "wan1.3b.yaml"}
MODEL_CHOICES = tuple(PRESET_FILES)
DEFAULT_MODEL = "14b"
CELL = 16  # px of one low-res token; a block of the object head is 2x2 of them (32 px)
KV_MAP_TYPES = ("linear", "average_delta")


@dataclass(frozen=True)
class TunePreset:
    """Step 4 (the DiT tuning) as we ran it: ``gpus`` GPUs for ``steps`` steps each."""

    gpus: int
    steps: int
    save_steps: int
    preview_steps: int


@dataclass(frozen=True)
class ModelPreset:
    """Everything that depends on the Wan model. ``height`` x ``width`` is the high-res size ("480" in the code)."""

    name: str
    model_id: str
    height: int
    width: int
    dim: int
    object_layer: int
    head_step: int
    kv_map_type: str
    kv_map_rank: int | None
    seed: int
    mixer_window: int
    tune: dict

    @property
    def switch_step(self) -> int:
        """Inference's default first mixed-res step: the step the heads read."""
        return self.head_step

    @property
    def low_height(self) -> int:
        return self.height // 2

    @property
    def low_width(self) -> int:
        return self.width // 2

    @property
    def grid(self) -> tuple[int, int]:
        """Low-res token grid (rows, columns) of one latent frame: 15 x 26 on 1.3B, 22 x 40 on 14B."""
        return self.low_height // CELL, self.low_width // CELL

    def tokens(self, num_frames: int = 81) -> int:
        """Low-res tokens of one video: 8190 on 1.3B (21 latent frames of 15 x 26)."""
        rows, cols = self.grid
        return ((num_frames - 1) // 4 + 1) * rows * cols


def _check_preset(preset: ModelPreset, source) -> ModelPreset:
    if preset.kv_map_type not in KV_MAP_TYPES:
        raise ValueError(f"{source}: kv_map_type must be one of {KV_MAP_TYPES}, got {preset.kv_map_type!r}")
    if (preset.kv_map_type == "average_delta") != (preset.kv_map_rank is not None):
        raise ValueError(f"{source}: kv_map_rank is required by, and only accepted for, kv_map_type average_delta")
    if preset.height % 32 or preset.width % 32:
        raise ValueError(f"{source}: height and width must be multiples of 32, got {preset.height}x{preset.width}")
    return preset


def load_preset(model: str = DEFAULT_MODEL, directory=None) -> ModelPreset:
    """The preset of ``--model`` (``14b`` or ``1.3b``) from ``configs/models/`` (or ``directory``)."""
    if model not in PRESET_FILES:
        raise ValueError(f"model must be one of {MODEL_CHOICES}, got {model!r}")
    path = Path(directory or PRESET_DIR) / PRESET_FILES[model]
    if not path.is_file():
        raise FileNotFoundError(f"model preset {path} not found: install the repo with `uv pip install -e .` so "
                                f"its configs/models/ folder is next to the package")
    raw = yaml.safe_load(path.read_text())
    names = {f.name for f in fields(ModelPreset)}
    if set(raw) != names:
        raise ValueError(f"{path}: keys must be exactly {sorted(names)}; missing {sorted(names - set(raw))}, "
                         f"unknown {sorted(set(raw) - names)}")
    if raw["name"] != model:
        raise ValueError(f"{path}: name is {raw['name']!r}, expected {model!r}")
    raw["tune"] = {tune: TunePreset(**values) for tune, values in raw["tune"].items()}
    return _check_preset(ModelPreset(**raw), path)


def add_model_argument(parser) -> None:
    """``--model 14b|1.3b``: the preset of ``configs/models/`` the other defaults come from."""
    parser.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL,
                        help="Wan model preset (configs/models/): sets the model id, resolution, DiT width, head "
                             "layer and step, K/V map and mixer window. An explicit flag overrides it. "
                             "Default: %(default)s.")


def fill_from_preset(args, preset: ModelPreset, **flags) -> None:
    """Set each ``args.<flag>`` that is None to ``preset.<field>``; ``flags`` maps a flag to a preset field
    (``height="height"``), or to a function of the preset."""
    for flag, field in flags.items():
        if getattr(args, flag) is None:
            setattr(args, flag, field(preset) if callable(field) else getattr(preset, field))


def preset_shell_lines(preset: ModelPreset, tune: str | None = None) -> list[str]:
    """The preset as ``NAME=value`` shell lines (for ``eval``); ``tune`` adds that tune's ``TUNE_*`` values."""
    values = {"MODEL_ID": preset.model_id, "HEIGHT": preset.height, "WIDTH": preset.width, "DIM": preset.dim,
              "OBJECT_LAYER": preset.object_layer, "HEAD_STEP": preset.head_step,
              "KV_MAP_TYPE": preset.kv_map_type,
              "KV_MAP_RANK": "" if preset.kv_map_rank is None else preset.kv_map_rank,
              "SEED": preset.seed, "MIXER_WINDOW": preset.mixer_window}
    if tune is not None:
        if tune not in preset.tune:
            raise ValueError(f"tune must be one of {sorted(preset.tune)}, got {tune!r}")
        values.update({"REF_GPUS": preset.tune[tune].gpus, "REF_STEPS": preset.tune[tune].steps,
                       "REF_SAVE": preset.tune[tune].save_steps, "REF_PREVIEW": preset.tune[tune].preview_steps})
    return [f"PRESET_{name}={shlex.quote(str(value))}" for name, value in values.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print a model preset (configs/models/).")
    add_model_argument(parser)
    parser.add_argument("--tune", default=None, help="with --shell, also the GPUs and steps of this tune (full, lora)")
    parser.add_argument("--shell", action="store_true", help="print NAME=value shell lines, as scripts/env.sh reads")
    args = parser.parse_args(argv)
    preset = load_preset(args.model)
    if args.shell:
        try:
            lines = preset_shell_lines(preset, args.tune)
        except ValueError as error:
            parser.error(str(error))
        print("\n".join(lines))
    else:
        for field in fields(preset):
            print(f"{field.name}: {getattr(preset, field.name)}")


if __name__ == "__main__":
    main()
