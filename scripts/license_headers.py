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

"""Check or fix the license header of every source file: each tracked ``*.py`` and ``*.sh``.

  python scripts/license_headers.py --check   exit 1 and list the files without the right header (for CI)
  python scripts/license_headers.py --fix     add or update the headers; running it again changes nothing

A header is a block of ``#`` comment lines at the top of the file, after a ``#!`` line when there is one, followed by
one blank line. Files whose body (the file without the header and the ``#!`` line) has 100 lines or fewer get the
two-line SPDX header; longer ones get the full Apache 2.0 header. Files adapted from other projects carry their
original notice under the Roblox header, from the ATTRIBUTION table below. Empty ``__init__.py`` files, YAML and
Markdown are not source files and are skipped. Edit COPYRIGHT, SPDX, FULL or ATTRIBUTION to change what is written.
"""

import argparse
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YEAR = 2026
COPYRIGHT = f"Copyright {YEAR} Roblox Corporation"
SPDX = [COPYRIGHT, "SPDX-License-Identifier: Apache-2.0"]
FULL = [
    COPYRIGHT,
    "",
    'Licensed under the Apache License, Version 2.0 (the "License");',
    "you may not use this file except in compliance with the License.",
    "You may obtain a copy of the License at",
    "",
    "    https://www.apache.org/licenses/LICENSE-2.0",
    "",
    "Unless required by applicable law or agreed to in writing, software",
    'distributed under the License is distributed on an "AS IS" BASIS,',
    "WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.",
    "See the License for the specific language governing permissions and",
    "limitations under the License.",
]
MAX_SPDX_LINES = 100  # body lines, header not counted

DIFFSYNTH = ("Portions adapted from DiffSynth-Studio (https://github.com/modelscope/DiffSynth-Studio), "
             "Copyright 2023 Zhongjie Duan, licensed under the Apache License, Version 2.0; modified by Roblox.")
MIXED_RES_DIT = ("Adapted from mixed-res-dit (https://github.com/cvlab-stonybrook/mixed-res-dit), "
                 "Copyright (c) 2026 CVLab@StonyBrook, MIT License (full text in NOTICE); modified by Roblox.")
# Files with code from other projects: the notice that goes under the Roblox header. Only files whose code follows
# DiffSynth's (the loader, sampler and DiT forward, the loss, the training loop, the training module's construction
# order, the argument names and defaults); files that only import or subclass it (wan/logger.py) carry no notice.
# train/dit.py follows DiffSynth's training script (about a quarter of its lines match). Checked against NOTICE and the
# provenance audit of 2026-11-03 (tstack journal mpeg-diffusion).
ATTRIBUTION = {
    "mpeg_diffusion/wan/pipeline.py": DIFFSYNTH,
    "mpeg_diffusion/wan/dit.py": DIFFSYNTH,
    "mpeg_diffusion/wan/loss.py": DIFFSYNTH,
    "mpeg_diffusion/wan/runner.py": DIFFSYNTH,
    "mpeg_diffusion/train/module.py": DIFFSYNTH,
    "mpeg_diffusion/train/dit.py": DIFFSYNTH,
    "mpeg_diffusion/train/args.py": DIFFSYNTH,
    "mpeg_diffusion/inference/args.py": DIFFSYNTH,
    "mpeg_diffusion/mixer/latent_resizer.py": MIXED_RES_DIT,
}
COMMENT_WIDTH = 100


def source_files():
    """Tracked ``*.py`` and ``*.sh`` files, plus new ones git does not ignore, that are not empty ``__init__.py``."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py", "*.sh"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    paths = sorted({line for line in listed if line and (ROOT / line).is_file()})
    return [p for p in paths if not (Path(p).name == "__init__.py" and not (ROOT / p).read_text().strip())]


def comment(lines):
    return [f"# {line}".rstrip() for line in lines]


def split_header(text):
    """``(shebang lines, header lines, body)`` of a file's text: the ``#!`` line, the leading comment block that starts
    with a Roblox copyright line and the blank line after it, and the rest."""
    lines = text.split("\n")
    shebang = lines[:1] if lines and lines[0].startswith("#!") else []
    rest = lines[len(shebang):]
    header = []
    if rest and rest[0].startswith("# Copyright ") and "Roblox Corporation" in rest[0]:
        while rest and rest[0].startswith("#"):
            header.append(rest.pop(0))
        if rest and not rest[0].strip():
            rest.pop(0)
    return shebang, header, rest


def wrap(text):
    """``text`` as comment-width lines, never splitting a copyright holder's notice across two lines."""
    keep = ("Copyright 2023 Zhongjie Duan", "Copyright (c) 2026 CVLab@StonyBrook")
    for phrase in keep:
        text = text.replace(phrase, phrase.replace(" ", "\x00"))
    return [line.replace("\x00", " ") for line in textwrap.wrap(text, COMMENT_WIDTH - 2)]


def wanted_header(path, body_lines):
    lines = SPDX if len(body_lines) <= MAX_SPDX_LINES else FULL
    out = comment(lines)
    if path in ATTRIBUTION:
        out += ["#"] + comment(wrap(ATTRIBUTION[path]))
    return out


def fixed_text(path, text):
    shebang, _, body = split_header(text)
    while body and not body[0].strip():  # blank lines between the old header and the code
        body.pop(0)
    # A file's line count: its body without the trailing newline's empty last element.
    body_lines = body[:-1] if body and body[-1] == "" else body
    return "\n".join(shebang + wanted_header(path, body_lines) + [""] + body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="exit 1 and list the files without the right header")
    mode.add_argument("--fix", action="store_true", help="add or update the headers")
    args = parser.parse_args()

    wrong = []
    counts = {"spdx": 0, "full": 0, "attribution": 0}
    for path in source_files():
        text = (ROOT / path).read_text()
        expected = fixed_text(path, text)
        counts["full" if "Licensed under the Apache" in expected else "spdx"] += 1
        counts["attribution"] += path in ATTRIBUTION
        if text != expected:
            wrong.append(path)
            if args.fix:
                (ROOT / path).write_text(expected)
    print(f"{sum(counts[k] for k in ('spdx', 'full'))} source files: {counts['spdx']} with the SPDX header, "
          f"{counts['full']} with the full header, {counts['attribution']} with an attribution notice")
    if args.fix:
        print(f"fixed {len(wrong)} files" + "".join(f"\n  {p}" for p in wrong))
    elif wrong:
        print("missing or wrong license header (run: python scripts/license_headers.py --fix):")
        print("\n".join(f"  {p}" for p in wrong))
        sys.exit(1)


if __name__ == "__main__":
    main()
