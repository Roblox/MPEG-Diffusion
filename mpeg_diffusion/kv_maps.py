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

"""Per-block K/V resolution maps for mixed-resolution Wan attention.

Each block owns maps, separately for K and V:

  - down: the 4 HR children of a block (TL, TR, BL, BR) -> 1 LR token, for LR queries
  - up:   1 LR token -> its 4 HR children, for HR queries

Each map is ``linear`` (full, no bias; 1.3B) or ``average_delta`` (``AverageDelta``: the exact
2x2 average (down) / copy (up) plus a rank-``rank`` delta; 14B).

K is mapped after ``norm_k`` and before RoPE; V is mapped as projected. Full-linear
weights come from ``kv_map/fit_one_map.py`` (``linear_weights.pt`` format: each
``W`` maps concatenated inputs to outputs as ``y = x @ W``, so ``nn.Linear`` holds
``W.T``). An ``average_delta`` fit (``fit_rank_map.py``) uses the same files with each ``W`` replaced by
``{"a": [n_in, rank], "b": [rank, n_out]}``. Without a fit, the maps are exact 2x2 average (down) and copy (up).
"""

from pathlib import Path

import torch
import torch.nn as nn

DOWN_WEIGHTS = "linear_weights.pt"            # 480 -> 240, W: [4C, C]
UP_WEIGHTS = "linear_240_to_480_weights.pt"   # 240 -> 480, W: [C, 4C]
NEIGHBOR_ORDER = ("top_left", "top_right", "bottom_left", "bottom_right")


class AverageDelta(nn.Module):
    """``y = base(x) + (x @ a) @ b``: base is the 2x2 average (``down``, [.., 4C] -> [.., C]) or the
    copy to 4 children (``up``, [.., C] -> [.., 4C]); ``b = 0`` gives the exact average/copy."""

    def __init__(self, dim: int, rank: int, kind: str):
        super().__init__()
        assert kind in ("down", "up"), kind
        n_in, n_out = (4 * dim, dim) if kind == "down" else (dim, 4 * dim)
        self.dim, self.kind = dim, kind
        self.a = nn.Parameter(torch.empty(n_in, rank))
        self.b = nn.Parameter(torch.empty(rank, n_out))

    def forward(self, x):
        base = x.unflatten(-1, (4, self.dim)).mean(-2) if self.kind == "down" else torch.cat([x] * 4, dim=-1)
        return base + (x @ self.a) @ self.b


class KVMaps(nn.Module):
    def __init__(self, dim: int, map_type: str = "linear", rank: int | None = None):
        super().__init__()
        assert map_type in ("linear", "average_delta"), map_type
        assert (map_type == "average_delta") == (rank is not None), "rank goes with average_delta only"
        self.dim, self.map_type = dim, map_type
        if map_type == "linear":
            self.down_k = nn.Linear(4 * dim, dim, bias=False)
            self.down_v = nn.Linear(4 * dim, dim, bias=False)
            self.up_k = nn.Linear(dim, 4 * dim, bias=False)
            self.up_v = nn.Linear(dim, 4 * dim, bias=False)
        else:
            self.down_k = AverageDelta(dim, rank, "down")
            self.down_v = AverageDelta(dim, rank, "down")
            self.up_k = AverageDelta(dim, rank, "up")
            self.up_v = AverageDelta(dim, rank, "up")
        self.reset_to_average_copy()

    @torch.no_grad()
    def reset_to_average_copy(self):
        if isinstance(self.down_k, AverageDelta):
            for delta in (self.down_k, self.down_v, self.up_k, self.up_v):
                nn.init.normal_(delta.a, std=delta.a.shape[0] ** -0.5)
                delta.b.zero_()
            return
        eye = torch.eye(self.dim, device=self.down_k.weight.device, dtype=self.down_k.weight.dtype)
        for down in (self.down_k, self.down_v):
            down.weight.copy_(eye.repeat(1, 4) / 4)
        for up in (self.up_k, self.up_v):
            up.weight.copy_(eye.repeat(4, 1))

    @staticmethod
    def _linear(linear, x):
        # Map arithmetic runs in the map's own dtype (fp32 maps with bf16 activations).
        return linear(x.to(next(linear.parameters()).dtype)).to(x.dtype)

    def down(self, x4, kind):
        """[B, N, 4, C] children in TL, TR, BL, BR order -> [B, N, C]."""
        return self._linear(self.down_k if kind == "key" else self.down_v, x4.flatten(2))

    def up(self, x, kind):
        """[B, N, C] -> [B, N, 4, C] children in TL, TR, BL, BR order."""
        return self._linear(self.up_k if kind == "key" else self.up_v, x).unflatten(-1, (4, self.dim))

    def views(self, k, v, hr_index, lr_index):
        """Pre-RoPE key/value views of a packed mixed-resolution sequence.

        ``hr_index`` must list HR tokens block-major (the 4 children of each block
        consecutive, TL, TR, BL, BR). Returns ``(k_hr_view, v_hr_view, k_lr_view,
        v_lr_view)``: the HR view is [HR tokens, Up(LR tokens)] and the LR view is
        [LR tokens, Down(HR blocks)].
        """
        k_hr, v_hr = k.index_select(1, hr_index), v.index_select(1, hr_index)
        k_lr, v_lr = k.index_select(1, lr_index), v.index_select(1, lr_index)
        k_hr_view = torch.cat([k_hr, self.up(k_lr, "key").flatten(1, 2)], dim=1)
        v_hr_view = torch.cat([v_hr, self.up(v_lr, "value").flatten(1, 2)], dim=1)
        k_lr_view = torch.cat([k_lr, self.down(k_hr.unflatten(1, (-1, 4)), "key")], dim=1)
        v_lr_view = torch.cat([v_lr, self.down(v_hr.unflatten(1, (-1, 4)), "value")], dim=1)
        return k_hr_view, v_hr_view, k_lr_view, v_lr_view


def _load_fit(path, source_res, target_res, dim, num_blocks):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert payload.get("map_type") is None, f"{path}: a {payload['map_type']} fit, which this release does not support"
    assert not payload["per_head"], f"{path}: expected full-channel weights"
    assert (payload["source_res"], payload["target_res"]) == (source_res, target_res), (
        f"{path}: expected {source_res}->{target_res}, got {payload['source_res']}->{payload['target_res']}"
    )
    assert payload["heads"] * payload["head_dim"] == dim, f"{path}: channel count differs from {dim}"
    assert tuple(payload["neighbor_order"]) == NEIGHBOR_ORDER, f"{path}: unexpected neighbor order"
    expected = {(kind, block) for kind in ("key", "value") for block in range(num_blocks)}
    assert set(payload["weights"]) == expected, f"{path}: weights do not cover {num_blocks} blocks"
    return payload["weights"]


@torch.no_grad()
def load_fitted_kv_maps(kv_maps, fit_dir):
    """Copy fitted weights into each block's ``KVMaps``: a full ``W`` (``y = x @ W``) into
    ``nn.Linear`` as ``W.T``, a dict (``a``, ``b``) into ``AverageDelta`` as is."""
    fit_dir = Path(fit_dir)
    dim, num_blocks, map_type = kv_maps[0].dim, len(kv_maps), kv_maps[0].map_type
    fits = {"down": _load_fit(fit_dir / DOWN_WEIGHTS, 480, 240, dim, num_blocks),
            "up": _load_fit(fit_dir / UP_WEIGHTS, 240, 480, dim, num_blocks)}
    for block, maps in enumerate(kv_maps):
        for kind, suffix in (("key", "k"), ("value", "v")):
            for direction, fit in fits.items():
                target, w = getattr(maps, f"{direction}_{suffix}"), fit[(kind, block)]
                if isinstance(target, nn.Linear):
                    assert not isinstance(w, dict), f"{fit_dir}: average_delta fit; use kv_map_type average_delta"
                    target.weight.copy_(w.T)
                    continue
                # copy_ broadcasts, so a wrong rank must be caught here
                params = dict(target.named_parameters())
                expected = {name: tuple(p.shape) for name, p in params.items()}
                assert isinstance(w, dict) and {name: tuple(v.shape) for name, v in w.items()} == expected, (
                    f"{fit_dir}: expected {map_type} {expected}")
                for name, p in params.items():
                    p.copy_(w[name])
