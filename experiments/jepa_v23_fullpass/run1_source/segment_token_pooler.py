"""segment_token_pooler_v1 (local_features_research_20261129/report.md section 7, design P).

One learned query per report segment cross-attends jointly to the tokens of ALL of that segment's crops and to the
tokens of every full view, in RADAR's masked cross-attention blocks (EchoJEPA src/models/radar/structure_pooler.py,
StructureBlock, reused unchanged). The additive attention bias is per query (segment):
  - own crop tokens:   crop_w[s] * log(crop mask fraction + 1e-3)
  - view tokens:       view_w[s] * log(segment mask fraction of the token + 1e-3)
  - other segments' crops: -inf (a crop is cut for one segment and is read only by it).
SDPA adds a float attn_mask to the logits, so StructureBlock takes the [B, S, N] float bias in place of its bool mask.

Keys carry: a fixed 3D sin-cos position in their own grid; an instance-type embedding (crop / view); the crop rank
(0..7, 8 = view); the run side (left / right / unknown); and a projection of the crop geometry and mask confidence
(box centre y, x and side relative to the native frame, log1p(mask pixels) / 10; views get the constant (.5, .5, 1, 0)).

The output (one d-vector per segment) is ADDED to the existing pooled segment feature through a per-segment gate that
starts at exactly 0 (integrated_model._pool_study), so a model with the pooler starts at the warm start's outputs.
C0 (matched control) freezes the gate and the pooler; P trains both.
"""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

PATCH, N_FRAMES = 16, 16


def _structure_block():
    try:
        from src.models.radar.structure_pooler import StructureBlock
    except ImportError:  # outside a launch snapshot (PYTHONPATH has source/echojepa there)
        sys.path.append("/volume/EchoJEPA")
        from src.models.radar.structure_pooler import StructureBlock
    return StructureBlock


def _sincos(dim, grid, depth):
    try:
        from src.models.utils.pos_embs import get_3d_sincos_pos_embed
    except ImportError:
        sys.path.append("/volume/EchoJEPA")
        from src.models.utils.pos_embs import get_3d_sincos_pos_embed
    return torch.from_numpy(get_3d_sincos_pos_embed(dim, grid, depth)).float()


class SegmentTokenPooler(nn.Module):
    def __init__(self, dim: int, num_groups: int, depth: int = 2, num_heads: int = 16, max_rank: int = 8,
                 checkpointing: bool = True):
        super().__init__()
        Block = _structure_block()
        self.dim, self.num_groups, self.max_rank, self.checkpointing = dim, num_groups, max_rank, checkpointing
        self.queries = nn.Parameter(torch.zeros(num_groups, dim))
        self.type_emb = nn.Parameter(torch.zeros(2, dim))  # 0 crop, 1 view
        self.rank_emb = nn.Parameter(torch.zeros(max_rank + 1, dim))  # last row = view
        self.side_emb = nn.Parameter(torch.zeros(3, dim))  # 0 left, 1 right, 2 unknown
        self.geom = nn.Linear(4, dim)
        self.crop_w = nn.Parameter(torch.ones(num_groups))
        self.view_w = nn.Parameter(torch.ones(num_groups))
        self.blocks = nn.ModuleList([Block(dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(num_groups))  # exactly 0 at start: the model starts at the warm start
        for p in (self.queries, self.type_emb, self.rank_emb, self.side_emb):
            nn.init.trunc_normal_(p, std=.02)
        nn.init.trunc_normal_(self.geom.weight, std=.02); nn.init.zeros_(self.geom.bias)
        self._pos = {}

    def pos(self, grid, depth, device, dtype):
        key = (grid, depth, str(device))
        if key not in self._pos:
            self._pos[key] = _sincos(self.dim, grid, depth).to(device)
        return self._pos[key].to(dtype)

    def forward(self, tokens, fractions, crop_tokens, crop_fractions, specs, native_hw, sides, segment_classes, groups):
        """tokens [V, Lv, d] pass-1 tokens; fractions [V, Lv, 26] pass-1 mask fractions; crop_tokens [C, Lc, d] or None;
        crop_fractions [C, Lc] (own-segment fraction per crop token) or None; specs: CropSpec list (video, group, boxes,
        mass) in crop order; native_hw: per-view (H, W); sides: [V] long (-1 unknown) or None.
        Returns [num_groups, d] (before the gate) for every segment."""
        V, Lv, d = tokens.shape
        dev, dt = tokens.device, tokens.dtype
        side_idx = (torch.full((V,), 2, dtype=torch.long, device=dev) if sides is None
                    else torch.where(sides.to(dev) < 0, torch.full_like(sides.to(dev), 2), sides.to(dev)))
        gv = int(round((Lv // (N_FRAMES // 2)) ** .5))
        view_keys = (tokens + self.pos(gv, N_FRAMES // 2, dev, dt) + self.type_emb[1].to(dt) + self.rank_emb[-1].to(dt)
                     + self.side_emb[side_idx].to(dt)[:, None]
                     + self.geom(tokens.new_tensor([.5, .5, 1., 0.]).float()).to(dt))
        keys = [view_keys.reshape(V * Lv, d)]
        # per-query bias for view tokens: log segment fraction
        seg_fr = torch.stack([fractions[:, :, segment_classes[g]].sum(-1) for g in groups])  # [S, V, Lv]
        bias = [(self.view_w[:, None, None] * (seg_fr.float() + 1e-3).log()).reshape(len(groups), V * Lv)]
        if specs:
            C, Lc, _ = crop_tokens.shape
            gc = int(round((Lc // (N_FRAMES // 2)) ** .5))
            rank, count = [], {}
            for s in specs:
                rank.append(min(count.get(s.group, 0), self.max_rank - 1)); count[s.group] = count.get(s.group, 0) + 1
            geo = []
            for s in specs:
                h, w = native_hw[s.video]; b = s.boxes.float().mean(0)
                geo.append(torch.stack([(b[0] + b[2] / 2) / h, (b[1] + b[3] / 2) / w, b[2] / min(h, w),
                                        b.new_tensor(float(np.log1p(s.mass)) / 10)]))
            geo = torch.stack(geo).to(dev)
            csides = side_idx[torch.as_tensor([s.video for s in specs], device=dev)]
            ck = (crop_tokens.to(dt) + self.pos(gc, N_FRAMES // 2, dev, dt) + self.type_emb[0].to(dt)
                  + (self.rank_emb[torch.as_tensor(rank, device=dev)] + self.side_emb[csides] + self.geom(geo).float()).to(dt)[:, None])
            keys.append(ck.reshape(C * Lc, d))
            own = torch.as_tensor([s.group for s in specs], device=dev)
            cb = torch.full((len(groups), C, Lc), float("-inf"), device=dev)
            logf = (crop_fractions.float() + 1e-3).log()  # [C, Lc]
            cb[own, torch.arange(C, device=dev)] = self.crop_w[own][:, None] * logf
            bias.append(cb.reshape(len(groups), C * Lc))
        x = torch.cat(keys)[None]  # [1, N, d]
        q = self.queries[None].to(x.dtype)
        b = torch.cat(bias, 1)[None]  # [1, S, N]
        adt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else q.dtype
        b = b.to(adt)
        for blk in self.blocks:
            if self.checkpointing and torch.is_grad_enabled() and (x.requires_grad or q.requires_grad):
                q = torch.utils.checkpoint.checkpoint(blk, q, x, b, use_reentrant=False)
            else:
                q = blk(q, x, b)
        return self.out(self.norm(q[0]))
