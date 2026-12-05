# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pre-tune every EXL3 launch configuration the CUDA graphs will contain, eagerly, before capture.

The tiled EXL3 kernel and the coop MoE kernel tune/opt in on first sight of a launch hash and synchronize the stream, which would deadlock inside a
CUDA-graph capture. vLLM's own warm-up runs the whole forward eagerly before each capture, which already covers it; this pass makes it explicit,
cheap (a few seconds) and independent of which batch sizes vLLM happens to warm up first.
"""
from __future__ import annotations

import logging
import time

import torch

from . import exl3_ops as ops

log = logging.getLogger("vllm.k3")

ROW_BUCKETS = (1, 2, 4, 8, 16)


def pretune_ids(m, rows: int) -> torch.Tensor:
    """Expert ids [rows, topk] int32 of a pre-tuning step of a MIXED layer: the first slots go to the first expert of every width group (so a
    group of ONE expert also gets a slot at one row; the 2026-11-09 code spread the ids evenly and missed every group smaller than E / topk
    experts), the rest are spread over all experts; a row never names an expert twice."""
    out = torch.empty((rows, m.topk), dtype=torch.int32)
    firsts = [g.lo for g in m.groups][:m.topk]
    step = max(1, m.E // m.topk) + 1
    for r in range(rows):
        row = list(firsts)
        e = (r * 131) % m.E
        while len(row) < m.topk:
            if e not in row:
                row.append(e)
                e = (e + step) % m.E
            else:
                e = (e + 1) % m.E
        out[r] = torch.tensor(row, dtype=torch.int32)
    return out


def pretune_model(model: torch.nn.Module) -> None:
    from .linear import Exl3Matrix
    from .moe import Exl3LatentExperts, Exl3Slice
    t0 = time.time()
    dev = next(model.parameters()).device
    seen: set = set()
    n = 0

    def tune_matrix(mat: Exl3Matrix):
        nonlocal n
        key = (mat.in_f, mat.out_f, mat.words)
        if key in seen:
            return
        seen.add(key)
        for rows in ROW_BUCKETS:
            x = (torch.randn((rows, mat.in_f), device=dev) * 0.05).to(torch.float16)
            for odt in (torch.float16, torch.float32):
                mat.forward(x, odt)
                n += 1

    experts_seen: set = set()
    for m in model.modules():
        if hasattr(m, "_k3_segs"):
            for seg in m._k3_segs:
                if seg.kind == "exl3":
                    tune_matrix(seg.mat)
        elif isinstance(m, Exl3Slice):
            tune_matrix(m.mat)
        elif isinstance(m, Exl3LatentExperts):
            # uniform layer: the release candidate's key (one pass per distinct width). Mixed layer (B33): one pass per SET of widths, not per
            # layer -- a global width map has different group sizes in every layer, and the kernels' launch configuration depends on a group's
            # width, not on how many experts it holds
            key = tuple(sorted({(g.gw, g.dw) for g in m.groups})) if m.grouped else (m.gu_words, m.d_words)
            if key in experts_seen:
                continue
            experts_seen.add(key)
            for rows in range(1, ops.COOP_ROWS_MAX + 1):
                z = (torch.randn((rows, m.H), device=dev) * 0.05).to(torch.float16)
                ids = pretune_ids(m, rows).to(dev) if m.grouped else (torch.arange(rows * m.topk, device=dev).reshape(rows, m.topk) * 7 % m.E).to(torch.int32)
                w = torch.full((rows, m.topk), 1.0 / m.topk, device=dev)
                m(z, ids, w)                               # a mixed layer: one launch per group (K3_GMAP_ONELAUNCH=1: one for all groups)
                n += len(m.groups) if m.grouped and not ops.ONELAUNCH else 1
    torch.cuda.synchronize()
    if ops.ONELAUNCH:
        mixed = sum(1 for m in model.modules() if isinstance(m, Exl3LatentExperts) and m.grouped)
        log.info("[k3 onelaunch] K3_GMAP_ONELAUNCH=1: %d mixed layers run ONE expert launch per decode step (prefill: per width group)", mixed)
    log.info("[k3 pretune] %d launches over %d EXL3 shapes and %d expert configs in %.1f s", n, len(seen), len(experts_seen), time.time() - t0)
