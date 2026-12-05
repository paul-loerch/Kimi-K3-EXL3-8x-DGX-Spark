# SPDX-License-Identifier: AGPL-3.0-or-later
"""K3_FWD_TIMES=<n>: per-rank wall-clock of the first n full-model forwards of a boot, per MoE block (diagnostic, OFF by default; 2026-11-21).

Why: the first boot of the global-map pack died in the first full-model forward after loading. Six ranks stood in the all-gather at the end of a
MoE block and gave up waiting for rank 2 (the RoCE collectives wait a spin count, a few tenths of a second by default); ranks 2 and 6 arrived
late. Nothing in the logs says how late a rank is in those forwards, or where in the block the time goes.

What is recorded, per MoE block of an instrumented forward (seven wall-clock points, each taken after a device synchronize, so a point is the
moment this rank's GPU has finished everything before it):

    0 entry   1 before AR#2   2 after AR#2   3 before AR#3   4 after AR#3   5 before AG#4   6 after AG#4

    0 -> 1  router slice + latent down projection          2 -> 3  top-k, routed experts, shared experts          4 -> 5  norm, up projection, add
    1 -> 2, 3 -> 4, 5 -> 6   the three collectives: on the rank that arrives LAST the wait is about zero, on the others it is the time they
                              stood waiting for it. So "who trails, and by how much" is read from the waits of the eight ranks and needs no
                              synchronized clocks.
    (6 of block i) -> (0 of block i + 1)   the attention of the next layer, its collective included

One log line per forward and worker: `[k3 fwdtime] {"f": k, "T": rows, "t0": epoch seconds, "layers": [...], "us": [[7 offsets in us], ...]}`.
A forward begins when the first MoE block seen in this process is entered again; forward k is written when forward k + 1 begins, and after
n forwards the hook is dead (one module-level boolean test per block call; decode steps replay CUDA graphs and never run this code).
The FIRST forward is also written block by block, at point 5 (before the all-gather post), because that is the forward that died and a dead
worker writes no summary: `[k3 fwdtime] {"f": 0, "L": layer, "t0": ..., "us": [points 0..5], "prev6": point 6 of the block before}`.
Nothing is recorded inside a CUDA graph capture (no synchronize there). The synchronizes change the instrumented forwards themselves: the
host no longer runs ahead of the GPU in them. They do not touch any later forward.
"""
from __future__ import annotations

import json
import logging
import os
import time

import torch

log = logging.getLogger("vllm.k3")

ENV = "K3_FWD_TIMES"
N = int(os.environ.get(ENV, "0") or 0)
ON = N > 0                                   # read by moe.py before every call; False for good after N forwards
_s = {"fwd": -1, "first": None, "t0": 0.0, "T": 0, "layers": [], "us": [], "cur": None}


def _flush() -> None:
    global ON
    if _s["fwd"] >= 0 and _s["us"]:
        log.info("[k3 fwdtime] %s", json.dumps({"f": _s["fwd"], "T": _s["T"], "t0": round(_s["t0"], 6), "layers": _s["layers"], "us": _s["us"]},
                                               separators=(",", ":")))
    if _s["fwd"] + 1 >= N:
        ON = False


def mark(layer_idx: int, point: int, t: torch.Tensor) -> None:
    """point 0..6 of the MoE block of layer `layer_idx` (see the module text); `t` only names the device and the row count"""
    global ON
    if not ON:
        return
    if t.is_cuda:
        if torch.cuda.is_current_stream_capturing():
            return
        torch.cuda.synchronize(t.device)
    now = time.time()
    if point == 0:
        if _s["first"] is None:
            _s["first"] = layer_idx
            log.info("[k3 fwdtime] on (%s=%d): seven wall-clock points per MoE block for the first %d full-model forwards of this worker", ENV, N, N)
        if layer_idx == _s["first"]:
            _flush()                             # the forward before this one is complete
            if not ON:
                return
            _s.update(fwd=_s["fwd"] + 1, t0=now, T=int(t.shape[0]), layers=[], us=[])
        _s["cur"] = [0] * 7
        _s["layers"].append(int(layer_idx))
        _s["us"].append(_s["cur"])
    cur = _s["cur"]
    if cur is not None:
        cur[point] = int(round((now - _s["t0"]) * 1e6))
        if point == 5 and _s["fwd"] == 0:        # first forward: one line per block before its all-gather (see the module text)
            us = _s["us"]
            log.info("[k3 fwdtime] %s", json.dumps({"f": 0, "L": int(layer_idx), "t0": round(_s["t0"], 6), "us": cur[:6],
                                                    "prev6": us[-2][6] if len(us) > 1 else None}, separators=(",", ":")))

