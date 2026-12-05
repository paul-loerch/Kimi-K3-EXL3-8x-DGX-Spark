# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in diagnostics for the parity bring-up (docs: NOTES.md step 6): layer-wise hidden-state dumps of the running engine.

    K3_DUMP_LAYERS=<dir>       enable (every worker writes below <dir>/r<rank>/; default: rank 0 only, K3_DUMP_ALL_RANKS=1 for all)
    K3_DUMP_TOKENS=<T>         dump only forwards of exactly T tokens in the step (send a prompt of T tokens, T not a power of two so warm-up / graph-capture shapes never match)
    K3_DUMP_STEPS=<n>          stop after n dumped forwards (default 1)

Each dumped decoder layer writes L<idx>-s<step>.pt = {"layer", "tokens", "tensors": [fp32 CPU tensors of the layer output]}. `bench/parity.py layers A B` compares two dump
directories (engine vs reference, or rank 0 vs rank 5: all ranks must be BIT-IDENTICAL, the S1 design requires it). Hooks are skipped while a CUDA graph is captured.
"""
from __future__ import annotations

import logging
import os
import re

import torch

log = logging.getLogger("vllm.k3")


def attach(model) -> int:
    d = os.environ.get("K3_DUMP_LAYERS")
    if not d:
        return 0
    want_t = int(os.environ.get("K3_DUMP_TOKENS", "0")) or None
    max_steps = int(os.environ.get("K3_DUMP_STEPS", "1"))
    try:
        from vllm.distributed import get_tensor_model_parallel_rank
        rank = get_tensor_model_parallel_rank()
    except Exception:                                                              # noqa: BLE001
        rank = 0
    if rank != 0 and os.environ.get("K3_DUMP_ALL_RANKS") != "1":
        return 0
    out = os.path.join(d, f"r{rank}")
    os.makedirs(out, exist_ok=True)
    state = {"step": 0, "armed": False}
    n = 0

    def tensors_of(o):
        if isinstance(o, torch.Tensor):
            return [o]
        if isinstance(o, (tuple, list)):
            return [t for x in o for t in tensors_of(x)]
        return []

    for name, mod in model.named_modules():
        if type(mod).__name__ != "KimiDecoderLayer":
            continue
        m = re.search(r"layers\.(\d+)$", name)
        idx = int(m.group(1)) if m else n

        def hook(_mod, args, output, idx=idx):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return
            ts = tensors_of(output)
            if not ts:
                return
            t_now = ts[0].shape[0]
            if idx == 0:
                state["armed"] = state["step"] < max_steps and (want_t is None or t_now == want_t)
            if not state["armed"]:
                return
            torch.save({"layer": idx, "tokens": t_now, "tensors": [t.detach().float().cpu() for t in ts]}, os.path.join(out, f"L{idx:03d}-s{state['step']}.pt"))
            if idx == state.get("n_layers", 10 ** 9) - 1:
                state["step"] += 1
        mod.register_forward_hook(hook)
        n += 1
    state["n_layers"] = n
    log.info("[k3 debug] layer dumps on: %d decoder layers -> %s (tokens %s, steps %d)", n, out, want_t, max_steps)
    return n
