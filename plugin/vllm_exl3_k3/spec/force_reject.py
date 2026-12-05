# SPDX-License-Identifier: AGPL-3.0-or-later
"""TEST hook for the GPU correctness gates (B22 section (f)): corrupt one draft position per step so that a rejection is forced there."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.k3.spec")
ENV = "K3_SPEC_FORCE_REJECT"
_installed = False
_orig = None
_step = 0


def mode(k: int):
    v = os.environ.get(ENV, "").strip().lower()
    if v == "":
        return None
    if v == "cycle":
        return "cycle"
    if v.isdigit() and int(v) < k:
        return int(v)
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 0..{k - 1} or 'cycle'")


def position(m, step: int, k: int):
    if m is None:
        return None
    if m == "cycle":
        j = step % (k + 1)
        return j if j < k else None
    return m


def xor_mask() -> int:
    raw = os.environ.get(ENV + "_XOR", "1").strip()
    if raw not in ("1", "2", "3"):
        raise RuntimeError(f"{ENV}_XOR={raw!r}: allowed values are 1, 2, 3")
    return int(raw)


def corrupt_(drafts, j: int, mask: int = 1):
    drafts[:, j] = drafts[:, j] ^ mask
    return drafts


def install(k: int) -> bool:
    global _installed, _orig
    m = mode(k)
    if m is None:
        return False
    mask = xor_mask()
    if _installed:
        return True
    from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator
    _orig = NgramGPUSpeculator.propose

    def propose(self, *a, **kw):
        global _step
        drafts = _orig(self, *a, **kw)
        if kw.get("dummy_run"):
            return drafts
        j = position(m, _step, self.num_speculative_steps)
        _step += 1
        if j is not None and drafts.shape[0]:
            corrupt_(drafts, j, mask)
        return drafts

    NgramGPUSpeculator.propose = propose
    _installed = True
    log.warning("[k3-spec] TEST MODE %s=%s: one draft position per step is corrupted on purpose (never serve with this)", ENV, m)
    return True
