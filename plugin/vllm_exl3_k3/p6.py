# SPDX-License-Identifier: AGPL-3.0-or-later
"""B42 (P6-0): exact multi-row (M > 1) fusion unlock for speculative verify & short-batch decode.

Two independent opt-in switches (both 0 = off by default; leaves fuse.py and fuse2.py untouched):
  K3_P6_BF16IN_M=1   Pass contiguous bf16 activations [M, K] (1 <= M <= 144) directly to EXL3 dense kernels
                     (requires exllamav3_ext built with kernel/p6-moe-verify.patch: linear.cpp:43 kHalf A_had).
                     Fail-closed if the loaded extension lacks exl3_moe_coop_fast_version >= 1.
  K3_P6_MMOUT_M=1    Compute BF16 merged-projection segments via torch.mm(..., out=y[:, off:off+rows]) for
                     1 <= M <= 16 (aligned off % 8 == 0, y.shape[1] % 8 == 0).
"""
from __future__ import annotations

import os

import torch

from . import fuse

BF16IN_MAX_M = 144  # LinearEXL3 AUTO_RECONSTRUCT_THRESHOLD (above this reconstruct_hgemm expects fp16)
MMOUT_MAX_M = 16


def _flag(name: str) -> int:
    v = os.environ.get(name, "0").strip() or "0"
    if v not in ("0", "1"):
        raise RuntimeError(f"{name}={v!r}: allowed values are 0, 1")
    return int(v)


BF16IN_M = _flag("K3_P6_BF16IN_M")
MMOUT_M = _flag("K3_P6_MMOUT_M")
stats = {"bf16_in_m": 0, "mm_into_m": 0}
_bf16_m_ok: bool | None = None


def set_flags(bf16in_m: int | None = None, mmout_m: int | None = None) -> dict:
    global BF16IN_M, MMOUT_M
    prev = {"bf16in_m": BF16IN_M, "mmout_m": MMOUT_M}
    if bf16in_m is not None:
        assert bf16in_m in (0, 1), bf16in_m
        BF16IN_M = int(bf16in_m)
    if mmout_m is not None:
        assert mmout_m in (0, 1), mmout_m
        MMOUT_M = int(mmout_m)
    return prev


def bf16_in_m_ready() -> bool:
    global _bf16_m_ok
    if _bf16_m_ok is None:
        from . import exl3_ops as ops
        if not ops.has_bf16_in() or not ops.has_moe_fast():
            raise RuntimeError(
                "K3_P6_BF16IN_M=1 requires exllamav3_ext built with fuse-bf16in.patch + p6-moe-verify.patch "
                "(exl3_gemm_bf16_in == 1 and exl3_moe_coop_fast_version >= 1); mount exl3-fuse2 or unset K3_P6_BF16IN_M"
            )
        _bf16_m_ok = True
    return True


def pass_bf16(x2: torch.Tensor) -> bool:
    """True when x2 can go straight to EXL3 dense kernel as bf16 (M==1 via K3_FUSE_BF16IN, or 1<=M<=144 via K3_P6_BF16IN_M)."""
    if fuse.BF16IN and fuse.pass_bf16(x2):
        return True
    if not BF16IN_M or x2.dtype != torch.bfloat16 or not x2.is_contiguous() or x2.shape[-1] == 0:
        return False
    rows = x2.numel() // x2.shape[-1]
    if not (1 <= rows <= BF16IN_MAX_M):
        return False
    if bf16_in_m_ready():
        stats["bf16_in_m"] += 1
        return True
    return False


def mm_into_ok(x2: torch.Tensor, w: torch.Tensor, y: torch.Tensor, off: int, rows: int) -> bool:
    """True when torch.mm(x2, w.t(), out=y[:, off:off+rows]) is eligible for 1 <= M <= MMOUT_MAX_M."""
    if not MMOUT_M:
        return False
    ok = (
        x2.dim() == 2 and 1 <= x2.shape[0] <= MMOUT_MAX_M and y.shape[0] == x2.shape[0]
        and x2.dtype == w.dtype == y.dtype == torch.bfloat16
        and x2.is_contiguous() and w.is_contiguous() and y.is_contiguous()
        and w.shape[0] == rows and off % 8 == 0 and y.shape[1] % 8 == 0 and off + rows <= y.shape[1]
    )
    if ok:
        stats["mm_into_m"] += 1
    return ok
