# SPDX-License-Identifier: AGPL-3.0-or-later
"""B45: Lossless 1-launch Triton bisection draft top-p + sharpening (ported from DSV4.1 Patch-024).

Why:
  vLLM's default speculator samples draft tokens with temperature only, ignoring request `top_p`.
  When serving with `top_p < 1.0` (e.g. 0.95), probability mass placed outside the nucleus is
  guaranteed to be rejected by the target verifier. Truncating the draft distribution to its own
  top-p nucleus (and optionally sharpening by `s`) concentrates draft mass on acceptable tokens.

Lossless guarantee:
  Standard rejection sampling preserves the EXACT target distribution for ANY draft distribution,
  provided the truncated/sharpened logits are BOTH sampled from AND cached into `draft_logits_buf`
  for the rejection sampler. Requests with `top_p >= 1.0` and `s == 1.0`, or greedy (`T == 0`),
  are left completely untouched.

Env flags:
  K3_DSPARK_DRAFT_TOP_P=1          enable top-p truncation on T>0 draft steps (default: 1)
  K3_DSPARK_DRAFT_SHARPEN=s        draft temperature factor in [0.2, 2.0] (default: 1.0)
  K3_DSPARK_DRAFT_TOP_P_ITERS=24   bisection iterations (default: 24 -> full fp32 precision)
"""
from __future__ import annotations

import logging
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_DSPARK_DRAFT_TOP_P"
ENV_SHARPEN = "K3_DSPARK_DRAFT_SHARPEN"
ENV_ITERS = "K3_DSPARK_DRAFT_TOP_P_ITERS"

_INV_S_BY_DEV: dict[torch.device, torch.Tensor] = {}


def _check_s(s: float) -> float:
    if not (0.2 <= s <= 2.0):
        raise ValueError(f"[k3-top-p] {ENV_SHARPEN}={s} outside [0.2, 2.0]")
    return float(s)


def enabled() -> bool:
    v = os.environ.get(ENV, "1").strip().lower()
    return v not in ("0", "false", "off", "no")


def sharpen_factor() -> float:
    raw = os.environ.get(ENV_SHARPEN, "").strip()
    if not raw:
        raw = os.environ.get("VLLM_DSPARK_DRAFT_SHARPEN", "1.0").strip()
    return _check_s(float(raw or "1.0"))


def bisection_iters() -> int:
    return max(8, min(32, int(os.environ.get(ENV_ITERS, "24"))))


def get_inv_s_tensor(device: torch.device, s: float | None = None) -> torch.Tensor:
    """Persistent [1] fp32 GPU tensor holding 1/s (CUDA-graph safe; updated in place)."""
    dev = torch.device(device)
    val = 1.0 / (_check_s(s) if s is not None else sharpen_factor())
    t = _INV_S_BY_DEV.get(dev)
    if t is None:
        t = torch.full((1,), val, dtype=torch.float32, device=dev)
        _INV_S_BY_DEV[dev] = t
    elif s is not None:
        t.fill_(val)
    return t


if triton is not None:

    @triton.jit
    def _draft_top_p_compact_kernel(
        cand_logits_ptr,  # [B, K] bf16/fp16/fp32, modified in place
        stride_l,
        idx_ptr,          # [B] int64 request slot (-1 = padded row, skipped)
        temp_ptr,         # [max_num_reqs] fp32
        top_p_ptr,        # [max_num_reqs] fp32
        inv_s_ptr,        # [1] fp32
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        ITERS: tl.constexpr,
        HAS_TOP_P: tl.constexpr,
        SHARPEN: tl.constexpr,
    ):
        """1-launch zero-sort bisection top-p directly on compact [B, K] candidate logits."""
        row = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_ptr + row).to(tl.int64)
        if req < 0:
            return
        t = tl.load(temp_ptr + req).to(tl.float32)
        if t <= 1e-5:
            return
        p = 1.0
        if HAS_TOP_P:
            p = tl.load(top_p_ptr + req).to(tl.float32)
        inv_s = 1.0
        if SHARPEN:
            inv_s = tl.load(inv_s_ptr).to(tl.float32)
        if (p >= 1.0) & (inv_s == 1.0):
            return

        offs = tl.arange(0, BLOCK)
        mask = offs < K
        ptrs = cand_logits_ptr + row * stride_l + offs
        v_raw = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32)
        v = v_raw * inv_s
        z = v / t
        m = tl.max(z, 0)
        if m == float("-inf"):
            return
        e = tl.where(mask & (z > float("-inf")), tl.exp(z - m), 0.0)
        denom = tl.sum(e, 0)
        if denom <= 0.0:
            return
        prob = e / denom

        lo = 0.0
        if p < 1.0:
            hi = tl.max(prob, 0)
            for _ in range(ITERS):
                mid = (lo + hi) * 0.5
                mass = tl.sum(tl.where(prob >= mid, prob, 0.0), 0)
                keep_mid = mass >= p
                lo = tl.where(keep_mid, mid, lo)
                hi = tl.where(keep_mid, hi, mid)

        drop = mask & (prob < lo)
        out = tl.where(drop, float("-inf"), v)
        if SHARPEN:
            tl.store(ptrs, out.to(cand_logits_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(ptrs, out.to(cand_logits_ptr.dtype.element_ty), mask=drop)

    @triton.jit
    def _draft_top_p_scattered_kernel(
        logits_ptr,       # [B, V] bf16/fp16/fp32, modified in place at cand indices
        stride_l,
        cand_ptr,         # [B, K] int64 candidate token ids
        stride_c,
        idx_ptr,          # [B] int64 request slot (-1 = padded)
        temp_ptr,         # [max_num_reqs] fp32
        top_p_ptr,        # [max_num_reqs] fp32
        inv_s_ptr,        # [1] fp32
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        ITERS: tl.constexpr,
        HAS_TOP_P: tl.constexpr,
        SHARPEN: tl.constexpr,
    ):
        """1-launch Patch-024 Triton bisection top-p directly on scattered [B, V] logits."""
        row = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_ptr + row).to(tl.int64)
        if req < 0:
            return
        t = tl.load(temp_ptr + req).to(tl.float32)
        if t <= 1e-5:
            return
        p = 1.0
        if HAS_TOP_P:
            p = tl.load(top_p_ptr + req).to(tl.float32)
        inv_s = 1.0
        if SHARPEN:
            inv_s = tl.load(inv_s_ptr).to(tl.float32)
        if (p >= 1.0) & (inv_s == 1.0):
            return

        offs = tl.arange(0, BLOCK)
        mask = offs < K
        c = tl.load(cand_ptr + row * stride_c + offs, mask=mask, other=0).to(tl.int64)
        ptrs = logits_ptr + row * stride_l + c
        v = tl.load(ptrs, mask=mask, other=float("-inf")).to(tl.float32) * inv_s
        z = v / t
        m = tl.max(z, 0)
        if m == float("-inf"):
            return
        e = tl.where(mask & (z > float("-inf")), tl.exp(z - m), 0.0)
        denom = tl.sum(e, 0)
        if denom <= 0.0:
            return
        prob = e / denom

        lo = 0.0
        if p < 1.0:
            hi = tl.max(prob, 0)
            for _ in range(ITERS):
                mid = (lo + hi) * 0.5
                mass = tl.sum(tl.where(prob >= mid, prob, 0.0), 0)
                keep_mid = mass >= p
                lo = tl.where(keep_mid, mid, lo)
                hi = tl.where(keep_mid, hi, mid)

        drop = mask & (prob < lo)
        out = tl.where(drop, float("-inf"), v)
        if SHARPEN:
            tl.store(ptrs, out.to(logits_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(ptrs, out.to(logits_ptr.dtype.element_ty), mask=drop)


def apply_draft_top_p_compact(
    cand_logits: torch.Tensor,
    idx_map: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor | None,
    inv_s: torch.Tensor | None = None,
    *,
    iters: int | None = None,
    enable_top_p: bool = True,
    enable_sharpen: bool = False,
) -> torch.Tensor:
    """In-place 1-launch top-p (+ optional sharpening) on compact [B, K] candidate logits.

    CUDA-graph safe: reads `temperature[idx_map[row]]`, `top_p[idx_map[row]]`, and `inv_s[0]` on GPU.
    """
    if triton is None:
        raise RuntimeError("top_p_triton requires Triton on CUDA")
    squeeze = cand_logits.dim() == 1
    if squeeze:
        cand_logits = cand_logits.unsqueeze(0)
    rows, k = cand_logits.shape
    if rows == 0 or k == 0 or (not enable_top_p and not enable_sharpen):
        return cand_logits.squeeze(0) if squeeze else cand_logits
    assert cand_logits.stride(1) == 1
    has_top_p = bool(enable_top_p and top_p is not None)
    if not has_top_p and not enable_sharpen:
        return cand_logits.squeeze(0) if squeeze else cand_logits
    inv_s_buf = inv_s if inv_s is not None else get_inv_s_tensor(cand_logits.device)
    _draft_top_p_compact_kernel[(rows,)](
        cand_logits,
        cand_logits.stride(0),
        idx_map,
        temperature,
        top_p if top_p is not None else temperature,
        inv_s_buf,
        K=k,
        BLOCK=triton.next_power_of_2(k),
        ITERS=iters if iters is not None else bisection_iters(),
        HAS_TOP_P=has_top_p,
        SHARPEN=bool(enable_sharpen),
        num_warps=4,
    )
    return cand_logits.squeeze(0) if squeeze else cand_logits


def apply_draft_top_p_scattered(
    logits: torch.Tensor,
    cand_ids: torch.Tensor,
    idx_map: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor | None,
    inv_s: torch.Tensor | None = None,
    *,
    iters: int | None = None,
    enable_top_p: bool = True,
    enable_sharpen: bool = False,
) -> torch.Tensor:
    """In-place 1-launch Patch-024 top-p (+ optional sharpening) on scattered [B, V] logits."""
    if triton is None:
        raise RuntimeError("top_p_triton requires Triton on CUDA")
    rows, k = cand_ids.shape
    if rows == 0 or k == 0 or (not enable_top_p and not enable_sharpen):
        return logits
    assert logits.stride(1) == 1 and cand_ids.stride(1) == 1
    has_top_p = bool(enable_top_p and top_p is not None)
    if not has_top_p and not enable_sharpen:
        return logits
    inv_s_buf = inv_s if inv_s is not None else get_inv_s_tensor(logits.device)
    _draft_top_p_scattered_kernel[(rows,)](
        logits,
        logits.stride(0),
        cand_ids,
        cand_ids.stride(0),
        idx_map,
        temperature,
        top_p if top_p is not None else temperature,
        inv_s_buf,
        K=k,
        BLOCK=triton.next_power_of_2(k),
        ITERS=iters if iters is not None else bisection_iters(),
        HAS_TOP_P=has_top_p,
        SHARPEN=bool(enable_sharpen),
        num_warps=4,
    )
    return logits


def reference_top_p_compact(
    cand_logits: torch.Tensor,
    temperature: float,
    top_p: float,
    sharpen: float = 1.0,
) -> torch.Tensor:
    """Exact PyTorch sort-based reference for unit tests (ties at boundary kept, matching Patch-024)."""
    out = cand_logits.clone()
    if temperature <= 1e-5 or (top_p >= 1.0 and sharpen == 1.0):
        return out
    v = cand_logits.float() / float(sharpen)
    z = v / float(temperature)
    probs = torch.softmax(z, dim=-1)
    if top_p < 1.0:
        sorted_probs, _ = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        # Smallest prefix reaching top_p; threshold tau is the last kept probability (ties at tau kept)
        reached = cumsum >= top_p
        first_idx = torch.where(
            reached.any(dim=-1),
            reached.float().argmax(dim=-1),
            torch.full((probs.shape[0],), probs.shape[-1] - 1, dtype=torch.long, device=probs.device),
        )
        tau = sorted_probs.gather(-1, first_idx.unsqueeze(-1))
        drop = probs < tau
        v = v.masked_fill(drop, float("-inf"))
    return v.to(cand_logits.dtype)
