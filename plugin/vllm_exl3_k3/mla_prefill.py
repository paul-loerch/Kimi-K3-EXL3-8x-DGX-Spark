# SPDX-License-Identifier: Apache-2.0
"""Opt-in native unpadded QK192/V128 Triton MLA prefill backend for sm_121 (K3_MLA_PREFILL=k3; default off).

Eliminates FA2's sm_121 V-padding (`requires_v_padding=True`) and, together with mem1m.py,
eliminates `fused_mla_kv_concat` on all 1M cached-context slabs by reading `(kv_nope, k_pe)`
directly with a head-major L2-resident grid `(cdiv(max_q, BLOCK_M), H, B)`.

When K3_MLA_PREFILL is unset / 0 / off / stock: register_all() does nothing, nothing is imported
or overridden, and stock FLASH_ATTN prefill runs unchanged.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch

log = logging.getLogger("vllm.k3.mla_prefill")

try:  # host switches and fp32 reference must import on CPU machines without Triton
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

ENV = "K3_MLA_PREFILL"
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
D_NOPE = 128
D_ROPE = 64
D_QK = D_NOPE + D_ROPE
D_V = 128

_installed = False
_stats = {"split_kv": 0, "kv_causal": 0, "kv_ctx": 0, "fallback": 0}


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def mode() -> str:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off", "stock"):
        return "stock"
    if v == "k3":
        return "k3"
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 'k3' or unset / 'stock'")


def enabled() -> bool:
    return _installed and mode() == "k3"


@dataclass(frozen=True)
class PrefillConfig:
    block_m: int = 128
    block_n: int = 32
    num_warps: int = 8
    num_stages: int = 3
    grid_m_first: bool = True


DEFAULT_CONTEXT_CFG = PrefillConfig(block_m=128, block_n=32, num_warps=8, num_stages=3, grid_m_first=True)
DEFAULT_CAUSAL_CFG = PrefillConfig(block_m=64, block_n=32, num_warps=4, num_stages=2, grid_m_first=True)


def config_from_env(causal: bool) -> PrefillConfig:
    d = DEFAULT_CAUSAL_CFG if causal else DEFAULT_CONTEXT_CFG
    bm = int(os.environ.get("K3_MLA_PREFILL_BM", str(d.block_m)))
    bn = int(os.environ.get("K3_MLA_PREFILL_BN", str(d.block_n)))
    warps = int(os.environ.get("K3_MLA_PREFILL_WARPS", str(d.num_warps)))
    stages = int(os.environ.get("K3_MLA_PREFILL_STAGES", str(d.num_stages)))
    m_first = os.environ.get("K3_MLA_PREFILL_M_FIRST", "1" if d.grid_m_first else "0") != "0"
    return PrefillConfig(block_m=bm, block_n=bn, num_warps=warps, num_stages=stages, grid_m_first=m_first)


if triton is not None:

    @triton.jit
    def _k3_mla_prefill_fwd_kernel(
        Q,
        K_NOPE,
        K_PE,
        V,
        CU_Q,
        CU_K,
        O,
        LSE,
        stride_qt,
        stride_qh,
        stride_knt,
        stride_knh,
        stride_kpt,
        stride_kph,
        stride_vt,
        stride_vh,
        stride_ot,
        stride_oh,
        stride_lse_h,
        stride_lse_t,
        sm_scale_log2,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D_N: tl.constexpr,
        D_R: tl.constexpr,
        D_VAL: tl.constexpr,
        CAUSAL: tl.constexpr,
        STORE_LSE: tl.constexpr,
        GRID_M_FIRST: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        if GRID_M_FIRST:
            pid_m = tl.program_id(0)
            pid_h = tl.program_id(1)
        else:
            pid_h = tl.program_id(0)
            pid_m = tl.program_id(1)
        pid_b = tl.program_id(2)

        q_bos = tl.load(CU_Q + pid_b).to(tl.int64)
        q_eos = tl.load(CU_Q + pid_b + 1).to(tl.int64)
        seqlen_q = (q_eos - q_bos).to(tl.int32)

        q_start = pid_m * BLOCK_M
        if q_start >= seqlen_q:
            return

        k_bos = tl.load(CU_K + pid_b).to(tl.int64)
        k_eos = tl.load(CU_K + pid_b + 1).to(tl.int64)
        seqlen_k = (k_eos - k_bos).to(tl.int32)

        offs_m = q_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seqlen_q
        offs_dn = tl.arange(0, D_N)
        offs_dr = tl.arange(0, D_R)
        offs_dv = tl.arange(0, D_VAL)

        h64 = pid_h.to(tl.int64)
        q_idx64 = q_bos + offs_m.to(tl.int64)

        if seqlen_k <= 0:
            o_ptrs = O + q_idx64[:, None] * stride_ot + h64 * stride_oh + offs_dv[None, :]
            tl.store(o_ptrs, tl.zeros([BLOCK_M, D_VAL], dtype=O.dtype.element_ty), mask=mask_m[:, None])
            if STORE_LSE:
                lse_ptrs = LSE + h64 * stride_lse_h + q_idx64 * stride_lse_t
                tl.store(lse_ptrs, tl.full([BLOCK_M], float("-inf"), dtype=tl.float32), mask=mask_m)
            return

        q_row_ptrs = Q + q_idx64[:, None] * stride_qt + h64 * stride_qh
        q_nope = tl.load(q_row_ptrs + offs_dn[None, :], mask=mask_m[:, None], other=0.0)
        q_pe = tl.load(q_row_ptrs + (D_N + offs_dr)[None, :], mask=mask_m[:, None], other=0.0)

        kn_head = K_NOPE + h64 * stride_knh
        kp_head = K_PE + h64 * stride_kph
        v_head = V + h64 * stride_vh

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, D_VAL], dtype=tl.float32)

        if CAUSAL:
            causal_shift = seqlen_k - seqlen_q
            q_end = tl.minimum(q_start + BLOCK_M, seqlen_q)
            hi = tl.minimum(seqlen_k, tl.maximum(0, q_end + causal_shift))
            unmasked_end = tl.minimum(hi, tl.maximum(0, q_start + causal_shift + 1))
            lo = (unmasked_end // BLOCK_N) * BLOCK_N
        else:
            causal_shift = 0
            hi = seqlen_k
            lo = (seqlen_k // BLOCK_N) * BLOCK_N

        for n0 in tl.range(0, hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            k_idx64 = k_bos + offs_n.to(tl.int64)
            if EVEN_K:
                k_nope = tl.load(kn_head + k_idx64[:, None] * stride_knt + offs_dn[None, :])
                k_pe = tl.load(kp_head + k_idx64[:, None] * stride_kpt + offs_dr[None, :])
            else:
                n_valid = offs_n < seqlen_k
                k_nope = tl.load(
                    kn_head + k_idx64[:, None] * stride_knt + offs_dn[None, :],
                    mask=n_valid[:, None],
                    other=0.0,
                )
                k_pe = tl.load(
                    kp_head + k_idx64[:, None] * stride_kpt + offs_dr[None, :],
                    mask=n_valid[:, None],
                    other=0.0,
                )

            qk = tl.dot(q_nope, tl.trans(k_nope))
            qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk)
            qk = qk * sm_scale_log2

            if CAUSAL:
                if n0 >= lo:
                    if EVEN_K:
                        score_mask = offs_n[None, :] <= (offs_m[:, None] + causal_shift)
                    else:
                        score_mask = (offs_n[None, :] < seqlen_k) & (offs_n[None, :] <= (offs_m[:, None] + causal_shift))
                    qk = tl.where(score_mask, qk, float("-inf"))
            elif not EVEN_K:
                if n0 >= lo:
                    qk = tl.where(offs_n[None, :] < seqlen_k, qk, float("-inf"))

            m_ij = tl.max(qk, 1)
            m_new = tl.maximum(m_i, m_ij)
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(qk - m_use[:, None])

            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            if EVEN_K:
                v = tl.load(v_head + k_idx64[:, None] * stride_vt + offs_dv[None, :])
            else:
                v = tl.load(
                    v_head + k_idx64[:, None] * stride_vt + offs_dv[None, :],
                    mask=n_valid[:, None],
                    other=0.0,
                )
            acc = tl.dot(p.to(v.dtype), v, acc=acc)
            m_i = m_new

        has = l_i > 0.0
        inv_l = tl.where(has, 1.0 / tl.where(has, l_i, 1.0), 0.0)
        o = acc * inv_l[:, None]

        o_ptrs = O + q_idx64[:, None] * stride_ot + h64 * stride_oh + offs_dv[None, :]
        tl.store(o_ptrs, o.to(O.dtype.element_ty), mask=mask_m[:, None])
        if STORE_LSE:
            lse = tl.where(has, (m_i + tl.log2(tl.where(has, l_i, 1.0))) * 0.6931471805599453, float("-inf"))
            lse_ptrs = LSE + h64 * stride_lse_h + q_idx64 * stride_lse_t
            tl.store(lse_ptrs, lse, mask=mask_m)


def _launch_mla_prefill(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
    stride_kph: int,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool,
    return_softmax_lse: bool,
    out: torch.Tensor | None = None,
    cfg: PrefillConfig | None = None,
    trusted_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if triton is None:
        raise RuntimeError("k3_mla_prefill requires Triton on CUDA")
    assert q.stride(2) == 1 and k_nope.stride(2) == 1 and k_pe.stride(-1) == 1 and v.stride(2) == 1
    total_q, H, _ = q.shape
    batch_size = int(cu_seqlens_q.shape[0]) - 1
    if out is None:
        out = torch.empty((total_q, H, D_V), dtype=q.dtype, device=q.device)
    if return_softmax_lse:
        lse = torch.empty((H, total_q), dtype=torch.float32, device=q.device)
        stride_lse_h, stride_lse_t = lse.stride(0), lse.stride(1)
    else:
        lse = q.new_empty((0,), dtype=torch.float32)
        stride_lse_h, stride_lse_t = 0, 0

    if total_q == 0 or batch_size == 0 or max_seqlen_q == 0:
        return (out, lse) if return_softmax_lse else out

    cfg = cfg or config_from_env(causal)
    num_m_blocks = _cdiv(max_seqlen_q, cfg.block_m)
    grid = (num_m_blocks, H, batch_size) if cfg.grid_m_first else (H, num_m_blocks, batch_size)
    even_k = (
        bool(trusted_packed)
        and (batch_size == 1)
        and (k_nope.shape[0] == max_seqlen_k)
        and (max_seqlen_k > 0)
        and (max_seqlen_k % cfg.block_n == 0)
    )
    _k3_mla_prefill_fwd_kernel[grid](
        q, k_nope, k_pe, v, cu_seqlens_q, cu_seqlens_k, out, lse,
        q.stride(0), q.stride(1),
        k_nope.stride(0), k_nope.stride(1),
        k_pe.stride(0), stride_kph,
        v.stride(0), v.stride(1),
        out.stride(0), out.stride(1),
        stride_lse_h, stride_lse_t,
        float(softmax_scale) * LOG2E,
        BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n,
        D_N=D_NOPE, D_R=D_ROPE, D_VAL=D_V,
        CAUSAL=bool(causal), STORE_LSE=bool(return_softmax_lse), GRID_M_FIRST=bool(cfg.grid_m_first),
        EVEN_K=bool(even_k),
        num_warps=cfg.num_warps, num_stages=cfg.num_stages,
    )
    return (out, lse) if return_softmax_lse else out


def k3_mla_prefill_split_kv(
    q: torch.Tensor,
    kv_nope: torch.Tensor,
    k_pe: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = False,
    return_softmax_lse: bool = True,
    out: torch.Tensor | None = None,
    cfg: PrefillConfig | None = None,
    trusted_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    k_nope = kv_nope[:, :, :D_NOPE]
    v = kv_nope[:, :, D_NOPE:]
    k_pe_2d = k_pe[:, 0, :] if k_pe.dim() == 3 else k_pe
    _stats["split_kv"] += 1
    if _stats["split_kv"] == 1:
        log.info("[k3-mla-prefill] first split-KV context slab: q=%s kv_nope=%s k_pe=%s",
                 tuple(q.shape), tuple(kv_nope.shape), tuple(k_pe.shape))
    return _launch_mla_prefill(
        q, k_nope, k_pe_2d, 0, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, causal, return_softmax_lse, out=out, cfg=cfg, trusted_packed=trusted_packed,
    )


def k3_mla_prefill_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = False,
    return_softmax_lse: bool = True,
    out: torch.Tensor | None = None,
    cfg: PrefillConfig | None = None,
    trusted_packed: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    assert k.shape[1] == q.shape[1], (k.shape, q.shape)
    k_nope = k[:, :, :D_NOPE]
    k_pe = k[:, :, D_NOPE:]
    key = "kv_causal" if causal else "kv_ctx"
    _stats[key] += 1
    if _stats["kv_causal"] + _stats["kv_ctx"] == 1:
        log.info("[k3-mla-prefill] first unified-K prefill call: q=%s k=%s v=%s causal=%s",
                 tuple(q.shape), tuple(k.shape), tuple(v.shape), causal)
    return _launch_mla_prefill(
        q, k_nope, k_pe, 0 if k_pe.shape[1] == 1 else k_pe.stride(1), v, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, softmax_scale, causal, return_softmax_lse, out=out, cfg=cfg,
        trusted_packed=trusted_packed,
    )


def _make_backend_cls():
    from vllm.v1.attention.backends.mla.prefill.base import MLADimensions, MLAPrefillBackend
    from vllm.v1.attention.backends.mla.prefill.flash_attn import FlashAttnPrefillBackend

    class K3TritonMLAPrefillBackend(MLAPrefillBackend):
        """Native unpadded QK192/V128 Triton MLA prefill backend for K3 on sm_121."""

        supported_dtypes = [torch.bfloat16, torch.float16]
        supported_mla_dimensions = [
            MLADimensions(qk_nope_head_dim=D_NOPE, qk_rope_head_dim=D_ROPE, v_head_dim=D_V),
        ]

        @staticmethod
        def get_name() -> str:
            return "K3_TRITON_MLA_PREFILL"

        @classmethod
        def is_available(cls) -> bool:
            return triton is not None

        def __init__(self, num_heads, scale, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, vllm_config):
            super().__init__(num_heads, scale, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, vllm_config)
            self._fallback = None

        def _get_fallback(self):
            if self._fallback is None:
                self._fallback = FlashAttnPrefillBackend(
                    num_heads=self.num_heads, scale=self.scale, kv_lora_rank=self.kv_lora_rank,
                    qk_nope_head_dim=self.qk_nope_head_dim, qk_rope_head_dim=self.qk_rope_head_dim,
                    v_head_dim=self.v_head_dim, vllm_config=self.vllm_config,
                )
                self._fallback.prepare_metadata(self._prefill_metadata)
            return self._fallback

        def prepare_metadata(self, prefill_metadata) -> None:
            super().prepare_metadata(prefill_metadata)
            if self._fallback is not None:
                self._fallback.prepare_metadata(prefill_metadata)

        def supports_out(self) -> bool:
            return True

        def run_prefill_new_tokens(self, q, k, v, return_softmax_lse, out=None, output_scale=None):
            if output_scale is not None or q.dtype not in (torch.bfloat16, torch.float16) or not q.is_cuda:
                _stats["fallback"] += 1
                res = self._get_fallback().run_prefill_new_tokens(
                    q=q, k=k, v=v, return_softmax_lse=return_softmax_lse, out=out, output_scale=output_scale,
                )
                if return_softmax_lse and res[0].stride(1) != D_V:
                    return res[0].contiguous(), res[1]
                return res
            packed = (
                int(self._prefill_metadata.query_start_loc.shape[0]) == 2
                and k.shape[0] == self._prefill_metadata.max_query_len
            )
            return k3_mla_prefill_kv(
                q=q, k=k, v=v,
                cu_seqlens_q=self._prefill_metadata.query_start_loc,
                cu_seqlens_k=self._prefill_metadata.query_start_loc,
                max_seqlen_q=self._prefill_metadata.max_query_len,
                max_seqlen_k=self._prefill_metadata.max_query_len,
                softmax_scale=self.scale,
                causal=True,
                return_softmax_lse=return_softmax_lse,
                out=out,
                trusted_packed=packed,
            )

        def run_prefill_context_chunk(self, chunk, q, k, v, out=None):
            if q.dtype not in (torch.bfloat16, torch.float16) or not q.is_cuda:
                _stats["fallback"] += 1
                res = self._get_fallback().run_prefill_context_chunk(chunk=chunk, q=q, k=k, v=v, out=out)
                if res[0].stride(1) != D_V:
                    return res[0].contiguous(), res[1]
                return res
            packed = (
                int(chunk.cu_seq_lens.shape[0]) == 2
                and k.shape[0] == chunk.num_context_tokens == chunk.max_seq_len
            )
            return k3_mla_prefill_kv(
                q=q, k=k, v=v,
                cu_seqlens_q=chunk.query_start_loc,
                cu_seqlens_k=chunk.cu_seq_lens,
                max_seqlen_q=chunk.max_query_len,
                max_seqlen_k=chunk.max_seq_len,
                softmax_scale=self.scale,
                causal=False,
                return_softmax_lse=True,
                out=out,
                trusted_packed=packed,
            )

    return K3TritonMLAPrefillBackend


K3TritonMLAPrefillBackend = None


def install() -> bool:
    """Called from register_all(); installs only when K3_MLA_PREFILL=k3."""
    global _installed, K3TritonMLAPrefillBackend
    if mode() != "k3":
        return False
    if _installed:
        return True
    K3TritonMLAPrefillBackend = _make_backend_cls()
    from vllm.v1.attention.backends.mla.prefill import selector
    from vllm.v1.attention.backends.mla.prefill.registry import (
        MLAPrefillBackendEnum,
        register_mla_prefill_backend,
    )
    register_mla_prefill_backend(
        MLAPrefillBackendEnum.FLASH_ATTN,
        "vllm_exl3_k3.mla_prefill.K3TritonMLAPrefillBackend",
    )
    selector._auto_select_mla_prefill_backend.cache_clear()
    _installed = True
    log.info("[k3-mla-prefill] installed (%s=k3): native unpadded QK192/V128 Triton prefill (cfg=%s)",
             ENV, config_from_env(False))
    return True
