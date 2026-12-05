# SPDX-License-Identifier: AGPL-3.0-or-later
"""B45: Zero-AR Local INT8 Markov + 4-Way Split-KV Ring MLA + Confidence-Head + CUDA-Graphed T>0 DSpark-Block5 (v3).

Upgrades over B44 (`dspark_ring_v2.py`):
  1. Confidence Head (`confidence_head.proj`, 1x7680): computes deterministic argmax-chain confidences
     `c_0..c_{k-1}` strictly BEFORE stochastic sampling on every step (100% mathematically lossless!),
     feeding both `sched_depth.py` (`K3_DSPARK_CONF_DYNK=1`) and `masked_verify.py` (`K3_SPEC_MASKED_VERIFY=1`).
  2. Zero-AR Local INT8 Fused Markov (`K3_DSPARK_LOCAL_MARKOV=1`, fallback to sharded BF16 when 0):
     replicates symmetric per-row INT8 `markov_w1 + markov_w2` (~161.25 MiB/rank, zero target quality impact)
     and eliminates all `2 * k_act` sequential RoCE all-reduces (`10 RoCE ARs -> 0`) using fused Triton
     INT8 Markov + confidence kernels.
  3. 4-Way Split-KV Ring MLA (`K3_DSPARK_MLA_SPLITS=4`): upgrades `_dspark_ring_mla_kernel` from
     `grid=(H,)` (12 CTAs = 25% of GB10's 48 SMs) to `grid=(H, 4)` (48 CTAs = 100% SM utilization) +
     48-CTA fp32 merge kernel (`max_abs < 1e-3`, CUDA-graph safe for arbitrary dynamic `ctx_len`).
  4. Patch-024 1-Launch Triton Bisection Draft `top_p` (`top_p_triton.py`) + Full CUDA-Graphed `T > 0`
     Loop (`_graphs_prob[k]`): backbone + argmax-chain confidences + stochastic INT8 Markov +
     `top_p_triton` + 1-launch exact vLLM Top-K Gumbel-max sampling all captured inside a single
     shared-pool CUDA graph (`<= +64 MiB` total graph pool)!
"""
from __future__ import annotations

import glob
import json
import logging
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

from . import masked_verify, sched_depth, suffix_proposer, top_p_triton

log = logging.getLogger("vllm.k3.spec")

ENV_MODEL = "K3_DSPARK_MODEL"
ENV_QUANT = "K3_DSPARK_QUANT"
ENV_WINDOW = "K3_DSPARK_WINDOW"
ENV_TOPK = "K3_DSPARK_TOPK"
ENV_PROB = "K3_DSPARK_PROBABILISTIC"
ENV_DISABLE_HYBRID_NGRAM = "K3_DSPARK_ONLY"
ENV_LOCAL_MARKOV = "K3_DSPARK_LOCAL_MARKOV"
ENV_MLA_SPLITS = "K3_DSPARK_MLA_SPLITS"

DEFAULT_WINDOW = 4096
DEFAULT_TOPK = 128
DEFAULT_MLA_SPLITS = 4
MAX_SLOTS = 2
AUX_LAYERS = (71, 87, 91)

_E4M3_MAX = 448.0
_MX_BLOCK = 32

_installed = False
_ENGINE: DSparkRingEngineV3 | None = None
_ORIG: dict[str, Any] = {}
_LATEST_CONFS: dict[Any, list[float]] = {}
stats = {
    "dspark_steps": 0,
    "ngram_bypass_steps": 0,
    "suffix_hybrid_splices": 0,
    "prefill_chunks_skipped": 0,
    "prefill_chunks_projected": 0,
    "ring_resets": 0,
    "ingest_graph_replays": 0,
    "greedy_graph_replays": 0,
    "prob_graph_replays": 0,
    "conf_steps": 0,
}


def model_path() -> str:
    return os.environ.get(ENV_MODEL, "/srv/models/kimi-k3-exl3/dspark-block5").strip()


def quant_mode() -> str:
    v = os.environ.get(ENV_QUANT, "mxfp8").strip().lower()
    if v not in ("mxfp8", "bf16"):
        raise RuntimeError(f"{ENV_QUANT}={v!r}: expected 'mxfp8' or 'bf16'")
    return v


def window_size() -> int:
    w = int(os.environ.get(ENV_WINDOW, str(DEFAULT_WINDOW)))
    assert w >= 256 and (w & (w - 1)) == 0, f"{ENV_WINDOW}={w} must be a power of 2 >= 256"
    return w


def draft_topk() -> int:
    k = int(os.environ.get(ENV_TOPK, str(DEFAULT_TOPK)))
    assert 32 <= k <= 2048
    return k


def probabilistic_enabled() -> bool:
    return os.environ.get(ENV_PROB, "1").strip().lower() not in ("0", "false", "off")


def dspark_only() -> bool:
    return os.environ.get(ENV_DISABLE_HYBRID_NGRAM, "0").strip().lower() in ("1", "true", "on")


def local_markov_enabled() -> bool:
    return os.environ.get(ENV_LOCAL_MARKOV, "0").strip().lower() in ("1", "true", "on", "yes")


def mla_num_splits() -> int:
    s = int(os.environ.get(ENV_MLA_SPLITS, str(DEFAULT_MLA_SPLITS)))
    assert s in (1, 2, 4, 8), f"{ENV_MLA_SPLITS}={s}: must be 1, 2, 4, or 8"
    return s


def pop_latest_confidences(req_id: Any) -> list[float] | None:
    return _LATEST_CONFS.pop(req_id, None)


def get_latest_confidences(req_id: Any) -> list[float] | None:
    return _LATEST_CONFS.get(req_id)


def _to_mxfp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w.shape
    q = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=w.device)
    s = torch.empty((n, k // _MX_BLOCK), dtype=torch.uint8, device=w.device)
    for i in range(0, n, 2048):
        blk = w[i:i + 2048].float().view(-1, k // _MX_BLOCK, _MX_BLOCK)
        amax = blk.abs().amax(dim=-1, keepdim=True).clamp(min=2.0 ** -120)
        e = torch.ceil(torch.log2(amax / _E4M3_MAX)).clamp(-127, 127)
        q[i:i + 2048] = (blk / torch.exp2(e)).view(-1, k).to(torch.float8_e4m3fn)
        s[i:i + 2048] = (e + 127).view(-1, k // _MX_BLOCK).to(torch.uint8)
    return q, s


def quantize_int8_per_row(w: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization (chunked to keep peak memory low):
    returns (q [V, R] int8, scale [V] fp32) such that dequant = q.float() * scale[:, None].
    """
    n, k = w.shape
    q = torch.empty((n, k), dtype=torch.int8, device=device)
    s = torch.empty((n,), dtype=torch.float32, device=device)
    for i in range(0, n, 4096):
        blk = w[i:i + 4096].to(device=device, dtype=torch.float32)
        amax = blk.abs().amax(dim=-1).clamp(min=1e-8)
        sc = amax / 127.0
        q[i:i + 4096] = torch.round(blk / sc[:, None]).clamp(-127, 127).to(torch.int8)
        s[i:i + 4096] = sc
    return q.contiguous(), s.contiguous()


class _DraftLinear(nn.Module):
    """BF16 or Marlin MXFP8 linear."""

    def __init__(self, w_bf16: torch.Tensor, use_mxfp8: bool):
        super().__init__()
        n, k = w_bf16.shape
        self.output_size_per_partition = n
        self.input_size_per_partition = k
        self.use_mxfp8 = bool(use_mxfp8 and (k % _MX_BLOCK == 0) and (n % 64 == 0))
        if self.use_mxfp8:
            from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
            from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
            q, s = _to_mxfp8(w_bf16)
            self.weight = nn.Parameter(q, requires_grad=False)
            self.weight_scale = nn.Parameter(s, requires_grad=False)
            self.kernel = MarlinMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
            prev_dt = torch.get_default_dtype()
            try:
                if prev_dt == torch.float32:
                    torch.set_default_dtype(torch.bfloat16)
                self.kernel.process_weights_after_loading(self)
            finally:
                torch.set_default_dtype(prev_dt)
        else:
            self.weight = nn.Parameter(w_bf16.contiguous(), requires_grad=False)
            self.kernel = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel is not None:
            return self.kernel.apply_weights(self, x, None)
        return F.linear(x, self.weight)


class _YaRNRoPE:
    """Exact Kimi-K3 / DeepSeek-style YaRN rotary embedding matching DSpark-Block5 config.json (0 B table, 0..1M+)."""

    def __init__(self, cfg: dict, device: torch.device):
        rp = cfg.get("rope_parameters", {})
        dim = int(cfg.get("qk_rope_head_dim", 64))
        half = dim // 2
        base = float(rp.get("rope_theta", cfg.get("rope_theta", 1000000.0)))
        factor = float(rp.get("factor", 32.0))
        orig_max = int(rp.get("original_max_position_embeddings", 32768))
        beta_fast = float(rp.get("beta_fast", 32.0))
        beta_slow = float(rp.get("beta_slow", 1.0))
        mscale = float(rp.get("mscale", 1.0))
        mscale_all = float(rp.get("mscale_all_dim", 0.0))

        def _get_mscale(sc, ms):
            return 1.0 if (sc <= 1.0 or ms == 0.0) else (0.1 * ms * math.log(sc) + 1.0)

        self.mscale = _get_mscale(factor, mscale) / _get_mscale(factor, mscale_all)
        try:
            from vllm.model_executor.layers.rotary_embedding import get_rope
            rp_v = dict(rp)
            rp_v["rope_type"] = "deepseek_yarn"
            re = get_rope(dim, max_position=64, rope_parameters=rp_v, is_neox_style=False, dtype=torch.float32)
            self.mscale = float(re.cos_sin_cache[0, 0].item())
            c1 = re.cos_sin_cache[1, :half].float().to(device)
            s1 = re.cos_sin_cache[1, half:].float().to(device)
            self.inv_freq = torch.atan2(s1, c1)
            return
        except Exception:
            pass

        pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        inv_extrap = 1.0 / pos_freqs
        inv_interp = 1.0 / (factor * pos_freqs)

        def _find_dim(n_rot):
            return (dim * math.log(orig_max / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

        low = max(math.floor(_find_dim(beta_fast)), 0)
        high = min(math.ceil(_find_dim(beta_slow)), half - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(half, dtype=torch.float32, device=device) - low) / (high - low), 0.0, 1.0)
        smooth = 1.0 - ramp
        self.inv_freq = inv_interp * (1.0 - smooth) + inv_extrap * smooth

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        freqs = positions.float()[:, None] * self.inv_freq[None, :]
        cos = (torch.cos(freqs) * self.mscale).unsqueeze(1)
        sin = (torch.sin(freqs) * self.mscale).unsqueeze(1)
        xf = x.float()
        x0 = xf[..., 0::2]
        x1 = xf[..., 1::2]
        out = torch.empty_like(xf)
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out.to(x.dtype)


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def _tp_all_reduce(x: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    from vllm.distributed import tensor_model_parallel_all_reduce
    return tensor_model_parallel_all_reduce(x)


def _tp_all_gather(x: torch.Tensor, dim: int, tp_size: int) -> torch.Tensor:
    if tp_size <= 1:
        return x
    from vllm.distributed import tensor_model_parallel_all_gather
    return tensor_model_parallel_all_gather(x, dim=dim)


if triton is not None:
    from vllm.v1.worker.gpu.sample.gumbel import (
        _DRAFT_NOISE_SALT,
        _log1p_neg_stable,
        murmur3_uniform32,
        spec_step_seed,
    )

    @triton.jit
    def _dspark_ring_write_kernel(
        SRC_ptr,      # [T, 576] bf16
        RING_ptr,     # [MAX_SLOTS, 3, W, 576] bf16
        META_ptr,     # [MAX_SLOTS, 2] int32: [ring_start, ctx_len]
        SLOT_ptr,     # [1] int32
        WPTR_ptr,     # [1] int32
        LAYER_IDX: tl.constexpr,
        T: tl.constexpr,
        W: tl.constexpr,
        UPDATE_META: tl.constexpr,
    ):
        t = tl.program_id(0)
        slot = tl.load(SLOT_ptr).to(tl.int64)
        w_ptr = tl.load(WPTR_ptr)
        dst_idx = ((w_ptr + t) & (W - 1)).to(tl.int64)

        ring_layer_ptr = RING_ptr + (slot * 3 + LAYER_IDX) * (W * 576)
        offs512 = tl.arange(0, 512)
        offs64 = 512 + tl.arange(0, 64)
        v0 = tl.load(SRC_ptr + t.to(tl.int64) * 576 + offs512)
        v1 = tl.load(SRC_ptr + t.to(tl.int64) * 576 + offs64)
        tl.store(ring_layer_ptr + dst_idx * 576 + offs512, v0)
        tl.store(ring_layer_ptr + dst_idx * 576 + offs64, v1)

        if UPDATE_META:
            if t == 0:
                old_len = tl.load(META_ptr + slot * 2 + 1)
                new_w = (w_ptr + T) & (W - 1)
                new_len = tl.minimum(old_len + T, W)
                new_start = (new_w - new_len) & (W - 1)
                tl.store(META_ptr + slot * 2 + 0, new_start)
                tl.store(META_ptr + slot * 2 + 1, new_len)

    @triton.jit
    def _dspark_ring_mla_split_kernel(
        Q_ptr,         # [K_PAD, H, 576] bf16
        RING_ptr,      # [MAX_SLOTS, 3, W, 576] bf16
        QKV_ptr,       # [K_PAD, 576] bf16
        META_ptr,      # [MAX_SLOTS, 2] int32: [ring_start, ctx_len]
        SLOT_ptr,      # [1] int32
        PART_ACC_ptr,  # [H, NUM_SPLITS, K_PAD, 512] fp32
        PART_M_ptr,    # [H, NUM_SPLITS, K_PAD] fp32
        PART_L_ptr,    # [H, NUM_SPLITS, K_PAD] fp32
        sm_scale_log2,
        LAYER_IDX: tl.constexpr,
        H: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        K_ACT: tl.constexpr,
        K_PAD: tl.constexpr,
        W: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Stage 1 of 4-way Split-KV Ring MLA: grid=(H, NUM_SPLITS) = 48 CTAs on GB10 (100% SM util)."""
        h = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        slot = tl.load(SLOT_ptr).to(tl.int64)
        ring_start = tl.load(META_ptr + slot * 2 + 0)
        ctx_len = tl.load(META_ptr + slot * 2 + 1)
        ring_layer_ptr = RING_ptr + (slot * 3 + LAYER_IDX) * (W * 576)

        offs_q = tl.arange(0, K_PAD)
        q_valid = offs_q < K_ACT
        offs_d = tl.arange(0, 512)
        offs_pe = 512 + tl.arange(0, 64)

        q_base = Q_ptr + offs_q[:, None] * (H * 576) + h * 576
        q_nope = tl.load(q_base + offs_d[None, :], mask=q_valid[:, None], other=0.0)
        q_pe = tl.load(q_base + offs_pe[None, :], mask=q_valid[:, None], other=0.0)

        m_i = tl.full([K_PAD], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([K_PAD], dtype=tl.float32)
        acc = tl.zeros([K_PAD, 512], dtype=tl.float32)

        n_tiles_tot = (ctx_len + BN - 1) // BN
        tiles_per_split = (n_tiles_tot + NUM_SPLITS - 1) // NUM_SPLITS
        t_start = s.to(tl.int32) * tiles_per_split
        t_end = tl.minimum(t_start + tiles_per_split, n_tiles_tot)

        for t in range(t_start, t_end):
            n0 = t * BN
            offs_n = n0 + tl.arange(0, BN)
            n_mask = offs_n < ctx_len
            ring_idx = (ring_start + offs_n) & (W - 1)
            kv_base = ring_layer_ptr + ring_idx.to(tl.int64)[:, None] * 576
            k_nope = tl.load(kv_base + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            k_pe = tl.load(kv_base + offs_pe[None, :], mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q_nope, tl.trans(k_nope))
            qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk)
            qk = qk * sm_scale_log2
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(qk - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(k_nope.dtype), k_nope, acc=acc)
            m_i = m_new

        # Split 0 also folds in the causal self-attention block over QKV_ptr [0..K_ACT-1]
        if s == 0:
            qkv_base = QKV_ptr + offs_q.to(tl.int64)[:, None] * 576
            qk_nope = tl.load(qkv_base + offs_d[None, :], mask=q_valid[:, None], other=0.0)
            qk_pe = tl.load(qkv_base + offs_pe[None, :], mask=q_valid[:, None], other=0.0)
            c_mask = (offs_q[None, :] <= offs_q[:, None]) & q_valid[None, :]
            qk_self = tl.dot(q_nope, tl.trans(qk_nope))
            qk_self = tl.dot(q_pe, tl.trans(qk_pe), acc=qk_self)
            qk_self = qk_self * sm_scale_log2
            qk_self = tl.where(c_mask, qk_self, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(qk_self, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(qk_self - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(qk_nope.dtype), qk_nope, acc=acc)
            m_i = m_new

        hs = h * NUM_SPLITS + s
        tl.store(PART_M_ptr + hs * K_PAD + offs_q, m_i, mask=q_valid)
        tl.store(PART_L_ptr + hs * K_PAD + offs_q, l_i, mask=q_valid)
        tl.store(
            PART_ACC_ptr + (hs * K_PAD + offs_q[:, None]) * 512 + offs_d[None, :],
            acc,
            mask=q_valid[:, None],
        )

    @triton.jit
    def _dspark_ring_mla_merge_kernel(
        PART_ACC_ptr,  # [H, NUM_SPLITS, K_PAD, 512] fp32
        PART_M_ptr,    # [H, NUM_SPLITS, K_PAD] fp32
        PART_L_ptr,    # [H, NUM_SPLITS, K_PAD] fp32
        OUT_ptr,       # [K_PAD, H, 512] bf16
        H: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        K_ACT: tl.constexpr,
        K_PAD: tl.constexpr,
        D_CHUNK: tl.constexpr,
    ):
        """Stage 2 merge: grid=(H, 512 // D_CHUNK) = 48 CTAs on GB10, NaN-safe fp32 log-sum-exp reduction."""
        h = tl.program_id(0).to(tl.int64)
        dc = tl.program_id(1).to(tl.int64)
        offs_q = tl.arange(0, K_PAD)
        q_valid = offs_q < K_ACT
        offs_d = dc * D_CHUNK + tl.arange(0, D_CHUNK)

        m_global = tl.full([K_PAD], float("-inf"), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            hs = h * NUM_SPLITS + s
            ls = tl.load(PART_L_ptr + hs * K_PAD + offs_q, mask=q_valid, other=0.0)
            ms = tl.load(PART_M_ptr + hs * K_PAD + offs_q, mask=q_valid, other=float("-inf"))
            ms = tl.where(ls > 0.0, ms, float("-inf"))
            m_global = tl.maximum(m_global, ms)

        m_use = tl.where(m_global == float("-inf"), 0.0, m_global)
        l_tot = tl.zeros([K_PAD], dtype=tl.float32)
        acc_tot = tl.zeros([K_PAD, D_CHUNK], dtype=tl.float32)

        for s in tl.static_range(NUM_SPLITS):
            hs = h * NUM_SPLITS + s
            ls = tl.load(PART_L_ptr + hs * K_PAD + offs_q, mask=q_valid, other=0.0)
            ms = tl.load(PART_M_ptr + hs * K_PAD + offs_q, mask=q_valid, other=float("-inf"))
            diff = tl.where(ls > 0.0, ms - m_use, float("-inf"))
            scale = tl.where(ls > 0.0, tl.exp2(diff), 0.0)
            l_tot += ls * scale
            part = tl.load(
                PART_ACC_ptr + (hs * K_PAD + offs_q[:, None]) * 512 + offs_d[None, :],
                mask=q_valid[:, None],
                other=0.0,
            )
            acc_tot += part * scale[:, None]

        o = acc_tot / tl.where(l_tot > 0.0, l_tot, 1.0)[:, None]
        out_base = OUT_ptr + offs_q[:, None] * (H * 512) + h * 512
        tl.store(out_base + offs_d[None, :], o.to(OUT_ptr.dtype.element_ty), mask=q_valid[:, None])

    @triton.jit
    def _dspark_ring_mla_single_kernel(
        Q_ptr, RING_ptr, QKV_ptr, META_ptr, SLOT_ptr, OUT_ptr, sm_scale_log2,
        LAYER_IDX: tl.constexpr, H: tl.constexpr, K_ACT: tl.constexpr, K_PAD: tl.constexpr,
        W: tl.constexpr, BN: tl.constexpr,
    ):
        """Fallback NUM_SPLITS=1 Ring MLA kernel (1 CTA/head, matching v2)."""
        h = tl.program_id(0).to(tl.int64)
        slot = tl.load(SLOT_ptr).to(tl.int64)
        ring_start = tl.load(META_ptr + slot * 2 + 0)
        ctx_len = tl.load(META_ptr + slot * 2 + 1)
        ring_layer_ptr = RING_ptr + (slot * 3 + LAYER_IDX) * (W * 576)

        offs_q = tl.arange(0, K_PAD)
        q_valid = offs_q < K_ACT
        offs_d = tl.arange(0, 512)
        offs_pe = 512 + tl.arange(0, 64)

        q_base = Q_ptr + offs_q[:, None] * (H * 576) + h * 576
        q_nope = tl.load(q_base + offs_d[None, :], mask=q_valid[:, None], other=0.0)
        q_pe = tl.load(q_base + offs_pe[None, :], mask=q_valid[:, None], other=0.0)

        m_i = tl.full([K_PAD], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([K_PAD], dtype=tl.float32)
        acc = tl.zeros([K_PAD, 512], dtype=tl.float32)

        n_tiles = (ctx_len + BN - 1) // BN
        for t in range(n_tiles):
            n0 = t * BN
            offs_n = n0 + tl.arange(0, BN)
            n_mask = offs_n < ctx_len
            ring_idx = (ring_start + offs_n) & (W - 1)
            kv_base = ring_layer_ptr + ring_idx.to(tl.int64)[:, None] * 576
            k_nope = tl.load(kv_base + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            k_pe = tl.load(kv_base + offs_pe[None, :], mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q_nope, tl.trans(k_nope))
            qk = tl.dot(q_pe, tl.trans(k_pe), acc=qk)
            qk = qk * sm_scale_log2
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(qk - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(k_nope.dtype), k_nope, acc=acc)
            m_i = m_new

        qkv_base = QKV_ptr + offs_q.to(tl.int64)[:, None] * 576
        qk_nope = tl.load(qkv_base + offs_d[None, :], mask=q_valid[:, None], other=0.0)
        qk_pe = tl.load(qkv_base + offs_pe[None, :], mask=q_valid[:, None], other=0.0)
        c_mask = (offs_q[None, :] <= offs_q[:, None]) & q_valid[None, :]
        qk_self = tl.dot(q_nope, tl.trans(qk_nope))
        qk_self = tl.dot(q_pe, tl.trans(qk_pe), acc=qk_self)
        qk_self = qk_self * sm_scale_log2
        qk_self = tl.where(c_mask, qk_self, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk_self, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_use)
        p = tl.exp2(qk_self - m_use[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(qk_nope.dtype), qk_nope, acc=acc)

        o = acc / tl.where(l_i > 0.0, l_i, 1.0)[:, None]
        out_base = OUT_ptr + offs_q[:, None] * (H * 512) + h * 512
        tl.store(out_base + offs_d[None, :], o.to(OUT_ptr.dtype.element_ty), mask=q_valid[:, None])

    @triton.jit
    def _markov_int8_step_kernel(
        prev_ptr,        # [1] int64
        w1_q_ptr,        # [V, R] int8
        w1_s_ptr,        # [V] fp32
        w2_q_ptr,        # [V, R] int8
        w2_s_ptr,        # [V] fp32
        top_vals_ptr,    # [K] bf16
        top_ids_ptr,     # [K] int64
        out_logits_ptr,  # [K] bf16
        conf_wm_ptr,     # [R] fp32
        base_conf_ptr,   # [1] fp32
        out_conf_ptr,    # [1] fp32
        V,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COMPUTE_CONF: tl.constexpr,
    ):
        """1-launch zero-AR local INT8 Markov bias + optional confidence for one step."""
        pid = tl.program_id(0)
        prev = tl.load(prev_ptr).to(tl.int64)
        prev = tl.minimum(tl.maximum(prev, 0), V - 1)
        r = tl.arange(0, R)
        s1 = tl.load(w1_s_ptr + prev).to(tl.float32)
        emb = tl.load(w1_q_ptr + prev * R + r).to(tl.float32) * s1

        if COMPUTE_CONF and pid == 0:
            wm = tl.load(conf_wm_ptr + r).to(tl.float32)
            bc = tl.load(base_conf_ptr).to(tl.float32)
            c = tl.sigmoid(bc + tl.sum(emb * wm, axis=0))
            tl.store(out_conf_ptr, c)

        offs = pid * BLOCK_K + tl.arange(0, BLOCK_K)
        m = offs < K
        idx = tl.load(top_ids_ptr + offs, mask=m, other=0).to(tl.int64)
        idx = tl.minimum(tl.maximum(idx, 0), V - 1)
        s2 = tl.load(w2_s_ptr + idx, mask=m, other=0.0).to(tl.float32)
        w2 = tl.load(w2_q_ptr + idx[:, None] * R + r[None, :], mask=m[:, None], other=0).to(tl.float32)
        bias = tl.sum(w2 * emb[None, :], axis=1) * s2
        v = tl.load(top_vals_ptr + offs, mask=m, other=float("-inf")).to(tl.float32)
        out = v + bias
        tl.store(out_logits_ptr + offs, out.to(out_logits_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _markov_int8_chain_kernel(
        anchor_ptr,      # [1] int64
        w1_q_ptr,        # [V, R] int8
        w1_s_ptr,        # [V] fp32
        w2_q_ptr,        # [V, R] int8
        w2_s_ptr,        # [V] fp32
        top_vals_ptr,    # [K_ACT, K] bf16 (row stride = top_stride)
        top_ids_ptr,     # [K_ACT, K] int64 (row stride = top_stride)
        top_stride,
        conf_wm_ptr,     # [R] fp32
        base_conf_ptr,   # [K_ACT] fp32
        out_conf_ptr,    # [K_ACT] fp32
        out_ids_ptr,     # [K_ACT] int64
        out_logits_ptr,  # [K_ACT, K] bf16 (row stride = top_stride)
        V,
        K_ACT: tl.constexpr,
        K: tl.constexpr,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COMPUTE_CONF: tl.constexpr,
        WRITE_ALL_LOGITS: tl.constexpr,
        WRITE_STEP0_LOGITS: tl.constexpr,
    ):
        """ALL k_act argmax-chain Markov + confidence steps in ONE Triton launch (0 RoCE ARs!)."""
        prev = tl.load(anchor_ptr).to(tl.int64)
        r = tl.arange(0, R)
        if COMPUTE_CONF:
            wm = tl.load(conf_wm_ptr + r).to(tl.float32)

        for step in tl.static_range(K_ACT):
            prev_c = tl.minimum(tl.maximum(prev, 0), V - 1)
            s1 = tl.load(w1_s_ptr + prev_c).to(tl.float32)
            emb = tl.load(w1_q_ptr + prev_c * R + r).to(tl.float32) * s1

            if COMPUTE_CONF:
                bc = tl.load(base_conf_ptr + step).to(tl.float32)
                c = tl.sigmoid(bc + tl.sum(emb * wm, axis=0))
                tl.store(out_conf_ptr + step, c)

            best_val = tl.full((), float("-inf"), dtype=tl.float32)
            best_tok = tl.zeros((), dtype=tl.int64)
            row_off = step * top_stride

            for k0 in tl.static_range(0, K, BLOCK_K):
                offs = k0 + tl.arange(0, BLOCK_K)
                m = offs < K
                idx = tl.load(top_ids_ptr + row_off + offs, mask=m, other=0).to(tl.int64)
                idx_c = tl.minimum(tl.maximum(idx, 0), V - 1)
                s2 = tl.load(w2_s_ptr + idx_c, mask=m, other=0.0).to(tl.float32)
                w2 = tl.load(w2_q_ptr + idx_c[:, None] * R + r[None, :], mask=m[:, None], other=0).to(tl.float32)
                bias = tl.sum(w2 * emb[None, :], axis=1) * s2
                v = tl.load(top_vals_ptr + row_off + offs, mask=m, other=float("-inf")).to(tl.float32)
                clg = v + bias
                clg_bf = clg.to(out_logits_ptr.dtype.element_ty)
                if WRITE_ALL_LOGITS or (WRITE_STEP0_LOGITS and step == 0):
                    tl.store(out_logits_ptr + row_off + offs, clg_bf, mask=m)
                clg_cmp = tl.where(m, clg_bf.to(tl.float32), float("-inf"))
                blk_max, blk_idx = tl.max(clg_cmp, axis=0, return_indices=True)
                blk_tok = tl.sum(tl.where(tl.arange(0, BLOCK_K) == blk_idx, idx, tl.zeros([BLOCK_K], dtype=tl.int64)))
                better = blk_max > best_val
                best_val = tl.where(better, blk_max, best_val)
                best_tok = tl.where(better, blk_tok, best_tok)

            tl.store(out_ids_ptr + step, best_tok)
            prev = best_tok

    @triton.jit
    def _stage_prob_scalars_kernel(
        req_idx_ptr,     # [1] int64
        temp_in_ptr,     # [max_num_reqs] fp32
        seed_in_ptr,     # [max_num_reqs] int64
        top_p_in_ptr,    # [max_num_reqs] fp32
        temp_out_ptr,    # [1] fp32
        seed_out_ptr,    # [1] int64
        top_p_out_ptr,   # [1] fp32
        HAS_TOP_P: tl.constexpr,
    ):
        r = tl.load(req_idx_ptr).to(tl.int64)
        tl.store(temp_out_ptr, tl.load(temp_in_ptr + r))
        tl.store(seed_out_ptr, tl.load(seed_in_ptr + r))
        if HAS_TOP_P:
            tl.store(top_p_out_ptr, tl.load(top_p_in_ptr + r))
        else:
            tl.store(top_p_out_ptr, tl.full((), 1.0, tl.float32))

    @triton.jit
    def _clear_logits_cache_kernel(
        cache_ptr,        # [max_num_reqs, k_steps, V] bf16
        stride_0,
        stride_1,
        req_idx_ptr,      # [1] int64
        V,
        BLOCK: tl.constexpr,
    ):
        col = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        req = tl.load(req_idx_ptr).to(tl.int64)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        m = offs < V
        tl.store(
            cache_ptr + req * stride_0 + col * stride_1 + offs,
            tl.full([BLOCK], float("-inf"), dtype=cache_ptr.dtype.element_ty),
            mask=m,
        )

    @triton.jit
    def _gumbel_topk_sample_kernel(
        cand_logits_ptr,  # [K] bf16 (post-top_p, pre-temperature)
        cand_ids_ptr,     # [K] int64
        temp_ptr,         # [1] fp32
        seed_ptr,         # [1] int64
        pos_ptr,          # [1] int64
        req_idx_ptr,      # [1] int64
        cache_ptr,        # [max_num_reqs, k_steps, V] bf16 (or dummy when not HAS_CACHE)
        cache_stride_0,
        cache_stride_1,
        out_tok_ptr,      # [1] int64 (writes sampled token id)
        next_prev_ptr,    # [1] int64 (writes sampled token id for next Markov step)
        COL: tl.constexpr,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_CACHE: tl.constexpr,
    ):
        """1-launch exact vLLM Gumbel-max sampling over K candidates + sparse cache scatter.

        Bitwise-exact match to `vllm.v1.worker.gpu.sample.gumbel.gumbel_sample`: uses the exact
        same `murmur3_uniform32`, `_log1p_neg_stable`, `spec_step_seed`, and `_DRAFT_NOISE_SALT`.
        """
        offs = tl.arange(0, BLOCK)
        mask = offs < K
        cids = tl.load(cand_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
        clg_bf = tl.load(cand_logits_ptr + offs, mask=mask, other=float("-inf"))

        if HAS_CACHE:
            req = tl.load(req_idx_ptr).to(tl.int64)
            tl.store(
                cache_ptr + req * cache_stride_0 + COL * cache_stride_1 + cids,
                clg_bf.to(cache_ptr.dtype.element_ty),
                mask=mask,
            )

        logits = clg_bf.to(tl.float32)
        temp = tl.load(temp_ptr).to(tl.float32)
        if temp != 0.0:
            logits = logits / temp
            seed = tl.load(seed_ptr).to(tl.int64)
            if HAS_CACHE:
                seed = spec_step_seed(seed, COL)
            pos = tl.load(pos_ptr).to(tl.int64) + _DRAFT_NOISE_SALT
            u = murmur3_uniform32(seed, pos, cids)
            gumbel_noise = -tl.log(-_log1p_neg_stable(u))
            logits = tl.where(mask & (logits > float("-inf")), logits + gumbel_noise, float("-inf"))
        else:
            logits = tl.where(mask, logits, float("-inf"))

        _, best_j = tl.max(logits, axis=0, return_indices=True)
        tok = tl.sum(tl.where(offs == best_j, cids, tl.zeros([BLOCK], dtype=tl.int64)))
        tl.store(out_tok_ptr, tok)
        tl.store(next_prev_ptr, tok)


def _topk_gather_tp(local_logits: torch.Tensor, k: int, tp_size: int, shard_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = local_logits.shape[0]
    vals, idx = torch.topk(local_logits, k, dim=-1)
    if tp_size == 1:
        return vals, idx
    packed = torch.empty((rows, k), dtype=torch.int32, device=local_logits.device)
    planes = packed.view(torch.int16).view(rows, k, 2)
    planes[..., 0].copy_(idx.to(torch.int16))
    planes[..., 1].copy_(vals.view(torch.int16))
    gathered = _tp_all_gather(packed, dim=0, tp_size=tp_size)
    hi = gathered.view(torch.int16).view(tp_size, rows, k, 2)[..., 1]
    cand = hi.view(torch.bfloat16).permute(1, 0, 2).reshape(rows, tp_size * k)
    g_vals, pos = torch.topk(cand, k, dim=-1)
    r = torch.div(pos, k, rounding_mode="floor")
    p = pos - r * k
    row_idx = torch.arange(rows, device=pos.device, dtype=torch.int64).unsqueeze(1)
    word = (r * rows + row_idx) * k + p
    lo = gathered.view(torch.int16).view(-1, 2)[:, 0]
    g_ids = (lo[word].to(torch.int64) & 0xFFFF) + r * shard_size
    return g_vals, g_ids


class _DSparkLayer(nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor], li: int, tp_rank: int, tp_size: int, use_mxfp8: bool, device: torch.device):
        super().__init__()
        p = f"layers.{li}"
        self.tp_size = tp_size
        self.H_tot = 96
        self.H_loc = self.H_tot // tp_size
        h0 = tp_rank * self.H_loc
        h1 = h0 + self.H_loc

        self.in_norm_w = weights[f"{p}.input_layernorm.weight"].to(device, dtype=torch.bfloat16)
        self.post_norm_w = weights[f"{p}.post_attention_layernorm.weight"].to(device, dtype=torch.bfloat16)
        self.q_a_norm_w = weights[f"{p}.self_attn.q_a_layernorm.weight"].to(device, dtype=torch.bfloat16)
        self.kv_a_norm_w = weights[f"{p}.self_attn.kv_a_layernorm.weight"].to(device, dtype=torch.bfloat16)

        self.q_a_proj = _DraftLinear(weights[f"{p}.self_attn.q_a_proj.weight"].to(device, dtype=torch.bfloat16), use_mxfp8)
        self.kv_a_proj = _DraftLinear(weights[f"{p}.self_attn.kv_a_proj_with_mqa.weight"].to(device, dtype=torch.bfloat16), use_mxfp8)

        qb_full = weights[f"{p}.self_attn.q_b_proj.weight"].view(self.H_tot, 192, 1536)[h0:h1].reshape(self.H_loc * 192, 1536)
        self.q_b_proj = _DraftLinear(qb_full.to(device, dtype=torch.bfloat16), use_mxfp8)

        kvb_loc = weights[f"{p}.self_attn.kv_b_proj.weight"].view(self.H_tot, 256, 512)[h0:h1].to(device, dtype=torch.bfloat16)
        self.w_uk = kvb_loc[:, :128, :].contiguous()
        self.w_uv = kvb_loc[:, 128:, :].transpose(1, 2).contiguous()

        op_loc = weights[f"{p}.self_attn.o_proj.weight"].view(7168, self.H_tot, 128)[:, h0:h1, :].reshape(7168, self.H_loc * 128)
        self.o_proj = _DraftLinear(op_loc.to(device, dtype=torch.bfloat16), use_mxfp8)

        inter_tot = weights[f"{p}.mlp.gate_proj.weight"].shape[0]
        inter_loc = inter_tot // tp_size
        i0, i1 = tp_rank * inter_loc, (tp_rank + 1) * inter_loc
        wg = weights[f"{p}.mlp.gate_proj.weight"][i0:i1]
        wu = weights[f"{p}.mlp.up_proj.weight"][i0:i1]
        self.gate_up_proj = _DraftLinear(torch.cat([wg, wu], dim=0).to(device, dtype=torch.bfloat16), use_mxfp8)
        wd = weights[f"{p}.mlp.down_proj.weight"][:, i0:i1]
        self.down_proj = _DraftLinear(wd.to(device, dtype=torch.bfloat16), use_mxfp8)
        self.inter_loc = inter_loc
        self.scale = 192.0 ** -0.5

    def project_kv(self, x: torch.Tensor, positions: torch.Tensor, rope: _YaRNRoPE) -> torch.Tensor:
        kv_a = self.kv_a_proj(x)
        kv_c = _rms_norm(kv_a[:, :512], self.kv_a_norm_w, 1e-5)
        k_pe = rope.apply(kv_a[:, 512:].unsqueeze(1), positions).squeeze(1)
        return torch.cat([kv_c, k_pe], dim=-1)

    def forward_block(
        self,
        h: torch.Tensor,
        q_pos: torch.Tensor,
        kv_ring: torch.Tensor,
        ring_meta: torch.Tensor,
        slot_idx: torch.Tensor,
        layer_idx: int,
        rope: _YaRNRoPE,
        mla_fn,
    ) -> torch.Tensor:
        k = h.shape[0]
        xn = _rms_norm(h, self.in_norm_w, 1e-5)
        q_a = _rms_norm(self.q_a_proj(xn), self.q_a_norm_w, 1e-5)
        q_b = self.q_b_proj(q_a).view(k, self.H_loc, 192)
        q_nope = q_b[:, :, :128]
        q_pe = rope.apply(q_b[:, :, 128:], q_pos)
        q_abs = torch.einsum("qhd,hdc->qhc", q_nope, self.w_uk)
        q_full = torch.cat([q_abs, q_pe], dim=-1)
        q_kv = self.project_kv(xn, q_pos, rope)
        attn_lat = mla_fn(q_full, kv_ring, q_kv, ring_meta, slot_idx, layer_idx, self.scale)
        attn_v = torch.einsum("qhc,hcd->qhd", attn_lat, self.w_uv).reshape(k, self.H_loc * 128)
        o_part = self.o_proj(attn_v)
        h = h + _tp_all_reduce(o_part, self.tp_size)
        mn = _rms_norm(h, self.post_norm_w, 1e-5)
        gu = self.gate_up_proj(mn)
        act = F.silu(gu[:, :self.inter_loc]) * gu[:, self.inter_loc:]
        d_part = self.down_proj(act)
        h = h + _tp_all_reduce(d_part, self.tp_size)
        return h


class DSparkRingEngineV3(nn.Module):
    """B45 DSpark-Block5 engine: confidence head + zero-AR INT8 Markov + 4-way Split-KV MLA + CUDA-graphed T>0."""

    def __init__(
        self,
        checkpoint_dir: str,
        target_model: nn.Module,
        k_steps: int,
        device: torch.device,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        use_local_markov: bool | None = None,
        num_mla_splits: int | None = None,
        use_mxfp8: bool | None = None,
        use_top_p: bool | None = None,
    ):
        super().__init__()
        if tp_rank is None or tp_size is None:
            try:
                from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
                tp_rank = get_tensor_model_parallel_rank()
                tp_size = get_tensor_model_parallel_world_size()
            except Exception:
                tp_rank, tp_size = 0, 1

        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.device = torch.device(device)
        self.k_steps = int(k_steps)
        self.max_ingest_t = self.k_steps + 1
        self.W = window_size()
        self.topk = draft_topk()
        self.use_mxfp8 = (quant_mode() == "mxfp8") if use_mxfp8 is None else bool(use_mxfp8)
        self.use_local_markov = local_markov_enabled() if use_local_markov is None else bool(use_local_markov)
        self.num_mla_splits = mla_num_splits() if num_mla_splits is None else int(num_mla_splits)
        self.use_top_p = top_p_triton.enabled() if use_top_p is None else bool(use_top_p)
        self.sharpen_s = top_p_triton.sharpen_factor()
        self.use_sharpen = self.sharpen_s != 1.0

        cfg = json.load(open(os.path.join(checkpoint_dir, "config.json")))
        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.mask_id = int(cfg.get("mask_token_id", 163839))
        self.markov_rank = int(cfg.get("markov_rank", 512))
        self.rope = _YaRNRoPE(cfg, self.device)

        t_lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        self._target_refs = (t_lm.model.embed_tokens, t_lm.lm_head)
        self._mask_embed = self._target_refs[0](
            torch.tensor([self.mask_id], dtype=torch.int64, device=self.device)
        ).to(torch.bfloat16).contiguous()
        self.vocab_shard = self.vocab_size // self.tp_size
        self.v0 = self.tp_rank * self.vocab_shard
        self.v1 = self.v0 + self.vocab_shard

        raw: dict[str, torch.Tensor] = {}
        for fp in sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k == "embed_tokens.weight":
                        continue
                    raw[k] = f.get_tensor(k)

        h_loc = self.hidden_size // self.tp_size
        cp_loc = raw["context_proj.weight"][self.tp_rank * h_loc:(self.tp_rank + 1) * h_loc]
        self.context_proj = _DraftLinear(cp_loc.to(self.device, dtype=torch.bfloat16), self.use_mxfp8)
        self.context_norm_w = raw["context_norm.weight"].to(self.device, dtype=torch.bfloat16)
        self.final_norm_w = raw["final_norm.weight"].to(self.device, dtype=torch.bfloat16)

        self.layers = nn.ModuleList([
            _DSparkLayer(raw, i, self.tp_rank, self.tp_size, self.use_mxfp8, self.device) for i in range(3)
        ])

        # Confidence head (unused in v2, wired here for lossless argmax-chain k* in {0..5})
        if "confidence_head.proj.weight" in raw:
            cw = raw["confidence_head.proj.weight"].float().view(-1)  # [7680]
            cb = raw["confidence_head.proj.bias"].float().view(1)     # [1]
            self.has_confidence_head = True
            self._conf_w_h = cw[:self.hidden_size].to(self.device).contiguous()
            self._conf_w_m = cw[self.hidden_size:self.hidden_size + self.markov_rank].to(self.device).contiguous()
            self._conf_b = cb.to(self.device).contiguous()
        else:
            self.has_confidence_head = False
            self._conf_w_h = torch.zeros((self.hidden_size,), dtype=torch.float32, device=self.device)
            self._conf_w_m = torch.zeros((self.markov_rank,), dtype=torch.float32, device=self.device)
            self._conf_b = torch.zeros((1,), dtype=torch.float32, device=self.device)

        # Markov head: local replicated per-row INT8 (0 ARs, ~161.25 MiB) OR sharded BF16 fallback
        if self.use_local_markov:
            self.markov_w1_q, self.markov_w1_s = quantize_int8_per_row(raw["markov_head.markov_w1.weight"], self.device)
            self.markov_w2_q, self.markov_w2_s = quantize_int8_per_row(raw["markov_head.markov_w2.weight"], self.device)
            self.markov_w1 = None
            self.markov_w2 = None
            markov_mb = (
                self.markov_w1_q.numel() + self.markov_w2_q.numel()
                + (self.markov_w1_s.numel() + self.markov_w2_s.numel()) * 4
            ) / 1048576.0
        else:
            self.markov_w1 = raw["markov_head.markov_w1.weight"][self.v0:self.v1].to(self.device, dtype=torch.bfloat16).contiguous()
            self.markov_w2 = raw["markov_head.markov_w2.weight"][self.v0:self.v1].to(self.device, dtype=torch.bfloat16).contiguous()
            self.markov_w1_q = self.markov_w1_s = self.markov_w2_q = self.markov_w2_s = None
            markov_mb = (self.markov_w1.numel() + self.markov_w2.numel()) * 2 / 1048576.0
        raw.clear()

        # Private KV ring + metadata
        self.kv_ring = torch.zeros((MAX_SLOTS, 3, self.W, 576), dtype=torch.bfloat16, device=self.device)
        self.ring_meta_gpu = torch.zeros((MAX_SLOTS, 2), dtype=torch.int32, device=self.device)
        self.slot_req_id: list[Any] = [None] * MAX_SLOTS
        self.slot_write: list[int] = [0] * MAX_SLOTS
        self.slot_pos: list[int] = [0] * MAX_SLOTS
        self.slot_len: list[int] = [0] * MAX_SLOTS
        self.slot_tick: list[int] = [0] * MAX_SLOTS
        self._tick = 0

        # Static Split-KV Ring MLA workspace (reused across all layers & graphs -> keeps graph pool tiny!)
        H_loc = self.layers[0].H_loc
        self._mla_k_pad = 16
        self._mla_q_pad = torch.zeros((self._mla_k_pad, H_loc, 576), dtype=torch.bfloat16, device=self.device)
        self._mla_qkv_pad = torch.zeros((self._mla_k_pad, 576), dtype=torch.bfloat16, device=self.device)
        self._mla_out_pad = torch.empty((self._mla_k_pad, H_loc, 512), dtype=torch.bfloat16, device=self.device)
        self._mla_part_acc = torch.empty((H_loc, self.num_mla_splits, self._mla_k_pad, 512), dtype=torch.float32, device=self.device)
        self._mla_part_m = torch.empty((H_loc, self.num_mla_splits, self._mla_k_pad), dtype=torch.float32, device=self.device)
        self._mla_part_l = torch.empty((H_loc, self.num_mla_splits, self._mla_k_pad), dtype=torch.float32, device=self.device)

        # Static graph I/O buffers (ZERO allocations during decode!)
        self._g_anchor = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_prev_tmp = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_qpos = torch.zeros((self.k_steps,), dtype=torch.int64, device=self.device)
        self._arange_k = torch.arange(0, self.k_steps, dtype=torch.int64, device=self.device)
        self._arange_t = torch.arange(0, self.max_ingest_t, dtype=torch.int64, device=self.device)
        self._g_slot_idx = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._g_in_wptr = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._g_in_pos = torch.zeros((self.max_ingest_t,), dtype=torch.int64, device=self.device)
        self._g_aux_in = torch.zeros((self.max_ingest_t, 3 * self.hidden_size), dtype=torch.bfloat16, device=self.device)

        self._g_top_vals = torch.zeros((self.k_steps, self.topk), dtype=torch.bfloat16, device=self.device)
        self._g_top_ids = torch.zeros((self.k_steps, self.topk), dtype=torch.int64, device=self.device)
        self._g_base_conf = torch.zeros((self.k_steps,), dtype=torch.float32, device=self.device)
        self._g_chain_conf = torch.ones((self.k_steps,), dtype=torch.float32, device=self.device)
        self._g_chain_ids = torch.zeros((self.k_steps,), dtype=torch.int64, device=self.device)
        self._g_draft_ids = torch.zeros((self.k_steps,), dtype=torch.int64, device=self.device)
        self._g_cand_logits = torch.zeros((self.k_steps, self.topk), dtype=torch.bfloat16, device=self.device)

        # Static buffers for CUDA-graphed T > 0 sampling
        self._g_req_idx = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_zero_idx = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_temp_1 = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._g_seed_1 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._g_top_p_1 = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._g_inv_s = top_p_triton.get_inv_s_tensor(self.device, self.sharpen_s)
        self._g_force_kmax = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._meta_pack = torch.zeros((6,), dtype=torch.int64, device=self.device)

        # Bound draft_logits cache for CUDA-graphed T > 0 (defaults to internal [1, k_steps, V] cache)
        self._internal_logits_cache: torch.Tensor | None = None
        self._bound_logits_cache: torch.Tensor | None = None
        self._bound_top_p_gpu: torch.Tensor | None = None

        self._graphs_greedy: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_prob: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_ingest: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = None
        self.graph_pool_mb: float = 0.0

        alloc_mb = sum(p.numel() * p.element_size() for p in self.parameters()) / 1048576.0
        extra_mb = (
            self.kv_ring.numel() * 2
            + self._mla_part_acc.numel() * 4
            + sum(l.w_uk.numel() * 2 + l.w_uv.numel() * 2 for l in self.layers)
        ) / 1048576.0 + markov_mb
        self.total_weight_and_buf_mb = alloc_mb + extra_mb
        log.info(
            "[k3-dspark-v3] loaded DSpark-Block5 rank %d/%d (%s, local_int8_markov=%s [%.1f MiB], mla_splits=%d, conf_head=%s, top_p=%s, W=%d x %d, k_max=%d, topk=%d): %.1f MiB/rank",
            self.tp_rank, self.tp_size, "mxfp8" if self.use_mxfp8 else "bf16",
            self.use_local_markov, markov_mb, self.num_mla_splits, self.has_confidence_head,
            self.use_top_p, self.W, MAX_SLOTS, self.k_steps, self.topk, self.total_weight_and_buf_mb,
        )

    def _ring_mla_forward(
        self,
        q_full: torch.Tensor,
        kv_ring: torch.Tensor,
        q_kv: torch.Tensor,
        ring_meta: torch.Tensor,
        slot_idx: torch.Tensor,
        layer_idx: int,
        sm_scale: float,
    ) -> torch.Tensor:
        K_act, H, _ = q_full.shape
        W = kv_ring.shape[2]
        K_pad = self._mla_k_pad
        self._mla_q_pad[:K_act].copy_(q_full)
        self._mla_qkv_pad[:K_act].copy_(q_kv)
        scale_log2 = float(sm_scale) * 1.4426950408889634

        if self.num_mla_splits <= 1:
            _dspark_ring_mla_single_kernel[(H,)](
                self._mla_q_pad, kv_ring, self._mla_qkv_pad, ring_meta, slot_idx, self._mla_out_pad,
                scale_log2,
                LAYER_IDX=layer_idx, H=H, K_ACT=K_act, K_PAD=K_pad, W=W, BN=32, num_warps=4, num_stages=2,
            )
            return self._mla_out_pad[:K_act]

        _dspark_ring_mla_split_kernel[(H, self.num_mla_splits)](
            self._mla_q_pad, kv_ring, self._mla_qkv_pad, ring_meta, slot_idx,
            self._mla_part_acc, self._mla_part_m, self._mla_part_l,
            scale_log2,
            LAYER_IDX=layer_idx, H=H, NUM_SPLITS=self.num_mla_splits,
            K_ACT=K_act, K_PAD=K_pad, W=W, BN=32, num_warps=4, num_stages=2,
        )
        d_chunk = 128
        _dspark_ring_mla_merge_kernel[(H, 512 // d_chunk)](
            self._mla_part_acc, self._mla_part_m, self._mla_part_l, self._mla_out_pad,
            H=H, NUM_SPLITS=self.num_mla_splits, K_ACT=K_act, K_PAD=K_pad, D_CHUNK=d_chunk,
            num_warps=4,
        )
        return self._mla_out_pad[:K_act]

    def _get_slot(self, req_id: Any, pos_start: int) -> int:
        self._tick += 1
        for s in range(MAX_SLOTS):
            if self.slot_req_id[s] == req_id:
                self.slot_tick[s] = self._tick
                if self.slot_pos[s] != pos_start:
                    self.slot_write[s] = 0
                    self.slot_len[s] = 0
                    self.slot_pos[s] = pos_start
                    self.ring_meta_gpu[s, 0] = 0
                    self.ring_meta_gpu[s, 1] = 0
                    stats["ring_resets"] += 1
                return s
        s = min(range(MAX_SLOTS), key=lambda i: self.slot_tick[i])
        self.slot_req_id[s] = req_id
        self.slot_write[s] = 0
        self.slot_len[s] = 0
        self.slot_pos[s] = pos_start
        self.slot_tick[s] = self._tick
        self.ring_meta_gpu[s, 0] = 0
        self.ring_meta_gpu[s, 1] = 0
        return s

    def _run_ingest_body(self, t_len: int) -> None:
        ctx_part = self.context_proj(self._g_aux_in[:t_len])
        ctx = _rms_norm(_tp_all_gather(ctx_part, dim=-1, tp_size=self.tp_size), self.context_norm_w, 1e-5)
        pos_c = self._g_in_pos[:t_len]
        for li, layer in enumerate(self.layers):
            kv_c = layer.project_kv(ctx, pos_c, self.rope).contiguous()
            _dspark_ring_write_kernel[(t_len,)](
                kv_c, self.kv_ring, self.ring_meta_gpu, self._g_slot_idx, self._g_in_wptr,
                LAYER_IDX=li, T=t_len, W=self.W, UPDATE_META=(li == 2), num_warps=4,
            )

    @torch.inference_mode()
    def ingest_aux(self, slot: int, aux3: list[torch.Tensor], pos_start: int) -> None:
        T = int(aux3[0].shape[0])
        if T <= 0:
            return
        if T <= self.max_ingest_t and T in self._graphs_ingest:
            H = self.hidden_size
            self._g_aux_in[:T, 0:H].copy_(aux3[0])
            self._g_aux_in[:T, H:2 * H].copy_(aux3[1])
            self._g_aux_in[:T, 2 * H:3 * H].copy_(aux3[2])
            torch.add(self._arange_t[:T], pos_start, out=self._g_in_pos[:T])
            self._g_slot_idx[0] = int(slot)
            self._g_in_wptr[0] = int(self.slot_write[slot])
            self._graphs_ingest[T].replay()
            self.slot_write[slot] = (self.slot_write[slot] + T) & (self.W - 1)
            self.slot_len[slot] = min(self.slot_len[slot] + T, self.W)
            self.slot_pos[slot] = pos_start + T
            stats["ingest_graph_replays"] += 1
            return

        if T > self.W:
            off = T - self.W
            aux3 = [a[off:] for a in aux3]
            pos_start += off
            T = self.W
        cat = torch.cat(aux3, dim=-1)
        w_ptr = self.slot_write[slot]
        cur_len = self.slot_len[slot]
        W = self.W
        for c0 in range(0, T, 1024):
            c1 = min(c0 + 1024, T)
            ct = c1 - c0
            ctx_part = self.context_proj(cat[c0:c1])
            ctx = _rms_norm(_tp_all_gather(ctx_part, dim=-1, tp_size=self.tp_size), self.context_norm_w, 1e-5)
            pos_c = torch.arange(pos_start + c0, pos_start + c1, dtype=torch.int64, device=self.device)
            end_ptr = w_ptr + ct
            for li, layer in enumerate(self.layers):
                kv_c = layer.project_kv(ctx, pos_c, self.rope)
                if end_ptr <= W:
                    self.kv_ring[slot, li, w_ptr:end_ptr].copy_(kv_c)
                else:
                    first = W - w_ptr
                    self.kv_ring[slot, li, w_ptr:W].copy_(kv_c[:first])
                    self.kv_ring[slot, li, 0:ct - first].copy_(kv_c[first:])
            w_ptr = end_ptr & (W - 1)
            cur_len = min(cur_len + ct, W)

        self.slot_write[slot] = w_ptr
        self.slot_len[slot] = cur_len
        self.slot_pos[slot] = pos_start + T
        ring_start = (w_ptr - cur_len) & (W - 1)
        self.ring_meta_gpu[slot, 0] = ring_start
        self.ring_meta_gpu[slot, 1] = cur_len

    def _run_backbone_and_topk(self, k_act: int) -> None:
        target_embed, target_lm_head = self._target_refs
        h = self._mask_embed.expand(k_act, -1).clone()
        h[0:1].copy_(target_embed(self._g_anchor).to(torch.bfloat16))
        qpos = self._g_qpos[:k_act]
        for li, layer in enumerate(self.layers):
            h = layer.forward_block(
                h, qpos, self.kv_ring, self.ring_meta_gpu, self._g_slot_idx, li, self.rope, self._ring_mla_forward
            )
        head_h = _rms_norm(h, self.final_norm_w, 1e-5)
        if self.has_confidence_head:
            # Split linear: base_conf = head_h @ conf_w_h + conf_b (eliminates [k, 7680] concat!)
            bc = torch.mv(head_h.float(), self._conf_w_h) + self._conf_b
            self._g_base_conf[:k_act].copy_(bc)
        if hasattr(target_lm_head, "quant_method"):
            local_lg = target_lm_head.quant_method.apply(target_lm_head, head_h)
        else:
            local_lg = F.linear(head_h, target_lm_head.weight)
        local_lg = local_lg[:, :self.vocab_shard].to(torch.bfloat16)
        top_vals, top_ids = _topk_gather_tp(local_lg, self.topk, self.tp_size, self.vocab_shard)
        self._g_top_vals[:k_act].copy_(top_vals)
        self._g_top_ids[:k_act].copy_(top_ids)

    def _markov_sharded_step(
        self, prev: torch.Tensor, top_vals_i: torch.Tensor, top_ids_i: torch.Tensor, step_i: int, write_conf: bool
    ) -> torch.Tensor:
        in_w1 = (prev >= self.v0) & (prev < self.v1)
        idx1 = (prev - self.v0).clamp(0, self.vocab_shard - 1)
        emb_loc = torch.where(
            in_w1[:, None], self.markov_w1[idx1], torch.zeros((1, self.markov_rank), dtype=torch.bfloat16, device=self.device)
        )
        emb = _tp_all_reduce(emb_loc, self.tp_size)[0].float()
        if write_conf and self.has_confidence_head:
            c = torch.sigmoid(self._g_base_conf[step_i] + torch.dot(emb, self._conf_w_m))
            self._g_chain_conf[step_i].copy_(c)
        in_w2 = (top_ids_i >= self.v0) & (top_ids_i < self.v1)
        idx2 = (top_ids_i - self.v0).clamp(0, self.vocab_shard - 1)
        dots_loc = torch.where(
            in_w2, self.markov_w2[idx2].float() @ emb, torch.zeros((self.topk,), dtype=torch.float32, device=self.device)
        )
        dots = _tp_all_reduce(dots_loc, self.tp_size)
        return (top_vals_i.float() + dots).to(torch.bfloat16)

    def _run_argmax_chain_and_conf(self, k_act: int, *, write_all_logits: bool = True, write_step0_logits: bool = False) -> None:
        """Compute argmax-chain draft ids AND exact lossless confidences c_0..c_{k_act-1} (BEFORE sampling)."""
        if k_act < self.k_steps:
            self._g_chain_conf[k_act:].zero_()
        if self.use_local_markov:
            bk = 64 if self.topk >= 64 else 32
            nw = 8 if bk == 64 else 4
            _markov_int8_chain_kernel[(1,)](
                self._g_anchor,
                self.markov_w1_q, self.markov_w1_s,
                self.markov_w2_q, self.markov_w2_s,
                self._g_top_vals, self._g_top_ids, self.topk,
                self._conf_w_m, self._g_base_conf,
                self._g_chain_conf, self._g_chain_ids, self._g_cand_logits,
                self.vocab_size,
                K_ACT=k_act, K=self.topk, R=self.markov_rank, BLOCK_K=bk,
                COMPUTE_CONF=self.has_confidence_head,
                WRITE_ALL_LOGITS=write_all_logits,
                WRITE_STEP0_LOGITS=write_step0_logits,
                num_warps=nw,
            )
            return

        prev = self._g_anchor
        for i in range(k_act):
            clg = self._markov_sharded_step(prev, self._g_top_vals[i], self._g_top_ids[i], i, write_conf=True)
            if write_all_logits or (write_step0_logits and i == 0):
                self._g_cand_logits[i].copy_(clg)
            best_j = clg.argmax(dim=-1, keepdim=True)
            tok = self._g_top_ids[i].gather(0, best_j)
            self._g_chain_ids[i].copy_(tok[0])
            prev = tok

    def _run_greedy_step_body(self, k_act: int) -> None:
        self._run_backbone_and_topk(k_act)
        self._run_argmax_chain_and_conf(k_act, write_all_logits=True, write_step0_logits=False)
        self._g_draft_ids[:k_act].copy_(self._g_chain_ids[:k_act])

    def _run_prob_step_body(self, k_act: int, logits_cache: torch.Tensor | None) -> None:
        """Full T > 0 graph body: backbone -> argmax-chain confidences -> Markov + top_p_triton + Gumbel."""
        self._run_backbone_and_topk(k_act)
        # 1. Deterministic argmax-chain confidences c_0..c_{k_act-1} computed STRICTLY BEFORE stochastic sampling!
        #    Also computes step-0 candidate logits `_g_cand_logits[0]` (shared anchor token -> saves 1 launch!).
        self._run_argmax_chain_and_conf(k_act, write_all_logits=False, write_step0_logits=True)

        has_cache = logits_cache is not None
        if has_cache:
            _clear_logits_cache_kernel[(k_act, triton.cdiv(self.vocab_size, 4096))](
                logits_cache,
                logits_cache.stride(0),
                logits_cache.stride(1),
                self._g_req_idx,
                self.vocab_size,
                BLOCK=4096,
                num_warps=8,
            )
            cache_arg = logits_cache
            cs0, cs1 = logits_cache.stride(0), logits_cache.stride(1)
        else:
            cache_arg = self._g_cand_logits
            cs0, cs1 = 0, 0

        block_k_sample = triton.next_power_of_2(self.topk)
        for i in range(k_act):
            if i > 0:
                if self.use_local_markov:
                    _markov_int8_step_kernel[(triton.cdiv(self.topk, 16),)](
                        self._g_prev_tmp,
                        self.markov_w1_q, self.markov_w1_s,
                        self.markov_w2_q, self.markov_w2_s,
                        self._g_top_vals[i], self._g_top_ids[i],
                        self._g_cand_logits[i],
                        self._conf_w_m, self._g_base_conf[i:i + 1], self._g_chain_conf[i:i + 1],
                        self.vocab_size,
                        K=self.topk, R=self.markov_rank, BLOCK_K=16,
                        COMPUTE_CONF=False,
                        num_warps=4,
                    )
                else:
                    clg = self._markov_sharded_step(
                        self._g_prev_tmp, self._g_top_vals[i], self._g_top_ids[i], i, write_conf=False
                    )
                    self._g_cand_logits[i].copy_(clg)

            # 2. Patch-024 lossless 1-launch Triton bisection top_p (+ optional sharpening) on compact [1, K]
            if self.use_top_p or self.use_sharpen:
                top_p_triton.apply_draft_top_p_compact(
                    self._g_cand_logits[i:i + 1],
                    self._g_zero_idx,
                    self._g_temp_1,
                    self._g_top_p_1,
                    self._g_inv_s,
                    enable_top_p=self.use_top_p,
                    enable_sharpen=self.use_sharpen,
                )

            # 3. 1-launch exact vLLM Gumbel-max sampling + sparse scatter to draft_logits_buf
            _gumbel_topk_sample_kernel[(1,)](
                self._g_cand_logits[i],
                self._g_top_ids[i],
                self._g_temp_1,
                self._g_seed_1,
                self._g_qpos[i:i + 1],
                self._g_req_idx,
                cache_arg,
                cs0,
                cs1,
                self._g_draft_ids[i:i + 1],
                self._g_prev_tmp,
                COL=i,
                K=self.topk,
                BLOCK=block_k_sample,
                HAS_CACHE=has_cache,
                num_warps=4,
            )

    @torch.inference_mode()
    def capture_graphs(self, draft_logits_buf: torch.Tensor | None = None) -> None:
        """Capture slot-indexed ingest (T=1..k+1) + greedy & T>0 prob (k=1..k_steps) CUDA graphs ONCE."""
        if self._graphs_greedy:
            return
        try:
            from vllm.distributed import parallel_state as ps
            use_dist_gc = ps.model_parallel_is_initialized() and self.tp_size > 1
        except Exception:
            ps = None
            use_dist_gc = False

        if draft_logits_buf is not None:
            self._bound_logits_cache = draft_logits_buf
        elif probabilistic_enabled():
            if self._internal_logits_cache is None:
                self._internal_logits_cache = torch.full(
                    (1, self.k_steps, self.vocab_size), float("-inf"), dtype=torch.bfloat16, device=self.device
                )
            self._bound_logits_cache = self._internal_logits_cache
        else:
            self._bound_logits_cache = None

        self._g_anchor.zero_()
        self._g_prev_tmp.zero_()
        self._g_qpos.copy_(self._arange_k)
        self._g_in_pos.copy_(self._arange_t)
        self._g_slot_idx.zero_()
        self._g_in_wptr.zero_()
        self._g_req_idx.zero_()
        self._g_temp_1.fill_(1.0)
        self._g_seed_1.fill_(42)
        self._g_top_p_1.fill_(0.95)
        saved_meta = self.ring_meta_gpu.clone()
        self.ring_meta_gpu[0, 0] = 0
        self.ring_meta_gpu[0, 1] = 64

        # Warmup eager for every T and k so Triton/Marlin kernels JIT-compile BEFORE graph capture
        for t in range(1, self.max_ingest_t + 1):
            self._run_ingest_body(t)
        self.ring_meta_gpu[0, 0] = 0
        self.ring_meta_gpu[0, 1] = 64
        for k in range(1, self.k_steps + 1):
            self._run_greedy_step_body(k)
            self._run_prob_step_body(k, self._bound_logits_cache)
        torch.cuda.synchronize(self.device)
        mem_before = torch.cuda.memory_allocated(self.device)

        def _capture_all(stream_arg=None):
            pool = torch.cuda.graph_pool_handle()
            self._graph_pool = pool
            for t in range(1, self.max_ingest_t + 1):
                g_in = torch.cuda.CUDAGraph()
                ctx = torch.cuda.graph(g_in, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_in, pool=pool)
                with ctx:
                    self._run_ingest_body(t)
                self._graphs_ingest[t] = g_in
            self.ring_meta_gpu[0, 0] = 0
            self.ring_meta_gpu[0, 1] = 64
            for k in range(1, self.k_steps + 1):
                g_gr = torch.cuda.CUDAGraph()
                ctx_gr = torch.cuda.graph(g_gr, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_gr, pool=pool)
                with ctx_gr:
                    self._run_greedy_step_body(k)
                self._graphs_greedy[k] = g_gr

                g_pr = torch.cuda.CUDAGraph()
                ctx_pr = torch.cuda.graph(g_pr, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_pr, pool=pool)
                with ctx_pr:
                    self._run_prob_step_body(k, self._bound_logits_cache)
                self._graphs_prob[k] = g_pr

        if use_dist_gc and ps is not None:
            with ps.graph_capture(self.device) as gc_ctx:
                _capture_all(gc_ctx.stream)
        else:
            _capture_all(None)

        self.ring_meta_gpu.copy_(saved_meta)
        torch.cuda.synchronize(self.device)
        mem_after = torch.cuda.memory_allocated(self.device)
        self.graph_pool_mb = max(0.0, (mem_after - mem_before) / 1048576.0)
        log.info(
            "[k3-dspark-v3] captured CUDA graphs: ingest T=1..%d, greedy k=1..%d, prob(top_p+gumbel) k=1..%d (pool=+%.2f MiB, dist=%s)",
            self.max_ingest_t, self.k_steps, self.k_steps, self.graph_pool_mb, use_dist_gc,
        )

    @torch.inference_mode()
    def draft_single(
        self,
        slot: int,
        anchor_token: torch.Tensor,
        query_pos0: int,
        idx_map: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_logits_buf: torch.Tensor | None,
        is_greedy: bool,
        k_use: int,
        top_p: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft `k_use` tokens (1 <= k_use <= k_steps) for single request in `slot`.

        Returns `(draft_ids [k_use] int64, chain_conf [k_steps] fp32)`.
        """
        self._g_anchor[0] = anchor_token.reshape(-1)[0].to(torch.int64)
        torch.add(self._arange_k[:k_use], query_pos0, out=self._g_qpos[:k_use])
        self._g_slot_idx[0] = int(slot)

        if is_greedy:
            g_gr = self._graphs_greedy.get(k_use)
            if g_gr is not None:
                g_gr.replay()
                stats["greedy_graph_replays"] += 1
            else:
                self._run_greedy_step_body(k_use)
            return self._g_draft_ids[:k_use], self._g_chain_conf

        # Stage scalar sampling params on GPU (1 thread, zero CPU sync!)
        self._g_req_idx.copy_(idx_map.reshape(-1)[:1].to(torch.int64))
        has_tp = top_p is not None
        _stage_prob_scalars_kernel[(1,)](
            self._g_req_idx,
            temperature,
            seeds,
            top_p if has_tp else temperature,
            self._g_temp_1,
            self._g_seed_1,
            self._g_top_p_1,
            HAS_TOP_P=has_tp,
            num_warps=1,
        )

        g_pr = self._graphs_prob.get(k_use)
        can_replay = g_pr is not None and (
            draft_logits_buf is self._bound_logits_cache
            or (draft_logits_buf is None and self._bound_logits_cache is None)
        )
        if can_replay:
            g_pr.replay()
            stats["prob_graph_replays"] += 1
        elif g_pr is not None and self._bound_logits_cache is self._internal_logits_cache and draft_logits_buf is not None:
            # Captured on internal 1-row cache; copy into caller's draft_logits_buf[req_idx]
            req_i = int(self._g_req_idx.item())
            self._g_req_idx.zero_()
            g_pr.replay()
            stats["prob_graph_replays"] += 1
            draft_logits_buf[req_i, :k_use].copy_(self._internal_logits_cache[0, :k_use])
        else:
            self._run_prob_step_body(k_use, draft_logits_buf)
        return self._g_draft_ids[:k_use], self._g_chain_conf

    @torch.inference_mode()
    def draft_suffix_hybrid(
        self,
        slot: int,
        anchor_token: torch.Tensor,
        prefix_tokens: list[int],
        query_pos0: int,
        idx_map: torch.Tensor,
        req_idx: int,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_logits_buf: torch.Tensor | None,
        is_greedy: bool,
        k_use: int,
        top_p: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """B46 Lossless Suffix-Prefix + DSpark-Tail Hybrid splice (`K3_SPEC_SUFFIX_HYBRID=1`).

        Keeps exact suffix match tokens `prefix_tokens[0..m-1]` (one-hot in `draft_logits_buf` for
        100% lossless T > 0 verification) and runs DSpark backbone + Markov continuation starting
        from `prefix_tokens[m-1]` to fill positions `m..k_use-1` with exact candidate logits.
        """
        m = len(prefix_tokens)
        assert 1 <= m < k_use <= self.k_steps
        self._g_anchor[0] = anchor_token.reshape(-1)[0].to(torch.int64)
        torch.add(self._arange_k[:k_use], query_pos0, out=self._g_qpos[:k_use])
        self._g_slot_idx[0] = int(slot)

        # Run DSpark backbone + top-k over all k_use positions
        self._run_backbone_and_topk(k_use)
        if k_use < self.k_steps:
            self._g_chain_conf[k_use:].zero_()

        # Fill exact suffix prefix [0..m-1] with confidence 1.0
        for i, tok_i in enumerate(prefix_tokens):
            self._g_draft_ids[i] = int(tok_i)
            self._g_chain_conf[i] = 1.0

        has_cache = (not is_greedy) and (draft_logits_buf is not None)
        if not is_greedy:
            self._g_req_idx.copy_(idx_map.reshape(-1)[:1].to(torch.int64))
            has_tp = top_p is not None
            _stage_prob_scalars_kernel[(1,)](
                self._g_req_idx,
                temperature,
                seeds,
                top_p if has_tp else temperature,
                self._g_temp_1,
                self._g_seed_1,
                self._g_top_p_1,
                HAS_TOP_P=has_tp,
                num_warps=1,
            )
            if has_cache:
                _clear_logits_cache_kernel[(k_use, triton.cdiv(self.vocab_size, 4096))](
                    draft_logits_buf,
                    draft_logits_buf.stride(0),
                    draft_logits_buf.stride(1),
                    self._g_req_idx,
                    self.vocab_size,
                    BLOCK=4096,
                    num_warps=8,
                )
                for i, tok_i in enumerate(prefix_tokens):
                    if 0 <= tok_i < self.vocab_size:
                        draft_logits_buf[req_idx, i, tok_i] = 0.0
                cache_arg = draft_logits_buf
                cs0, cs1 = draft_logits_buf.stride(0), draft_logits_buf.stride(1)
            else:
                cache_arg = self._g_cand_logits
                cs0, cs1 = 0, 0
        else:
            cache_arg = self._g_cand_logits
            cs0, cs1 = 0, 0

        # Continue Markov chain from the last exact suffix token `prefix_tokens[m - 1]`
        self._g_prev_tmp[0] = int(prefix_tokens[m - 1])
        block_k_sample = triton.next_power_of_2(self.topk)
        for i in range(m, k_use):
            if self.use_local_markov:
                _markov_int8_step_kernel[(triton.cdiv(self.topk, 16),)](
                    self._g_prev_tmp,
                    self.markov_w1_q, self.markov_w1_s,
                    self.markov_w2_q, self.markov_w2_s,
                    self._g_top_vals[i], self._g_top_ids[i],
                    self._g_cand_logits[i],
                    self._conf_w_m, self._g_base_conf[i:i + 1], self._g_chain_conf[i:i + 1],
                    self.vocab_size,
                    K=self.topk, R=self.markov_rank, BLOCK_K=16,
                    COMPUTE_CONF=self.has_confidence_head,
                    num_warps=4,
                )
            else:
                clg = self._markov_sharded_step(
                    self._g_prev_tmp, self._g_top_vals[i], self._g_top_ids[i], i, write_conf=True
                )
                self._g_cand_logits[i].copy_(clg)

            if is_greedy:
                best_j = self._g_cand_logits[i].argmax(dim=-1, keepdim=True)
                tok = self._g_top_ids[i].gather(0, best_j)
                self._g_draft_ids[i].copy_(tok[0])
                self._g_prev_tmp[0].copy_(tok[0])
            else:
                if self.use_top_p or self.use_sharpen:
                    top_p_triton.apply_draft_top_p_compact(
                        self._g_cand_logits[i:i + 1],
                        self._g_zero_idx,
                        self._g_temp_1,
                        self._g_top_p_1,
                        self._g_inv_s,
                        enable_top_p=self.use_top_p,
                        enable_sharpen=self.use_sharpen,
                    )
                _gumbel_topk_sample_kernel[(1,)](
                    self._g_cand_logits[i],
                    self._g_top_ids[i],
                    self._g_temp_1,
                    self._g_seed_1,
                    self._g_qpos[i:i + 1],
                    self._g_req_idx,
                    cache_arg,
                    cs0,
                    cs1,
                    self._g_draft_ids[i:i + 1],
                    self._g_prev_tmp,
                    COL=i,
                    K=self.topk,
                    BLOCK=block_k_sample,
                    HAS_CACHE=has_cache,
                    num_warps=4,
                )
        return self._g_draft_ids[:k_use], self._g_chain_conf


def install() -> bool:
    global _installed
    if _installed:
        return True

    os.environ["VLLM_KIMI_K3_AUX_ATTN_RES_STREAM"] = "0"

    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu.spec_decode.eagle import eagle3_utils as e3_mod
    from vllm.v1.worker.gpu.spec_decode.ngram import speculator as ng_mod

    _ORIG["requires_aux"] = e3_mod.requires_aux_hidden_states

    def _requires_aux_wrapper(speculative_config):
        if speculative_config is not None:
            return True
        return _ORIG["requires_aux"](speculative_config)

    e3_mod.requires_aux_hidden_states = _requires_aux_wrapper
    mr_mod.requires_aux_hidden_states = _requires_aux_wrapper

    _ORIG["set_aux_layers"] = e3_mod.set_eagle3_aux_hidden_state_layers

    def _set_aux_layers_wrapper(model, spec_config):
        if hasattr(model, "set_aux_hidden_state_layers"):
            model.set_aux_hidden_state_layers(AUX_LAYERS)
        else:
            lm = model.get_language_model() if hasattr(model, "get_language_model") else model
            if hasattr(lm, "set_aux_hidden_state_layers"):
                lm.set_aux_hidden_state_layers(AUX_LAYERS)
            else:
                lm.model._set_aux_hidden_state_layers(AUX_LAYERS)
        log.info("[k3-dspark-v3] configured Kimi-K3 aux_hidden_state_layers=%s (prefix_only)", AUX_LAYERS)

    e3_mod.set_eagle3_aux_hidden_state_layers = _set_aux_layers_wrapper
    mr_mod.set_eagle3_aux_hidden_state_layers = _set_aux_layers_wrapper

    _ORIG["load_model"] = mr_mod.GPUModelRunner.load_model

    def _load_model_wrapper(self, *args, **kwargs):
        global _ENGINE
        ret = _ORIG["load_model"](self, *args, **kwargs)
        self.use_aux_hidden_state_outputs = True
        k_steps = int(self.speculative_config.num_speculative_tokens)
        _ENGINE = DSparkRingEngineV3(model_path(), self.model, k_steps, self.device)
        if getattr(self, "sampler", None) is not None and getattr(self.sampler, "sampling_states", None) is not None:
            _ENGINE._bound_top_p_gpu = self.sampler.sampling_states.top_p.gpu
        return ret

    mr_mod.GPUModelRunner.load_model = _load_model_wrapper

    _ORIG["ng_init"] = ng_mod.NgramGPUSpeculator.__init__

    def _ng_init_wrapper(self, vllm_config, device, req_states):
        _ORIG["ng_init"](self, vllm_config, device, req_states)
        self.draft_token_confidence_probs = torch.ones(
            (self.max_num_reqs, self.num_speculative_steps), dtype=torch.float32, device=device
        )
        self.use_confidence_head = True
        if probabilistic_enabled():
            V = int(vllm_config.model_config.get_vocab_size())
            self.draft_logits = torch.full(
                (self.max_num_reqs, self.num_speculative_steps, V),
                float("-inf"),
                dtype=torch.bfloat16,
                device=device,
            )
            log.info("[k3-dspark-v3] allocated draft_logits %s bf16 (%.2f MiB)",
                     tuple(self.draft_logits.shape), self.draft_logits.numel() * 2 / 1048576.0)
        else:
            self.draft_logits = None

    ng_mod.NgramGPUSpeculator.__init__ = _ng_init_wrapper

    _ORIG["ng_capture"] = ng_mod.NgramGPUSpeculator.capture

    def _ng_capture_wrapper(self):
        ret = _ORIG["ng_capture"](self)
        if _ENGINE is not None:
            _ENGINE.capture_graphs(draft_logits_buf=getattr(self, "draft_logits", None))
        return ret

    ng_mod.NgramGPUSpeculator.capture = _ng_capture_wrapper

    # Keep top_p pointer synchronized from sampler.sampling_states before propose
    if hasattr(mr_mod.GPUModelRunner, "sample_tokens"):
        _ORIG["sample_tokens"] = mr_mod.GPUModelRunner.sample_tokens

        def _sample_tokens_wrapper(self, grammar_output):
            if _ENGINE is not None and getattr(self, "sampler", None) is not None:
                ss = getattr(self.sampler, "sampling_states", None)
                if ss is not None:
                    _ENGINE._bound_top_p_gpu = ss.top_p.gpu
            return _ORIG["sample_tokens"](self, grammar_output)

        mr_mod.GPUModelRunner.sample_tokens = _sample_tokens_wrapper

    _ORIG["ng_propose"] = ng_mod.NgramGPUSpeculator.propose

    @torch.inference_mode()
    def _dspark_propose_wrapper(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ):
        drafts = _ORIG["ng_propose"](
            self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
            aux_hidden_states, num_sampled, num_rejected, last_sampled,
            next_prefill_tokens, temperature, seeds, dp_sync_state=dp_sync_state,
            dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs, is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        eng = _ENGINE
        num_reqs = int(input_batch.num_reqs)
        if eng is None or dummy_run or is_profile or aux_hidden_states is None or num_reqs != 1:
            return drafts

        req_idx = int(input_batch.idx_mapping_np[0])
        req_id = self.req_states.index_to_req_id.get(req_idx, req_idx)
        num_sched = int(input_batch.num_scheduled_tokens[0])
        prompt_len = int(self.req_states.prefill_len.np[req_idx])

        # SINGLE batched 6-int GPU->CPU copy
        mp = eng._meta_pack
        mp[0] = input_batch.positions[0].to(torch.int64)
        mp[1] = num_sampled[0].to(torch.int64)
        mp[2] = num_rejected[0].to(torch.int64)
        mp[3] = self.scratch[0].max().to(torch.int64)
        mp[4] = (temperature[req_idx] <= 1e-5).to(torch.int64)
        suf_gpu = getattr(self, "_k3_suffix_hit_gpu", None)
        if suf_gpu is not None:
            mp[5] = suf_gpu.to(torch.int64)
        else:
            mp[5] = 1 if bool(getattr(self, "_k3_suffix_overrode_0", False)) else 0
        pos_start, n_samp, n_rej, sc_max, is_greedy_i, ring_hit_i = mp.cpu().tolist()
        is_greedy = bool(is_greedy_i)
        ring_hit = bool(ring_hit_i)

        n_accept_in = num_sched - n_rej
        pos_end = pos_start + n_accept_in

        if n_samp == 0 and pos_end <= prompt_len - eng.W:
            stats["prefill_chunks_skipped"] += 1
            return drafts

        slot = eng._get_slot(req_id, pos_start)
        if n_accept_in > 0:
            take_lo = 0
            if n_samp == 0 and pos_start < prompt_len - eng.W:
                take_lo = max(0, (prompt_len - eng.W) - pos_start)
                eng.slot_pos[slot] = pos_start + take_lo
            aux_slice = [a[take_lo:n_accept_in] for a in aux_hidden_states]
            eng.ingest_aux(slot, aux_slice, pos_start + take_lo)
            if num_sched > 8:
                stats["prefill_chunks_projected"] += 1

        if n_samp == 0:
            return drafts

        # Update rolling Dinkelbach average-reward slope rho from realized step counts (already synced in meta_pack!)
        if masked_verify.is_active() and num_sched <= eng.k_steps + 1:
            masked_verify.observe_step(n_samp, max(0, num_sched - 1), ctx_len=pos_end)

        k_use = eng.k_steps if num_speculative_tokens is None else min(int(num_speculative_tokens), eng.k_steps)
        if k_use <= 0:
            drafts[0, :].fill_(-1)
            return drafts

        hybrid_on = suffix_proposer.hybrid_enabled()
        default_copy_min = str(suffix_proposer.suffix_min_n(3, 8)) if hybrid_on else "6"
        copy_min_n = int(os.environ.get("K3_DSPARK_COPY_MIN_N", default_copy_min))
        ngram_hit = False
        if not dspark_only():
            in_prompt_n = ((sc_max - 1) // (self.max_model_len + 1)) if sc_max > 0 else 0
            ngram_hit = (in_prompt_n >= copy_min_n) or ring_hit

        idx_map_1 = input_batch.idx_mapping[:1]
        if ngram_hit:
            if k_use < eng.k_steps:
                drafts[0, k_use:].fill_(-1)
            d_host = drafts[0, :k_use].cpu().tolist() if (hybrid_on or ((not is_greedy) and self.draft_logits is not None)) else None
            if hybrid_on and d_host is not None:
                valid_prefix: list[int] = []
                for tok_i in d_host:
                    if 0 <= tok_i < eng.vocab_size:
                        valid_prefix.append(int(tok_i))
                    else:
                        break
                if len(valid_prefix) == 0:
                    # Sentinel/media-pad only -> fall through to pure DSpark!
                    ngram_hit = False
                elif len(valid_prefix) < k_use:
                    # Partial suffix match (1 <= m < k_use): splice exact suffix prefix + DSpark Markov tail!
                    anchor_tok = last_sampled.view(-1)[req_idx:req_idx + 1]
                    d_ids, chain_conf = eng.draft_suffix_hybrid(
                        slot=slot,
                        anchor_token=anchor_tok,
                        prefix_tokens=valid_prefix,
                        query_pos0=pos_end,
                        idx_map=idx_map_1,
                        req_idx=req_idx,
                        temperature=temperature,
                        seeds=seeds,
                        draft_logits_buf=self.draft_logits,
                        is_greedy=is_greedy,
                        k_use=k_use,
                        top_p=eng._bound_top_p_gpu,
                    )
                    drafts[0, :k_use].copy_(d_ids)
                    self.draft_token_confidence_probs[req_idx].copy_(chain_conf)
                    stats["suffix_hybrid_splices"] += 1
                    stats["conf_steps"] += 1
                    if masked_verify.is_active():
                        eng._g_force_kmax.zero_()
                        masked_verify.after_propose(
                            chain_conf.unsqueeze(0),
                            idx_map_1,
                            ctx_len=pos_end,
                            k_cap=k_use,
                            force_kmax_gpu=eng._g_force_kmax,
                        )
                    return drafts
        if ngram_hit:
            stats["ngram_bypass_steps"] += 1
            if (not is_greedy) and self.draft_logits is not None:
                if d_host is None:
                    d_host = drafts[0, :k_use].cpu().tolist()
                for i, tok_i in enumerate(d_host):
                    row = self.draft_logits[req_idx, i]
                    row.fill_(float("-inf"))
                    if 0 <= tok_i < eng.vocab_size:
                        row[tok_i] = 0.0
            # CopyIndex / Session-Ring hit -> full confidence (override cap to k_max!)
            self.draft_token_confidence_probs[req_idx, :k_use].fill_(1.0)
            if masked_verify.is_active():
                eng._g_force_kmax.fill_(1)
                masked_verify.after_propose(
                    self.draft_token_confidence_probs[req_idx:req_idx + 1],
                    idx_map_1,
                    ctx_len=pos_end,
                    k_cap=k_use,
                    force_kmax_gpu=eng._g_force_kmax,
                )
            return drafts

        anchor_tok = last_sampled.view(-1)[req_idx:req_idx + 1]
        d_ids, chain_conf = eng.draft_single(
            slot=slot,
            anchor_token=anchor_tok,
            query_pos0=pos_end,
            idx_map=idx_map_1,
            temperature=temperature,
            seeds=seeds,
            draft_logits_buf=self.draft_logits,
            is_greedy=is_greedy,
            k_use=k_use,
            top_p=eng._bound_top_p_gpu,
        )
        drafts[0, :k_use].copy_(d_ids)
        if k_use < eng.k_steps:
            drafts[0, k_use:].fill_(-1)
        self.draft_token_confidence_probs[req_idx].copy_(chain_conf)
        stats["dspark_steps"] += 1
        stats["conf_steps"] += 1

        # Zero-CPU-sync GPU masked verification cap (for async scheduling or k* < M_graph)
        if masked_verify.is_active():
            eng._g_force_kmax.zero_()
            masked_verify.after_propose(
                chain_conf.unsqueeze(0),
                idx_map_1,
                ctx_len=pos_end,
                k_cap=k_use,
                force_kmax_gpu=eng._g_force_kmax,
            )

        # Optional in-process Scheduler confidence handoff when K3_DSPARK_CONF_DYNK=1 (no sync when off)
        if sched_depth.conf_dynk_enabled() and not masked_verify.is_active():
            _LATEST_CONFS[req_id] = chain_conf[:k_use].detach().cpu().tolist()
            if len(_LATEST_CONFS) > 16:
                _LATEST_CONFS.pop(next(iter(_LATEST_CONFS)))

        return drafts

    ng_mod.NgramGPUSpeculator.propose = _dspark_propose_wrapper
    _installed = True
    log.info(
        "[k3-dspark-v3] installed DSpark-Block5 v3 (model=%s, quant=%s, local_int8_markov=%s, mla_splits=%d, top_p=%s, masked_verify=%s, conf_dynk=%s, W=%d, topk=%d)",
        model_path(), quant_mode(), local_markov_enabled(), mla_num_splits(),
        top_p_triton.enabled(), masked_verify.enabled(), sched_depth.conf_dynk_enabled(),
        window_size(), draft_topk(),
    )
    return True
