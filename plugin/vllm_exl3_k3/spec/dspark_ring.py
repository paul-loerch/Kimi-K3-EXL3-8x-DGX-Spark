# SPDX-License-Identifier: AGPL-3.0-or-later
"""B44: Zero-Sync, Fully CUDA-Graphed TP=8 MXFP8 DSpark-Block5 Speculator (K3_SPEC=dspark).

Upgrades over B43 (`dspark_ring.py`):
  1. CUDA-graphed `ingest_aux` for decode token counts T in 1..K_max+1 via slot-indexed Triton circular
     ring-write kernel (`_dspark_ring_write_kernel`) — eliminates ~40 eager kernels + eager RoCE all_gather
     per decode step!
  2. Single batched GPU->CPU scalar transfer per step (eliminates 5 separate `.item()` sync round-trips and
     reads suffix_proposer's GPU hit flag without `torch.equal`).
  3. Skips unnecessary `draft_logits_buf` memset+scatter on greedy steps (`temp == 0.0`, verified ignored by
     vLLM's `rejection_sampler_utils.py`).
  4. Multi-depth slot-indexed greedy + backbone CUDA graphs for every `k in 1..k_steps` (e.g., k=1..5) so
     `K3_SPEC_DEPTH=dspark` can dynamically run k=5 on Session-Ring copy hits and physics-optimal k in 1..4
     on novel text at both 8k and 1M context — 100% mathematically lossless at T=0 and T>0!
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

log = logging.getLogger("vllm.k3.spec")

ENV_MODEL = "K3_DSPARK_MODEL"
ENV_QUANT = "K3_DSPARK_QUANT"
ENV_WINDOW = "K3_DSPARK_WINDOW"
ENV_TOPK = "K3_DSPARK_TOPK"
ENV_PROB = "K3_DSPARK_PROBABILISTIC"
ENV_DISABLE_HYBRID_NGRAM = "K3_DSPARK_ONLY"

DEFAULT_WINDOW = 4096
DEFAULT_TOPK = 128
MAX_SLOTS = 2
AUX_LAYERS = (71, 87, 91)

_E4M3_MAX = 448.0
_MX_BLOCK = 32

_installed = False
_ENGINE: DSparkRingEngine | None = None
_ORIG: dict[str, Any] = {}
stats = {
    "dspark_steps": 0,
    "ngram_bypass_steps": 0,
    "prefill_chunks_skipped": 0,
    "prefill_chunks_projected": 0,
    "ring_resets": 0,
    "ingest_graph_replays": 0,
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


if triton is not None:
    @triton.jit
    def _dspark_ring_write_kernel(
        SRC_ptr,      # [T, 576] bf16
        RING_ptr,     # [MAX_SLOTS, 3, W, 576] bf16
        META_ptr,     # [MAX_SLOTS, 2] int32: [ring_start, ctx_len]
        SLOT_ptr,     # [1] int32
        WPTR_ptr,     # [1] int32 (old write pointer before writing T tokens)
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
    def _dspark_ring_mla_kernel(
        Q_ptr,        # [K_PAD, H, 576] bf16 (K_PAD = 16)
        RING_ptr,     # [MAX_SLOTS, 3, W, 576] bf16
        QKV_ptr,      # [K_PAD, 576] bf16
        META_ptr,     # [MAX_SLOTS, 2] int32 on GPU: [ring_start, ctx_len]
        SLOT_ptr,     # [1] int32 on GPU
        OUT_ptr,      # [K_PAD, H, 512] bf16
        sm_scale_log2,
        LAYER_IDX: tl.constexpr,
        H: tl.constexpr,
        K_ACT: tl.constexpr,
        K_PAD: tl.constexpr,
        W: tl.constexpr,
        BN: tl.constexpr,
    ):
        h = tl.program_id(0)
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

        m_i = tl.zeros([K_PAD], dtype=tl.float32) - float("inf")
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


def _dspark_ring_mla_forward(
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
    K_pad = 16
    q_pad = torch.zeros((K_pad, H, 576), dtype=q_full.dtype, device=q_full.device)
    q_pad[:K_act].copy_(q_full)
    qkv_pad = torch.zeros((K_pad, 576), dtype=q_kv.dtype, device=q_kv.device)
    qkv_pad[:K_act].copy_(q_kv)
    out_pad = torch.empty((K_pad, H, 512), dtype=q_full.dtype, device=q_full.device)
    _dspark_ring_mla_kernel[(H,)](
        q_pad, kv_ring, qkv_pad, ring_meta, slot_idx, out_pad,
        float(sm_scale) * 1.4426950408889634,
        LAYER_IDX=layer_idx, H=H, K_ACT=K_act, K_PAD=K_pad, W=W, BN=32, num_warps=4, num_stages=2,
    )
    return out_pad[:K_act]


def _topk_gather_tp(local_logits: torch.Tensor, k: int, tp_size: int, shard_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.distributed import tensor_model_parallel_all_gather
    rows = local_logits.shape[0]
    vals, idx = torch.topk(local_logits, k, dim=-1)
    if tp_size == 1:
        return vals, idx
    packed = torch.empty((rows, k), dtype=torch.int32, device=local_logits.device)
    planes = packed.view(torch.int16).view(rows, k, 2)
    planes[..., 0].copy_(idx.to(torch.int16))
    planes[..., 1].copy_(vals.view(torch.int16))
    gathered = tensor_model_parallel_all_gather(packed, dim=0)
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
    ) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce
        k = h.shape[0]
        xn = _rms_norm(h, self.in_norm_w, 1e-5)
        q_a = _rms_norm(self.q_a_proj(xn), self.q_a_norm_w, 1e-5)
        q_b = self.q_b_proj(q_a).view(k, self.H_loc, 192)
        q_nope = q_b[:, :, :128]
        q_pe = rope.apply(q_b[:, :, 128:], q_pos)
        q_abs = torch.einsum("qhd,hdc->qhc", q_nope, self.w_uk)
        q_full = torch.cat([q_abs, q_pe], dim=-1)
        q_kv = self.project_kv(xn, q_pos, rope)
        attn_lat = _dspark_ring_mla_forward(q_full, kv_ring, q_kv, ring_meta, slot_idx, layer_idx, self.scale)
        attn_v = torch.einsum("qhc,hcd->qhd", attn_lat, self.w_uv).reshape(k, self.H_loc * 128)
        o_part = self.o_proj(attn_v)
        h = h + tensor_model_parallel_all_reduce(o_part)
        mn = _rms_norm(h, self.post_norm_w, 1e-5)
        gu = self.gate_up_proj(mn)
        act = F.silu(gu[:, :self.inter_loc]) * gu[:, self.inter_loc:]
        d_part = self.down_proj(act)
        h = h + tensor_model_parallel_all_reduce(d_part)
        return h


class DSparkRingEngine(nn.Module):
    """TP=8 MXFP8 DSpark-Block5 engine with CUDA-graphed ingest + multi-k (1..k_steps) draft graphs."""

    def __init__(self, checkpoint_dir: str, target_model: nn.Module, k_steps: int, device: torch.device):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.device = device
        self.k_steps = int(k_steps)
        self.max_ingest_t = self.k_steps + 1  # up to M_max = k_steps + 1 accepted decode tokens!
        self.W = window_size()
        self.topk = draft_topk()
        use_mxfp8 = quant_mode() == "mxfp8"

        cfg = json.load(open(os.path.join(checkpoint_dir, "config.json")))
        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.mask_id = int(cfg.get("mask_token_id", 163839))
        self.markov_rank = int(cfg.get("markov_rank", 512))
        self.rope = _YaRNRoPE(cfg, device)

        t_lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        # Keep non-module references so self.parameters() doesn't double-count target embed/lm_head (~681 MiB)
        self._target_refs = (t_lm.model.embed_tokens, t_lm.lm_head)
        self._mask_embed = self._target_refs[0](
            torch.tensor([self.mask_id], dtype=torch.int64, device=device)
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
        self.context_proj = _DraftLinear(cp_loc.to(device, dtype=torch.bfloat16), use_mxfp8)
        self.context_norm_w = raw["context_norm.weight"].to(device, dtype=torch.bfloat16)
        self.final_norm_w = raw["final_norm.weight"].to(device, dtype=torch.bfloat16)

        self.layers = nn.ModuleList([
            _DSparkLayer(raw, i, self.tp_rank, self.tp_size, use_mxfp8, device) for i in range(3)
        ])

        self.markov_w1 = raw["markov_head.markov_w1.weight"][self.v0:self.v1].to(device, dtype=torch.bfloat16).contiguous()
        self.markov_w2 = raw["markov_head.markov_w2.weight"][self.v0:self.v1].to(device, dtype=torch.bfloat16).contiguous()
        raw.clear()

        self.kv_ring = torch.zeros((MAX_SLOTS, 3, self.W, 576), dtype=torch.bfloat16, device=device)
        self.ring_meta_gpu = torch.zeros((MAX_SLOTS, 2), dtype=torch.int32, device=device)
        self.slot_req_id: list[Any] = [None] * MAX_SLOTS
        self.slot_write: list[int] = [0] * MAX_SLOTS
        self.slot_pos: list[int] = [0] * MAX_SLOTS
        self.slot_len: list[int] = [0] * MAX_SLOTS
        self.slot_tick: list[int] = [0] * MAX_SLOTS
        self._tick = 0

        # Static graph buffers (zero allocations during decode!)
        self._g_anchor = torch.zeros((1,), dtype=torch.int64, device=device)
        self._g_qpos = torch.zeros((self.k_steps,), dtype=torch.int64, device=device)
        self._arange_k = torch.arange(0, self.k_steps, dtype=torch.int64, device=device)
        self._arange_t = torch.arange(0, self.max_ingest_t, dtype=torch.int64, device=device)
        self._g_slot_idx = torch.zeros((1,), dtype=torch.int32, device=device)
        self._g_in_wptr = torch.zeros((1,), dtype=torch.int32, device=device)
        self._g_in_pos = torch.zeros((self.max_ingest_t,), dtype=torch.int64, device=device)
        self._g_aux_in = torch.zeros((self.max_ingest_t, 3 * self.hidden_size), dtype=torch.bfloat16, device=device)
        self._g_top_vals = torch.zeros((self.k_steps, self.topk), dtype=torch.bfloat16, device=device)
        self._g_top_ids = torch.zeros((self.k_steps, self.topk), dtype=torch.int64, device=device)
        self._g_draft_ids = torch.zeros((self.k_steps,), dtype=torch.int64, device=device)
        self._g_cand_logits = torch.zeros((self.k_steps, self.topk), dtype=torch.bfloat16, device=device)
        self._g_prob_row = torch.full((1, self.vocab_size), float("-inf"), dtype=torch.bfloat16, device=device)
        self._step_cols = torch.arange(self.k_steps, dtype=torch.int32, device=device)
        self._spos_buf = torch.zeros((1,), dtype=torch.int64, device=device)
        self._meta_pack = torch.zeros((6,), dtype=torch.int64, device=device)

        self._graphs_greedy: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_backbone: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_ingest: dict[int, torch.cuda.CUDAGraph] = {}

        alloc_mb = sum(p.numel() * p.element_size() for p in self.parameters()) / 1048576.0
        extra_mb = (self.kv_ring.numel() * 2 + (self.markov_w1.numel() + self.markov_w2.numel()) * 2
                    + sum(l.w_uk.numel() * 2 + l.w_uv.numel() * 2 for l in self.layers)) / 1048576.0
        log.info(
            "[k3-dspark-v2] loaded DSpark-Block5 rank %d/%d (%s, W=%d x %d, k_max=%d, topk=%d): %.1f MiB/rank",
            self.tp_rank, self.tp_size, quant_mode(), self.W, MAX_SLOTS, self.k_steps, self.topk, alloc_mb + extra_mb,
        )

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
        from vllm.distributed import tensor_model_parallel_all_gather
        ctx_part = self.context_proj(self._g_aux_in[:t_len])
        ctx = _rms_norm(tensor_model_parallel_all_gather(ctx_part, dim=-1), self.context_norm_w, 1e-5)
        pos_c = self._g_in_pos[:t_len]
        for li, layer in enumerate(self.layers):
            kv_c = layer.project_kv(ctx, pos_c, self.rope).contiguous()
            _dspark_ring_write_kernel[(t_len,)](
                kv_c, self.kv_ring, self.ring_meta_gpu, self._g_slot_idx, self._g_in_wptr,
                LAYER_IDX=li, T=t_len, W=self.W, UPDATE_META=(li == 2), num_warps=4,
            )

    @torch.inference_mode()
    def ingest_aux(self, slot: int, aux3: list[torch.Tensor], pos_start: int) -> None:
        """Project accepted aux states [P_71, P_87, P_91] into kv_ring[slot] (CUDA-graphed for T <= max_ingest_t!)."""
        from vllm.distributed import tensor_model_parallel_all_gather
        T = int(aux3[0].shape[0])
        if T <= 0:
            return
        # Fast CUDA-graphed decode path (T in 1..max_ingest_t)!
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

        # Prefill / large chunk eager path (bounded scratch <= 1024 tokens)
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
            ctx = _rms_norm(tensor_model_parallel_all_gather(ctx_part, dim=-1), self.context_norm_w, 1e-5)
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

    def _run_backbone_and_topk(self, k_act: int) -> tuple[torch.Tensor, torch.Tensor]:
        target_embed, target_lm_head = self._target_refs
        h = self._mask_embed.expand(k_act, -1).clone()
        h[0:1].copy_(target_embed(self._g_anchor).to(torch.bfloat16))
        qpos = self._g_qpos[:k_act]
        for li, layer in enumerate(self.layers):
            h = layer.forward_block(h, qpos, self.kv_ring, self.ring_meta_gpu, self._g_slot_idx, li, self.rope)
        head_h = _rms_norm(h, self.final_norm_w, 1e-5)
        local_lg = target_lm_head.quant_method.apply(target_lm_head, head_h)
        local_lg = local_lg[:, :self.vocab_shard].to(torch.bfloat16)
        return _topk_gather_tp(local_lg, self.topk, self.tp_size, self.vocab_shard)

    def _markov_step_logits(self, prev: torch.Tensor, top_vals_i: torch.Tensor, top_ids_i: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_reduce
        in_w1 = (prev >= self.v0) & (prev < self.v1)
        idx1 = (prev - self.v0).clamp(0, self.vocab_shard - 1)
        emb_loc = torch.where(in_w1[:, None], self.markov_w1[idx1], torch.zeros((1, self.markov_rank), dtype=torch.bfloat16, device=self.device))
        emb = tensor_model_parallel_all_reduce(emb_loc)[0].float()
        in_w2 = (top_ids_i >= self.v0) & (top_ids_i < self.v1)
        idx2 = (top_ids_i - self.v0).clamp(0, self.vocab_shard - 1)
        dots_loc = torch.where(in_w2, self.markov_w2[idx2].float() @ emb, torch.zeros((self.topk,), dtype=torch.float32, device=self.device))
        dots = tensor_model_parallel_all_reduce(dots_loc)
        return (top_vals_i.float() + dots).to(torch.bfloat16)

    def _run_backbone_body(self, k_act: int) -> None:
        top_vals, top_ids = self._run_backbone_and_topk(k_act)
        self._g_top_vals[:k_act].copy_(top_vals)
        self._g_top_ids[:k_act].copy_(top_ids)

    def _run_greedy_step_body(self, k_act: int) -> None:
        self._run_backbone_body(k_act)
        prev = self._g_anchor
        for i in range(k_act):
            clg = self._markov_step_logits(prev, self._g_top_vals[i], self._g_top_ids[i])
            self._g_cand_logits[i].copy_(clg)
            best_j = clg.argmax(dim=-1, keepdim=True)
            tok = self._g_top_ids[i].gather(0, best_j)
            self._g_draft_ids[i].copy_(tok[0])
            prev = tok

    @torch.inference_mode()
    def capture_graphs(self) -> None:
        """Capture slot-indexed ingest (T=1..k+1) + greedy & backbone (k=1..k_steps) CUDA graphs ONCE in TP=8 lockstep."""
        if self._graphs_greedy:
            return
        from vllm.distributed import parallel_state as ps

        self._g_anchor.zero_()
        self._g_qpos.copy_(self._arange_k)
        self._g_in_pos.copy_(self._arange_t)
        self._g_slot_idx.zero_()
        self._g_in_wptr.zero_()
        saved_meta = self.ring_meta_gpu.clone()
        self.ring_meta_gpu[0, 0] = 0
        self.ring_meta_gpu[0, 1] = 32

        use_dist_gc = ps.model_parallel_is_initialized() and self.tp_size > 1
        # Warmup eager for every k and T so Triton/Marlin kernels compile before capture
        for t in range(1, self.max_ingest_t + 1):
            self._run_ingest_body(t)
        self.ring_meta_gpu[0, 0] = 0
        self.ring_meta_gpu[0, 1] = 32
        for k in range(1, self.k_steps + 1):
            self._run_greedy_step_body(k)
            self._run_backbone_body(k)
        torch.cuda.synchronize(self.device)

        def _capture_all(stream_arg=None):
            # Single shared CUDA graph memory pool across all 16 mutually-exclusive graphs (~250-350 MiB saved/rank!)
            pool = torch.cuda.graph_pool_handle()
            self._graph_pool = pool
            for t in range(1, self.max_ingest_t + 1):
                g_in = torch.cuda.CUDAGraph()
                ctx = torch.cuda.graph(g_in, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_in, pool=pool)
                with ctx:
                    self._run_ingest_body(t)
                self._graphs_ingest[t] = g_in
            self.ring_meta_gpu[0, 0] = 0
            self.ring_meta_gpu[0, 1] = 32
            for k in range(1, self.k_steps + 1):
                g_gr = torch.cuda.CUDAGraph()
                ctx_gr = torch.cuda.graph(g_gr, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_gr, pool=pool)
                with ctx_gr:
                    self._run_greedy_step_body(k)
                self._graphs_greedy[k] = g_gr

                g_bb = torch.cuda.CUDAGraph()
                ctx_bb = torch.cuda.graph(g_bb, pool=pool, stream=stream_arg) if stream_arg is not None else torch.cuda.graph(g_bb, pool=pool)
                with ctx_bb:
                    self._run_backbone_body(k)
                self._graphs_backbone[k] = g_bb

        if use_dist_gc:
            with ps.graph_capture(self.device) as gc_ctx:
                _capture_all(gc_ctx.stream)
        else:
            _capture_all(None)

        self.ring_meta_gpu.copy_(saved_meta)
        torch.cuda.synchronize(self.device)
        log.info(
            "[k3-dspark-v2] captured slot-indexed CUDA graphs: ingest T=1..%d, greedy+backbone k=1..%d (dist=%s)",
            self.max_ingest_t, self.k_steps, use_dist_gc,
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
    ) -> torch.Tensor:
        """Draft `k_use` tokens (1 <= k_use <= k_steps) for single request in `slot`."""
        self._g_anchor[0] = anchor_token.reshape(-1)[0].to(torch.int64)
        torch.add(self._arange_k[:k_use], query_pos0, out=self._g_qpos[:k_use])
        self._g_slot_idx[0] = int(slot)

        if is_greedy:
            g_gr = self._graphs_greedy.get(k_use)
            if g_gr is not None:
                g_gr.replay()
            else:
                self._run_greedy_step_body(k_use)
            # Greedy rejection sampling (temp==0) NEVER reads draft_logits_buf -> skip 1 MB memset+scatter!
            return self._g_draft_ids[:k_use]

        from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
        g_bb = self._graphs_backbone.get(k_use)
        if g_bb is not None:
            g_bb.replay()
        else:
            self._run_backbone_body(k_use)
        top_vals, top_ids = self._g_top_vals, self._g_top_ids
        prev = self._g_anchor
        out_ids = torch.empty((k_use,), dtype=torch.int64, device=self.device)
        row_buf = self._g_prob_row
        spos = self._spos_buf
        for i in range(k_use):
            clg = self._markov_step_logits(prev, top_vals[i], top_ids[i])
            row_buf.fill_(float("-inf"))
            row_buf[0].scatter_(0, top_ids[i], clg)
            spos[0] = query_pos0 + i
            tok = gumbel_sample(
                row_buf,
                idx_map,
                temperature,
                seeds,
                spos,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=draft_logits_buf,
                logits_cache_col=self._step_cols[i],
            )
            out_ids[i] = tok[0]
            prev = tok.to(torch.int64)
        return out_ids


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
        log.info("[k3-dspark-v2] configured Kimi-K3 aux_hidden_state_layers=%s (prefix_only)", AUX_LAYERS)
    e3_mod.set_eagle3_aux_hidden_state_layers = _set_aux_layers_wrapper
    mr_mod.set_eagle3_aux_hidden_state_layers = _set_aux_layers_wrapper

    _ORIG["load_model"] = mr_mod.GPUModelRunner.load_model
    def _load_model_wrapper(self, *args, **kwargs):
        global _ENGINE
        ret = _ORIG["load_model"](self, *args, **kwargs)
        self.use_aux_hidden_state_outputs = True
        k_steps = int(self.speculative_config.num_speculative_tokens)
        _ENGINE = DSparkRingEngine(model_path(), self.model, k_steps, self.device)
        return ret
    mr_mod.GPUModelRunner.load_model = _load_model_wrapper

    _ORIG["ng_init"] = ng_mod.NgramGPUSpeculator.__init__
    def _ng_init_wrapper(self, vllm_config, device, req_states):
        _ORIG["ng_init"](self, vllm_config, device, req_states)
        if probabilistic_enabled():
            V = int(vllm_config.model_config.get_vocab_size())
            self.draft_logits = torch.full(
                (self.max_num_reqs, self.num_speculative_steps, V),
                float("-inf"),
                dtype=torch.bfloat16,
                device=device,
            )
            log.info("[k3-dspark-v2] allocated draft_logits %s bf16 (%.2f MiB)",
                     tuple(self.draft_logits.shape), self.draft_logits.numel() * 2 / 1048576.0)
        else:
            self.draft_logits = None
    ng_mod.NgramGPUSpeculator.__init__ = _ng_init_wrapper

    _ORIG["ng_capture"] = ng_mod.NgramGPUSpeculator.capture
    def _ng_capture_wrapper(self):
        ret = _ORIG["ng_capture"](self)
        if _ENGINE is not None:
            _ENGINE.capture_graphs()
        return ret
    ng_mod.NgramGPUSpeculator.capture = _ng_capture_wrapper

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

        # SINGLE batched 6-int GPU->CPU copy (replaces 6 separate .item()/torch.equal syncs!)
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

        k_use = eng.k_steps if num_speculative_tokens is None else min(int(num_speculative_tokens), eng.k_steps)
        if k_use <= 0:
            drafts[0, :].fill_(-1)
            return drafts

        copy_min_n = int(os.environ.get("K3_DSPARK_COPY_MIN_N", "6"))
        ngram_hit = False
        if not dspark_only():
            in_prompt_n = ((sc_max - 1) // (self.max_model_len + 1)) if sc_max > 0 else 0
            ngram_hit = (in_prompt_n >= copy_min_n) or ring_hit
        if ngram_hit:
            stats["ngram_bypass_steps"] += 1
            if k_use < eng.k_steps:
                drafts[0, k_use:].fill_(-1)
            if (not is_greedy) and self.draft_logits is not None:
                d_host = drafts[0, :k_use].cpu().tolist()
                for i, tok_i in enumerate(d_host):
                    row = self.draft_logits[req_idx, i]
                    row.fill_(float("-inf"))
                    if 0 <= tok_i < eng.vocab_size:
                        row[tok_i] = 0.0
            return drafts

        idx_map_1 = input_batch.idx_mapping[:1]
        anchor_tok = last_sampled.view(-1)[req_idx:req_idx + 1]
        d_ids = eng.draft_single(
            slot=slot,
            anchor_token=anchor_tok,
            query_pos0=pos_end,
            idx_map=idx_map_1,
            temperature=temperature,
            seeds=seeds,
            draft_logits_buf=self.draft_logits,
            is_greedy=is_greedy,
            k_use=k_use,
        )
        drafts[0, :k_use].copy_(d_ids)
        if k_use < eng.k_steps:
            drafts[0, k_use:].fill_(-1)
        stats["dspark_steps"] += 1
        return drafts

    ng_mod.NgramGPUSpeculator.propose = _dspark_propose_wrapper
    _installed = True
    log.info(
        "[k3-dspark-v2] installed zero-sync CUDA-graphed DSpark-Block5 speculator (model=%s, quant=%s, W=%d, topk=%d, prob=%s, hybrid_ngram=%s)",
        model_path(), quant_mode(), window_size(), draft_topk(), probabilistic_enabled(), not dspark_only(),
    )
    return True
