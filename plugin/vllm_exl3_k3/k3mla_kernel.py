# SPDX-License-Identifier: Apache-2.0
"""K3 MLA decode for sm_121 (GB10) under decode context parallelism.

One CTA = one sequence x one head group (HG heads) x ALL its M query rows x one KV split. Each [BLOCK_N, 576] KV tile is
loaded once into shared memory and used for QK (512 nope + 64 rope) and for PV (the 512-wide latent of the same tile), for
M x HG MMA rows at a time. Split-KV over the SMs, fixed-order stage-2 merge with an fp32 LSE (deterministic, no atomics).

Call contract (what TritonMLAImpl.forward_mqa gets; see ../REPORT.md section 1):
  q            [B*M, H, 576] bf16 (row = b*M + j: row j of sequence b's verify block), H = 96 under DCP8 (all heads)
  kv_cache     [pages, page_size, 576] or [pages, page_size, 1, 576] bf16 (record = 512 latent + 64 rope)
  block_table  [B, W] int32, this rank's pages of sequence b in local token order
  lens         [B] int32: ext_mode "uniform" / "causal": this rank's local length; "causal_dcp": the GLOBAL length S
  ext_mode     "uniform"    every row sees lens[b] tokens (M = 1 decode, non-causal draft blocks)
               "causal"     row j sees lens[b] - (M-1-j) tokens (single rank)
               "causal_dcp" row j sees the local tokens of global positions < S - (M-1-j) (position p lives on rank
                            (p // I) % D; local count = vLLM's get_dcp_local_seq_lens closed form)
  out          [B*M, H, 512] (q dtype), lse [B*M, H] fp32, natural log. A row with no visible token: out 0, lse -inf.
CUDA graphs: num_splits depends on (B, M, H) only (never on the lengths), so a captured launch is valid for any length.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

try:  # the host-side policy (configs, split counts, extents) must import without Triton (CPU tests of the plugin)
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

LOG2E = 1.4426950408889634
DL, DR, DK = 512, 64, 576


def _cdiv(a, b):
    return -(-a // b)


def _np2(x):
    return 1 << max(0, int(x) - 1).bit_length()


def row_extents_host(L, M, ext_mode, dcp_rank=0, dcp_size=1, interleave=1):
    """Host twin of the kernel's per-row extent rule (same closed form), for CPU tests and diagnostics."""
    out = []
    for j in range(M):
        if ext_mode == "uniform":
            out.append(L)
            continue
        g = max(L - (M - 1 - j), 0)
        if ext_mode == "causal":
            out.append(g)
            continue
        per = interleave * dcp_size
        full = g // per
        rem = g - full * per
        out.append(full * interleave + min(max(rem - dcp_rank * interleave, 0), interleave))
    return out


EXT_MODES = {"uniform": 0, "causal": 1, "causal_dcp": 2}

if triton is not None:
    _DL = tl.constexpr(512)
    _DR = tl.constexpr(64)

    @triton.jit
    def _k3mla_stage1(
        Q, KV, BT, LENS, PO, PL,
        stride_qr, stride_qh,
        stride_kvp, stride_kvt,
        stride_bt,
        stride_por, stride_poh, stride_pos,
        stride_plr, stride_plh,
        sm_scale_log2,
        dcp_rank, dcp_size, interleave,
        H: tl.constexpr,
        M: tl.constexpr, MP: tl.constexpr, HG: tl.constexpr,
        DVB: tl.constexpr, NUM_DVB: tl.constexpr,
        BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr, PAGE: tl.constexpr,
        EXT_MODE: tl.constexpr, EXACT_P: tl.constexpr = False, Q_IN_LOOP: tl.constexpr = False,
    ):
        pid0 = tl.program_id(0)
        s = tl.program_id(1)
        b = tl.program_id(2)
        hg = pid0 // NUM_DVB
        dvb = pid0 % NUM_DVB
        R: tl.constexpr = MP * HG
        offs_r = tl.arange(0, R)
        j = offs_r // HG
        head = hg * HG + offs_r % HG
        valid_r = (j < M) & (head < H)
        row = b * M + tl.minimum(j, M - 1)
        head_c = tl.minimum(head, H - 1)

        L = tl.load(LENS + b)
        if EXT_MODE == 0:
            ext = tl.zeros([R], dtype=tl.int32) + L
        elif EXT_MODE == 1:
            ext = tl.maximum(L - (M - 1 - j), 0)
        else:
            g = tl.maximum(L - (M - 1 - j), 0)
            per = interleave * dcp_size
            full = g // per
            rem = g - full * per
            ext = full * interleave + tl.minimum(tl.maximum(rem - dcp_rank * interleave, 0), interleave)
        ext = tl.where(valid_r, ext, 0)
        maxext = tl.max(ext, 0)
        chunk = tl.cdiv(tl.cdiv(maxext, NUM_SPLITS), BLOCK_N) * BLOCK_N
        start = s * chunk
        end = tl.minimum(start + chunk, maxext)

        offs_d = tl.arange(0, _DL)
        offs_pe = _DL + tl.arange(0, _DR)
        offs_dv = dvb * DVB + tl.arange(0, DVB)
        q_base = Q + row.to(tl.int64)[:, None] * stride_qr + head_c[:, None] * stride_qh
        if not Q_IN_LOOP:
            q = tl.load(q_base + offs_d[None, :], mask=valid_r[:, None], other=0.0)
            qpe = tl.load(q_base + offs_pe[None, :], mask=valid_r[:, None], other=0.0)

        m_i = tl.zeros([R], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([R], dtype=tl.float32)
        acc = tl.zeros([R, DVB], dtype=tl.float32)

        bt_row = BT + b.to(tl.int64) * stride_bt
        for n0 in tl.range(start, end, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < end
            if PAGE % BLOCK_N == 0:
                page = tl.load(bt_row + n0 // PAGE).to(tl.int64)
                tok = page * stride_kvp + (offs_n % PAGE).to(tl.int64) * stride_kvt
            else:
                page = tl.load(bt_row + offs_n // PAGE, mask=nmask, other=0).to(tl.int64)
                tok = page * stride_kvp + (offs_n % PAGE).to(tl.int64) * stride_kvt
            kv_rows = KV + tok[:, None]
            k = tl.load(kv_rows + offs_d[None, :], mask=nmask[:, None], other=0.0)        # [BN, 512]
            kpe = tl.load(kv_rows + offs_pe[None, :], mask=nmask[:, None], other=0.0)     # [BN, 64]
            if Q_IN_LOOP:   # q re-read per tile (L1 / L2): not live next to the accumulator between tiles
                q = tl.load(q_base + offs_d[None, :], mask=valid_r[:, None], other=0.0)
                qpe = tl.load(q_base + offs_pe[None, :], mask=valid_r[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k))
            qk = tl.dot(qpe, tl.trans(kpe), acc=qk)
            qk = qk * sm_scale_log2
            qk = tl.where(offs_n[None, :] < ext[:, None], qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_use)
            p = tl.exp2(qk - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            if NUM_DVB == 1:
                v = k
            else:
                v = tl.load(kv_rows + offs_dv[None, :], mask=nmask[:, None], other=0.0)
            acc = acc * alpha[:, None]
            p_hi = p.to(v.dtype)
            acc = tl.dot(p_hi, v, acc=acc)
            if EXACT_P:   # P = hi + lo in bf16 (~16 mantissa bits); V is exactly bf16, so this is ~fp32-P accuracy at 2x PV MMA
                acc = tl.dot((p - p_hi.to(tl.float32)).to(v.dtype), v, acc=acc)
            m_i = m_new

        has = l_i > 0.0
        o = acc / tl.where(has, l_i, 1.0)[:, None]
        po = PO + row.to(tl.int64)[:, None] * stride_por + head_c[:, None] * stride_poh + s * stride_pos + offs_dv[None, :]
        tl.store(po, o, mask=valid_r[:, None])
        if dvb == 0:
            lse2 = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
            tl.store(PL + row.to(tl.int64) * stride_plr + head_c * stride_plh + s, lse2, mask=valid_r)


    @triton.jit
    def _k3mla_stage2(
        PO, PL, O, LSE,
        stride_por, stride_poh, stride_pos,
        stride_plr, stride_plh,
        stride_or, stride_oh,
        stride_lr,
        H: tl.constexpr, HB: tl.constexpr, NUM_SPLITS: tl.constexpr, SP: tl.constexpr,
    ):
        r = tl.program_id(0)
        hb = tl.program_id(1)
        offs_h = hb * HB + tl.arange(0, HB)
        hmask = offs_h < H
        offs_s = tl.arange(0, SP)
        smask = offs_s < NUM_SPLITS
        pl = PL + r.to(tl.int64) * stride_plr + offs_h[:, None] * stride_plh + offs_s[None, :]
        lse_s = tl.load(pl, mask=hmask[:, None] & smask[None, :], other=float("-inf"))   # [HB, SP] log2 domain
        lmax = tl.max(lse_s, 1)
        lmax_use = tl.where(lmax == float("-inf"), 0.0, lmax)
        w = tl.exp2(lse_s - lmax_use[:, None])                                            # 0 for empty splits
        wsum = tl.sum(w, 1)
        offs_d = tl.arange(0, _DL)
        acc = tl.zeros([HB, _DL], dtype=tl.float32)
        po_base = PO + r.to(tl.int64) * stride_por + offs_h[:, None] * stride_poh + offs_d[None, :]
        for s in range(NUM_SPLITS):   # fixed order: deterministic
            ws = tl.sum(tl.where(offs_s[None, :] == s, w, 0.0), 1)                         # [HB]
            live = (ws > 0.0) & hmask
            x = tl.load(po_base + s * stride_pos, mask=live[:, None], other=0.0)
            acc += ws[:, None] * x
        has = wsum > 0.0
        o = acc / tl.where(has, wsum, 1.0)[:, None]
        tl.store(O + r.to(tl.int64) * stride_or + offs_h[:, None] * stride_oh + offs_d[None, :], o.to(O.dtype.element_ty),
                 mask=hmask[:, None])
        lse = tl.where(has, (lmax_use + tl.log2(tl.where(has, wsum, 1.0))) * 0.6931471805599453, float("-inf"))
        tl.store(LSE + r.to(tl.int64) * stride_lr + offs_h, lse, mask=hmask)


@dataclass(frozen=True)
class Config:
    HG: int = 32           # heads per CTA (MMA rows = next_pow2(M) * HG)
    BLOCK_N: int = 32      # KV tokens per tile
    num_warps: int = 4
    num_stages: int = 2
    NUM_DVB: int = 1       # output-dim split (1 = one CTA computes all 512 columns)
    target_ctas: int = 48  # stage-1 CTAs to aim for (split count = target / (B x head groups x dv splits))
    max_splits: int = 64
    HB2: int = 4           # heads per stage-2 program
    EXACT_P: bool = False  # P as bf16 hi + lo (two PV MMAs): output error at the bf16-rounding floor
    Q_IN_LOOP: bool = False  # reload q every tile instead of keeping it in registers
    maxnreg: int = 0       # register cap per thread (0 = compiler choice); 128 with 8 warps allows 2 CTAs / SM


def default_config(M: int, H: int = 96) -> Config:
    """Tuned on GB10 (results/tune_*.jsonl). Falls back to safe values for other shapes."""
    mp = _np2(max(1, M))
    return _TUNED.get((mp, H), Config(HG=max(8, 32 // mp)))


_TUNED: dict[tuple[int, int], Config] = {   # GB10 (dgx-spark-node, 2026-11-09): results/explore*.jsonl; one config per M for all lengths (CUDA graphs)
    (1, 96): Config(BLOCK_N=32, num_warps=4, num_stages=3, NUM_DVB=1, max_splits=64, HB2=2, EXACT_P=False, Q_IN_LOOP=True, maxnreg=0, HG=32, target_ctas=48),
    (2, 96): Config(BLOCK_N=32, num_warps=4, num_stages=3, NUM_DVB=1, max_splits=64, HB2=2, EXACT_P=False, Q_IN_LOOP=True, maxnreg=0, HG=16, target_ctas=48),
    (4, 96): Config(BLOCK_N=32, num_warps=4, num_stages=3, NUM_DVB=1, max_splits=64, HB2=2, EXACT_P=False, Q_IN_LOOP=True, maxnreg=0, HG=8, target_ctas=96),
}


def num_splits_for(B: int, M: int, H: int, cfg: Config) -> int:
    num_hg = _cdiv(H, cfg.HG)
    per = max(1, B * num_hg * cfg.NUM_DVB)
    return max(1, min(cfg.max_splits, _cdiv(cfg.target_ctas, per)))


def workspace_floats(rows: int, H: int, num_splits: int) -> int:
    return rows * H * num_splits * (DL + 1)


def k3_mla_decode(q, kv_cache, block_table, lens, *, M=1, ext_mode="uniform", out=None, lse=None,
                  sm_scale=192 ** -0.5, dcp_rank=0, dcp_size=1, interleave=1, cfg: Config | None = None,
                  num_splits: int | None = None, workspace: torch.Tensor | None = None, compile_only: bool = False):
    assert q.dim() == 3 and q.shape[-1] == DK, q.shape
    rows, H, _ = q.shape
    B = block_table.shape[0]
    assert rows == B * M, (rows, B, M)
    if kv_cache.dim() == 4:
        assert kv_cache.shape[2] == 1
        kv_cache = kv_cache[:, :, 0, :]
    assert kv_cache.shape[-1] >= DK and kv_cache.stride(-1) == 1 and q.stride(-1) == 1
    assert kv_cache.dtype == q.dtype, "bf16 cache only (fp8 KV not covered by this kernel)"
    page = kv_cache.shape[1]
    cfg = cfg or default_config(M, H)
    mp = _np2(M)
    num_hg = _cdiv(H, cfg.HG)
    S = num_splits or num_splits_for(B, M, H, cfg)
    if out is None:
        out = torch.empty(rows, H, DL, dtype=q.dtype, device=q.device)
    if lse is None:
        lse = torch.empty(rows, H, dtype=torch.float32, device=q.device)
    need = workspace_floats(rows, H, S)
    if workspace is None or workspace.numel() < need:
        workspace = torch.empty(need, dtype=torch.float32, device=q.device)
    po = workspace[: rows * H * S * DL].view(rows, H, S, DL)
    pl = workspace[rows * H * S * DL: need].view(rows, H, S)
    if rows == 0:
        return out, lse
    dvb = DL // cfg.NUM_DVB
    k1 = _k3mla_stage1.warmup if compile_only else _k3mla_stage1[(num_hg * cfg.NUM_DVB, S, B)]
    extra = dict(grid=(num_hg * cfg.NUM_DVB, S, B)) if compile_only else {}
    ck = k1(
        q, kv_cache, block_table, lens, po, pl,
        q.stride(0), q.stride(1),
        kv_cache.stride(0), kv_cache.stride(1),
        block_table.stride(0),
        po.stride(0), po.stride(1), po.stride(2),
        pl.stride(0), pl.stride(1),
        sm_scale * LOG2E,
        dcp_rank, dcp_size, interleave,
        H=H, M=M, MP=mp, HG=cfg.HG, DVB=dvb, NUM_DVB=cfg.NUM_DVB,
        BLOCK_N=cfg.BLOCK_N, NUM_SPLITS=S, PAGE=page, EXT_MODE=EXT_MODES[ext_mode], EXACT_P=cfg.EXACT_P, Q_IN_LOOP=cfg.Q_IN_LOOP,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages, **({"maxnreg": cfg.maxnreg} if cfg.maxnreg else {}), **extra,
    )
    k2 = _k3mla_stage2.warmup if compile_only else _k3mla_stage2[(rows, _cdiv(H, cfg.HB2))]
    extra2 = dict(grid=(rows, _cdiv(H, cfg.HB2))) if compile_only else {}
    ck2 = k2(
        po, pl, out, lse,
        po.stride(0), po.stride(1), po.stride(2),
        pl.stride(0), pl.stride(1),
        out.stride(0), out.stride(1),
        lse.stride(0),
        H=H, HB=cfg.HB2, NUM_SPLITS=S, SP=_np2(S),
        num_warps=4, **extra2,
    )
    if compile_only:
        return ck
    return out, lse
