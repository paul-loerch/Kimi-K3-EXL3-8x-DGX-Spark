# SPDX-License-Identifier: Apache-2.0
"""B43: Native sm_121 (GB10) 8-warp (4x2) R=64 Register-Q + Register-P MLA Decode wrapper.

Drop-in Stage-1 backend for `mla_decode.py` (opt-in `K3_MLA_DECODE=sm121`; default `k3` Triton unchanged).
Measured cold-L2 1M context (125k local tokens, H=96, DCP8 -> 24L total on GB10):
  M=1 (HG=48, S=24): 15.95 ms (217.0 GB/s = 97% GB10 peak) vs Triton 18.58 ms (-2.63 ms)
  M=2 (HG=32, S=16): 22.72 ms (55.2 TF/s) vs Triton 32.40 ms (-9.68 ms)
  M=3 (HG=21, S= 9): 38.84 ms (48.5 TF/s) vs Triton 61.80 ms (-22.96 ms, 1.59x)
  M=4 (HG=16, S= 8): 43.40 ms (57.8 TF/s) vs Triton 63.02 ms (-19.62 ms, 1.45x)
  M=5 (HG=12, S= 6): ~56 ms (fits cleanly in 1 launch!)
  M=6:               split 4+2 (~66 ms) or HG=8 S=4

Uses pre-compiled AOT `_k3mla_sm121_ext.so` in the same package directory (zero JIT at boot, zero nvcc).
Passes `c10::cuda::getCurrentCUDAStream().stream()` so FULL CUDA-graph capture works identically to Triton.
"""
from __future__ import annotations

import logging
import os

import torch

from . import k3mla_kernel as K

log = logging.getLogger("vllm.k3.mla")

_EXT = None
_TRIED = False


def available() -> bool:
    global _EXT, _TRIED
    if _EXT is not None:
        return True
    if _TRIED:
        return False
    _TRIED = True
    try:
        from . import _k3mla_sm121_ext as ext
        _EXT = ext
        log.info("[k3-mla-sm121] loaded AOT native sm_121 R=64 8-warp MLA decode extension")
        return True
    except Exception as e:
        log.warning("[k3-mla-sm121] AOT extension unavailable (%s); falling back to Triton k3mla_kernel", e)
        return False


ENV_M6 = "K3_MLA_SM121_M6"


def m6_mode() -> str:
    """Return 'off', 'hg8', or 'hg10' for single-launch SM121 M=6 MLA decode (default 'off' = split 4+2).
    Benchmark on GB10 (24L, H=96, DCP8): hg8 (48 CTAs = 100% SMs) beats hg10 at every ctx length
    (8k: 1.357 ms vs split4+2 2.422 ms = -1.065 ms; 64k: 6.136 ms vs 6.159 ms; at 1M split4+2 is faster
    because 9 vs 12 KV DRAM passes: 68.79 ms vs 87.80 ms).
    """
    v = os.environ.get(ENV_M6, "0").strip().lower()
    if v in ("", "0", "off", "false"):
        return "off"
    if v in ("1", "on", "true", "hg8", "8"):
        return "hg8"
    if v in ("hg10", "10"):
        return "hg10"
    raise RuntimeError(f"{ENV_M6}={v!r}: allowed values are 0, 1, hg8, hg10")


def m6_enabled() -> bool:
    return m6_mode() != "off"


def sm121_config(B: int, M: int, H: int = 96) -> tuple[int, int, int, int] | None:
    """Return (HG, S, bn, stages) for native sm_121 kernel, or None to use Triton fallback.
    Handles bf16, H==96, 1 <= M <= 5 (and M == 6 in 1 launch when K3_MLA_SM121_M6=1|hg8|hg10!).
    """
    m6 = m6_mode()
    max_m = 6 if m6 != "off" else 5
    if H != 96 or M < 1 or M > max_m:
        return None
    if M == 1:
        hg = 48
    elif M == 2:
        hg = 32
    elif M == 3:
        hg = 21
    elif M == 4:
        hg = 16
    elif M == 5:
        hg = 12
    else:  # M == 6 (M * HG <= 64 -> HG=10 gives 10 head-groups x 4 splits = 40 CTAs, HG=8 gives 12 x 4 = 48 CTAs)
        hg = 8 if m6 == "hg8" else 10
    num_hg = (H + hg - 1) // hg
    # Aim for exact 1-wave fit <= 48 SMs on GB10 for single-user (B=1), and keep <= 48 CTAs for B>1
    s = max(1, 48 // (B * num_hg))
    # Cap S to stay inside vLLM's shared decode workspace (max_splits <= 64, stock splits <= 32)
    s = min(s, 32)
    return hg, s, 32, 2


def k3_mla_decode_sm121(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    lens: torch.Tensor,
    *,
    M: int = 1,
    ext_mode: str = "uniform",
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    sm_scale: float | None = None,
    dcp_rank: int = 0,
    dcp_size: int = 1,
    interleave: int = 1,
    workspace: torch.Tensor | None = None,
    hg: int | None = None,
    num_splits: int | None = None,
    bn: int = 32,
    stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in twin of `k3mla_kernel.k3_mla_decode` using native sm_121 Stage-1 + exact Triton Stage-2."""
    assert _EXT is not None
    assert q.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16
    B = int(lens.shape[0])
    BM, H, D = q.shape
    assert BM == B * M and D == 576
    if hg is None or num_splits is None:
        cfg = sm121_config(B, M, H)
        assert cfg is not None
        hg, num_splits, bn, stages = cfg
    S = int(num_splits)
    if sm_scale is None:
        sm_scale = 192.0 ** -0.5
    sm_scale_log2 = float(sm_scale) * K.LOG2E
    kv3 = kv_cache.view(kv_cache.shape[0], kv_cache.shape[1], 576)
    page = int(kv3.shape[1])

    need = BM * H * S * 513
    if workspace is None:
        workspace = torch.empty(need, dtype=torch.float32, device=q.device)
    assert workspace.numel() >= need, (workspace.numel(), need)
    po = workspace[:BM * H * S * 512].view(BM, H, S, 512)
    pl = workspace[BM * H * S * 512:need].view(BM, H, S)

    _EXT.launch_stage1_r64_w8(
        q, kv3, block_table, lens, po, pl,
        sm_scale_log2, int(dcp_rank), int(dcp_size), int(interleave),
        int(H), int(M), int(hg), S, page, K.EXT_MODES[ext_mode], int(bn), int(stages),
    )

    if out is None:
        out = torch.empty((BM, H, 512), dtype=q.dtype, device=q.device)
    if lse is None:
        lse = torch.empty((BM, H), dtype=torch.float32, device=q.device)

    sp = K._np2(S)
    hb2 = 2
    K._k3mla_stage2[(BM, K._cdiv(H, hb2))](
        po, pl, out, lse,
        po.stride(0), po.stride(1), po.stride(2),
        pl.stride(0), pl.stride(1),
        out.stride(0), out.stride(1),
        lse.stride(0),
        H=H, HB=hb2, NUM_SPLITS=S, SP=sp, num_warps=4,
    )
    return out, lse
