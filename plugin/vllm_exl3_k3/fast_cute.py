# SPDX-License-Identifier: AGPL-3.0-or-later
"""B42: Proven GB10 CuTe DSL GEMM replacements for K3 decode/verify (M in 1..8).

Measured cold-weight CUDA-graph on GB10 (dgx-spark-node, 2026-11-25):
  1. K3_CUTE_ROUTER=1  MoE router GateLinear [M, 896] @ [896, 896]^T -> fp32 (92 layers/step):
                       vLLM CuTe ll_bf16_gemm dot-product kernel beats cuBLAS by -0.21..-0.36 ms/step
                       with 10x lower error vs fp64 at M=2..8 (1.36e-8 vs 1.82e-7).
  2. K3_CUTE_SKINNY=1  Narrow BF16 projections (69x KDA fused [f_a|b] [140, 7168], 24x MLA kv_a [576, 7168]):
                       vLLM CuTe ShapeDynamicSkinnyGemm beats cuBLAS by -0.99 ms/step (M=1), -3.31 ms/step (M=2),
                       -0.57 ms/step (M=4), -0.70 ms/step (M=8), AND matches exact fp64 on 100.00% of bf16 elements
                       (vs cuBLAS 59-61% at M >= 2).

Both switches default OFF (0). All variants for M=1..8 are pre-compiled eagerly during weight finalization
so CUDA-graph capture never triggers JIT compilation (fail-closed if called uncompiled during capture).
"""
from __future__ import annotations

import logging
import os
import threading

import torch

log = logging.getLogger("vllm.k3")

MAX_M = 8


def _flag(name: str) -> int:
    v = os.environ.get(name, "0").strip() or "0"
    if v not in ("0", "1"):
        raise RuntimeError(f"{name}={v!r}: allowed values are 0, 1")
    return int(v)


ROUTER = _flag("K3_CUTE_ROUTER")
SKINNY = _flag("K3_CUTE_SKINNY")
stats = {"router": 0, "skinny_fb": 0, "skinny_kva": 0}

_LOCK = threading.RLock()
_STATE: dict = {"router_ready": False, "skinny_ready": False, "ll": None, "sk": None, "cfg_fb": {}, "cfg_kva": {}}


def set_flags(router: int | None = None, skinny: int | None = None) -> dict:
    global ROUTER, SKINNY
    prev = {"router": ROUTER, "skinny": SKINNY}
    if router is not None:
        assert router in (0, 1), router
        ROUTER = int(router)
    if skinny is not None:
        assert skinny in (0, 1), skinny
        SKINNY = int(skinny)
    return prev


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def ensure_router_compiled(device: torch.device, k_dim: int = 896, n_dim: int = 896) -> bool:
    if _STATE["router_ready"]:
        return True
    if not device.type == "cuda":
        return False
    with _LOCK:
        if _STATE["router_ready"]:
            return True
        if _capturing():
            raise RuntimeError("[k3 fast_cute] router ll_bf16_gemm not compiled before CUDA-graph capture (fail-closed)")
        from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16 as LL
        if not LL.is_available():
            raise RuntimeError("K3_CUTE_ROUTER=1 but vllm CuTe ll_bf16 is not available")
        LL._DEFAULT_DOTPROD_MAX_M = max(getattr(LL, "_DEFAULT_DOTPROD_MAX_M", 4), MAX_M)
        x = torch.zeros((MAX_M, k_dim), dtype=torch.bfloat16, device=device)
        w = torch.zeros((n_dim, k_dim), dtype=torch.bfloat16, device=device)
        for m in range(1, MAX_M + 1):
            LL.ll_bf16_gemm(x[:m], w)
        torch.cuda.synchronize(device)
        _STATE["ll"] = LL
        _STATE["router_ready"] = True
        log.info("[k3 fast_cute] pre-compiled CuTe ll_bf16_gemm router for M=1..%d (K=%d, N=%d)", MAX_M, k_dim, n_dim)
        return True


def ensure_skinny_compiled(device: torch.device, k_dim: int = 7168) -> bool:
    if _STATE["skinny_ready"]:
        return True
    if not device.type == "cuda":
        return False
    with _LOCK:
        if _STATE["skinny_ready"]:
            return True
        if _capturing():
            raise RuntimeError("[k3 fast_cute] ShapeDynamicSkinnyGemm not compiled before CUDA-graph capture (fail-closed)")
        from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm as SK
        if not SK.ShapeDynamicSkinnyGemm.is_available():
            raise RuntimeError("K3_CUTE_SKINNY=1 but vllm CuTe ShapeDynamicSkinnyGemm is not available")
        x = torch.zeros((MAX_M, k_dim), dtype=torch.bfloat16, device=device)
        w_fb = torch.zeros((140, k_dim), dtype=torch.bfloat16, device=device)
        w_kva = torch.zeros((576, k_dim), dtype=torch.bfloat16, device=device)
        cfg_fb, cfg_kva = {}, {}
        for m in range(1, MAX_M + 1):
            # Best cold-weight GB10 configs measured on dgx-spark-node (100% fp64-exact bf16)
            cfb = SK.SkinnyGemmConfig(m, 128, 1, 2, 8)
            ckv = SK.SkinnyGemmConfig(m, 128, 2, 1, 8) if m <= 2 else SK.SkinnyGemmConfig(m, 128, 1, 2, 8)
            cfg_fb[m] = cfb
            cfg_kva[m] = ckv
            SK.shape_dynamic_skinny_gemm(x[:m], w_fb, cfb)
            SK.shape_dynamic_skinny_gemm(x[:m], w_kva, ckv)
        torch.cuda.synchronize(device)
        _STATE["sk"] = SK
        _STATE["cfg_fb"] = cfg_fb
        _STATE["cfg_kva"] = cfg_kva
        _STATE["skinny_ready"] = True
        log.info("[k3 fast_cute] pre-compiled CuTe ShapeDynamicSkinnyGemm for M=1..%d (KDA f_a+b & MLA kv_a)", MAX_M)
        return True


def router_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        ROUTER == 1 and x.is_cuda and x.dim() == 2 and 1 <= x.shape[0] <= MAX_M
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and x.is_contiguous() and w.is_contiguous() and x.shape[1] % 8 == 0
    )


def router_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not _STATE["router_ready"]:
        ensure_router_compiled(x.device, x.shape[1], w.shape[0])
    stats["router"] += 1
    return _STATE["ll"].ll_bf16_gemm(x, w)


def skinny_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        SKINNY == 1 and x.is_cuda and x.dim() == 2 and 1 <= x.shape[0] <= MAX_M
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
    )


def skinny_fb(x: torch.Tensor, w_fb: torch.Tensor) -> torch.Tensor:
    if not _STATE["skinny_ready"]:
        ensure_skinny_compiled(x.device, x.shape[1])
    stats["skinny_fb"] += 1
    return _STATE["sk"].shape_dynamic_skinny_gemm(x, w_fb, _STATE["cfg_fb"][x.shape[0]])


def skinny_kva(x: torch.Tensor, w_kva: torch.Tensor) -> torch.Tensor:
    if not _STATE["skinny_ready"]:
        ensure_skinny_compiled(x.device, x.shape[1])
    stats["skinny_kva"] += 1
    return _STATE["sk"].shape_dynamic_skinny_gemm(x, w_kva, _STATE["cfg_kva"][x.shape[0]])
