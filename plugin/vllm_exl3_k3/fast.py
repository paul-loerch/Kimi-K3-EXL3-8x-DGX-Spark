# SPDX-License-Identifier: AGPL-3.0-or-later
"""B24 step cuts: opt-in replacements for the small kernels of one decode step (PROFILE-rc0.md: 8.3 ms in ~3,500 kernels < 5 us).

Every switch is OFF by default; with a switch off the code path of the release tree is taken unchanged (byte-identical behaviour).

    K3_FAST_RMS=1          routed-expert RMSNorm + fp16 cast as ONE kernel (today: pow, mean, add, rsqrt, 2 x mul, the bf16->fp32 cast of the
                           weight and the fp32->fp16 cast of the result = 8 launches per MoE layer)
    K3_FAST_GLUE=1         exact glue removals of the MoE block: fp32 norm weight cached once; `y + s[slice]` and its cast to bf16 as one kernel
    K3_FAST_KDA_PRELUDE=1  the BF16 helper matvecs of a KDA layer (f_a 128 x 7168, b 12 x 7168, f_b 1536 x 128: today 5 cuBLAS kernels + 2 slice
                           copies) as 3 launches of one Triton gemv that writes straight into its destination

Numerics (STEP-CUTS.md section d has the argument for each):
  * add_cast and the cached weight are elementwise / a constant: bit-identical to the release path.
  * rms_f16 differs from the release path only in the fp32 summation order of mean(x^2) (one scalar per row, relative 1e-7); it is a
    deterministic function of its input, so all ranks still compute identical bits from the bit-identical AR#3 result.
  * gemv_bf16 accumulates in fp32 and rounds once to bf16, like the cuBLAS gemv it replaces; the summation order differs (<= 1 bf16 ulp on
    a few elements). f_a is rounded to bf16 before f_b is applied, as in the release path.

On a CPU (the plugin's tests) and without Triton every function runs its torch reference; the kernels are exercised by
tests/gpu/test_fast_gpu.py on a GB10.
"""
from __future__ import annotations

import os

import torch

try:  # the references and the dispatch must import without Triton (CPU tests of the plugin)
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None


def _flag(name: str) -> bool:
    v = os.environ.get(name, "0").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise RuntimeError(f"{name}={v!r}: allowed values are 0 (default, release path) and 1")


FAST_RMS = _flag("K3_FAST_RMS")
FAST_GLUE = _flag("K3_FAST_GLUE")
FAST_KDA_PRELUDE = _flag("K3_FAST_KDA_PRELUDE")

# launches per kind (diagnostics; the GPU test asserts the kernel path was taken)
stats = {"rms_kernel": 0, "rms_ref": 0, "add_cast_kernel": 0, "add_cast_ref": 0, "gemv_kernel": 0, "gemv_ref": 0}


def active() -> dict:
    return {"K3_FAST_RMS": FAST_RMS, "K3_FAST_GLUE": FAST_GLUE, "K3_FAST_KDA_PRELUDE": FAST_KDA_PRELUDE}


def _np2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _on_gpu(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda


def _row_stride(x: torch.Tensor) -> int:
    """Elements between two rows of a 2-D tensor whose rows are dense (a column slice of a contiguous buffer qualifies)."""
    assert x.dim() == 2 and (x.shape[1] == 1 or x.stride(1) == 1), (tuple(x.shape), x.stride())
    return x.stride(0) if x.shape[0] > 1 else x.shape[1]


# ---------------------------------------------------------------------------------------------------------------
# torch references (the CPU path; the definition of what each kernel computes)
# ---------------------------------------------------------------------------------------------------------------

def rms_f16_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """moe.rms_fp32(x, weight, eps).to(fp16), written out: x fp32 [T, N], weight bf16 or fp32 [N] -> fp16 [T, N]"""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(var + eps) * weight.float()).to(torch.float16)


def add_cast_reference(y: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(y + s) in fp32, one rounding to `dtype`: y, s fp32 [T, N]"""
    return (y + s).to(dtype)


def gemv_bf16_reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x bf16 [T, K], w bf16 [R, K] -> bf16 [T, R]: fp32 products and sums, one rounding to bf16"""
    return (x.float() @ w.float().t()).to(torch.bfloat16)


# ---------------------------------------------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _rms_f16_kernel(X, W, OUT, stride_xr, stride_or, eps, inv_n,
                        N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + row * stride_xr + offs, mask=mask, other=0.0)
        var = tl.sum(x * x, axis=0) * inv_n
        r = tl.rsqrt(var + eps)
        w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + row * stride_or + offs, (x * r * w).to(tl.float16), mask=mask)

    @triton.jit
    def _add_cast_bf16_kernel(Y, S, OUT, stride_yr, stride_sr, stride_or,
                              N: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        y = tl.load(Y + row * stride_yr + offs, mask=mask, other=0.0)
        s = tl.load(S + row * stride_sr + offs, mask=mask, other=0.0)
        tl.store(OUT + row * stride_or + offs, (y + s).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _gemv_bf16_kernel(X, W, OUT, stride_xr, stride_wr, stride_or, out_off, R,
                          K: tl.constexpr, RB: tl.constexpr, KB: tl.constexpr):
        t = tl.program_id(0)
        rows = tl.program_id(1) * RB + tl.arange(0, RB)
        rmask = rows < R
        acc = tl.zeros((RB,), dtype=tl.float32)
        for k0 in range(0, K, KB):
            ks = k0 + tl.arange(0, KB)
            kmask = ks < K
            x = tl.load(X + t * stride_xr + ks, mask=kmask, other=0.0).to(tl.float32)
            w = tl.load(W + rows[:, None] * stride_wr + ks[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        tl.store(OUT + t * stride_or + out_off + rows, acc.to(tl.bfloat16), mask=rmask)


GEMV_ROWS_MAX = 16          # decode-sized steps only (the coop limit of the MoE block): one program per token row; prefill keeps cuBLAS GEMM


def gemv_tile(R: int, K: int) -> tuple[int, int]:
    """(rows per program, columns per iteration) of the gemv kernel: 4096 products per iteration. Depends on the shape only (CUDA-graph safe)."""
    if K >= 2048:
        return 4, 1024                       # f_a / b: 7168 columns -> 7 iterations, 32 / 3 programs
    kb = _np2(K)
    return max(1, min(64, 4096 // kb)), kb   # f_b: 128 columns -> 32 rows per program, 48 programs


# ---------------------------------------------------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------------------------------------------------

def rms_f16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm of fp32 rows with a bf16 weight, result in fp16 (the input of the routed up projection). x may be a column slice of the AR#3 buffer."""
    assert x.dtype == torch.float32 and x.dim() == 2 and weight.shape[-1] == x.shape[1]
    if not _on_gpu(x):
        stats["rms_ref"] += 1
        return rms_f16_reference(x, weight, eps)
    T, N = x.shape
    assert weight.dtype in (torch.bfloat16, torch.float32) and weight.is_contiguous()
    out = torch.empty((T, N), dtype=torch.float16, device=x.device)
    _rms_f16_kernel[(T,)](x, weight, out, _row_stride(x), N, float(eps), 1.0 / N, N=N, BLOCK=_np2(N), num_warps=8)
    stats["rms_kernel"] += 1
    return out


def add_cast(y: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(y + s).to(dtype) as one kernel for dtype bf16 (bit-identical to the two torch kernels it replaces); other dtypes use torch."""
    assert y.dtype == torch.float32 and s.dtype == torch.float32 and y.shape == s.shape and y.dim() == 2
    if dtype != torch.bfloat16 or not _on_gpu(y):
        stats["add_cast_ref"] += 1
        return add_cast_reference(y, s, dtype)
    T, N = y.shape
    out = torch.empty((T, N), dtype=dtype, device=y.device)
    _add_cast_bf16_kernel[(T,)](y, s, out, _row_stride(y), _row_stride(s), N, N=N, BLOCK=_np2(N), num_warps=4)
    stats["add_cast_kernel"] += 1
    return out


def gemv_bf16_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, out_off: int) -> None:
    """out[:, out_off:out_off + R] = bf16(x @ w^T): x bf16 [T, K] (rows dense), w bf16 [R, K] contiguous, out bf16 [T, >= out_off + R] contiguous"""
    assert x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and out.dtype == torch.bfloat16, (x.dtype, w.dtype, out.dtype)
    R, K = w.shape
    assert x.shape[1] == K and out.shape[0] == x.shape[0] and out.shape[1] >= out_off + R
    if not _on_gpu(x):
        stats["gemv_ref"] += 1
        out[:, out_off:out_off + R] = gemv_bf16_reference(x, w)
        return
    assert w.is_contiguous() and out.is_contiguous()
    rb, kb = gemv_tile(R, K)
    _gemv_bf16_kernel[(x.shape[0], -(-R // rb))](x, w, out, _row_stride(x), K, out.shape[1], int(out_off), R, K=K, RB=rb, KB=kb, num_warps=4)
    stats["gemv_kernel"] += 1


def gemv_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    gemv_bf16_into(x, w, out, 0)
    return out


# ---------------------------------------------------------------------------------------------------------------
# KDA prelude: f_b_proj (stock BF16 linear, 1536 x 128 per rank) through the same gemv
# ---------------------------------------------------------------------------------------------------------------

def install_kda_prelude(model: torch.nn.Module) -> int:
    """K3_FAST_KDA_PRELUDE=1: rebind `f_b_proj.forward` of every KDA layer (module with in_proj_qkvgfab + f_b_proj) to the Triton gemv.
    Only a plain BF16 weight without bias is taken; anything else keeps the stock forward. Returns the number of layers rebound."""
    if not FAST_KDA_PRELUDE:
        return 0
    n = 0
    for m in model.modules():
        fb = getattr(m, "f_b_proj", None)
        if fb is None or not hasattr(m, "in_proj_qkvgfab"):
            continue
        w = getattr(fb, "weight", None)
        if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or w.dim() != 2 or getattr(fb, "bias", None) is not None:
            continue
        tuple_out = bool(getattr(fb, "return_bias", True))            # KimiK3DeltaAttention reads `self.f_b_proj(f_a)[0]`

        def forward(x, _w=w.data, _tuple=tuple_out, _stock=fb.forward):
            if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[0] > GEMV_ROWS_MAX:
                return _stock(x)
            y = gemv_bf16(x, _w)
            return (y, None) if _tuple else y

        fb.forward = forward
        fb._k3_fast_prelude = True
        n += 1
    return n
