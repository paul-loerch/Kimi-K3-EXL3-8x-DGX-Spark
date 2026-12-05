# SPDX-License-Identifier: AGPL-3.0-or-later
"""B35: fewer graph nodes in one decode step, BIT-IDENTICAL only (k3-fuse-notes/INVENTORY.md). Three switches, all OFF by default.

    K3_FUSE_RMS=1      routed-expert RMS norm: `pow` and `mean` stay the framework's two kernels (the reduction is not touched, so `var` is the
                       release path's by construction); `+ eps`, rsqrt, the two multiplications and the cast to fp16 are ONE kernel. 7 -> 3 nodes.
            =2         the same with `+ eps` and rsqrt left to the framework as well (7 -> 5): the fallback if the exhaustive GPU test of the
                       kernel's rsqrt against torch.rsqrt fails (GPU-TEST.md F1a).
    K3_FUSE_INTO=1     existing entry points only, nothing new computed: (a) at one row the EXL3 segments of a merged projection write through
                       BC_LinearEXL3.run into slices of ONE fp16 row, which is cast once (n casts -> 1); (b) the expert kernel writes its sum
                       straight into the AR#3 payload and the shared experts' result is cast into its slice (no torch.cat).
    K3_FUSE_BF16IN=1   at one row a bf16 activation goes to the EXL3 dense kernel as it is; the kernel's input stage converts on load
                       (kernel/fuse-bf16in.patch). Needs the extension built with that patch; refuses to run without it.

Unlike fast.py's switches these are module attributes read AT EVERY CALL: `fuse.set(rms=1)` changes the path of the next eager call in the same
process (tests/gpu/fuse_layer_check.py compares both paths on the same tensors). A CUDA graph keeps the path it was captured with.
With every switch off no line of the release path changes (tests/test_fuse.py records the calls).

What is exact by construction and what the GPU decides is in INVENTORY.md section 4 and GPU-TEST.md; on a CPU every function here runs the
release expression itself, so the CPU tests show the plumbing and the references, NOT the kernels.
"""
from __future__ import annotations

import logging
import os
import threading

import torch

log = logging.getLogger("vllm.k3")

try:  # the references and the dispatch must import without Triton (CPU tests of the plugin)
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None


def _mode(name: str, allowed: tuple) -> int:
    v = os.environ.get(name, "0").strip() or "0"
    if v not in tuple(str(a) for a in allowed):
        raise RuntimeError(f"{name}={v!r}: allowed values are {', '.join(str(a) for a in allowed)} (0 = default, release path)")
    return int(v)


RMS = _mode("K3_FUSE_RMS", (0, 1, 2))
INTO = _mode("K3_FUSE_INTO", (0, 1))
INTO_M = _mode("K3_FUSE_INTO_M", (0, 1))   # B46: contiguous multi-row (2<=M<=16) EXL3 segment fusion + 1-launch pack-cast
BF16IN = _mode("K3_FUSE_BF16IN", (0, 1))

# K3_FUSE_CHECK=1 (diagnostic, off by default): every EAGER fused call (never inside CUDA-graph capture, so never in a replayed decode step)
# also runs the release path on the same tensors and compares bit patterns. In the engine this covers the eager warm-up forward of every
# capture size and every prefill, on all ranks, with the real 8-rank sums: the in-process identity check the gate cannot give for the
# switches that only act at one row. A mismatch is logged as an ERROR; the result of the fused path is used either way.
CHECK = _mode("K3_FUSE_CHECK", (0, 1))
check_stats = {"compared": 0, "different": 0}
_check_lock = threading.Lock()

# calls per kind (diagnostics; the GPU check asserts that the kernel / the fused path was taken)
stats = {"rms_tail_kernel": 0, "rms_tail_ref": 0, "segs_into": 0, "segs_into_m": 0, "ar3_direct": 0, "bf16_in": 0}


def active() -> dict:
    return {"K3_FUSE_RMS": RMS, "K3_FUSE_INTO": INTO, "K3_FUSE_INTO_M": INTO_M, "K3_FUSE_BF16IN": BF16IN}


def set(rms: int | None = None, into: int | None = None, bf16in: int | None = None, into_m: int | None = None) -> dict:  # noqa: A001 (the module is always used as fuse.set)
    """Change switches at run time (tests, the GPU layer check). Returns the previous values as keyword arguments for a later set(**prev)."""
    global RMS, INTO, INTO_M, BF16IN
    prev = {"rms": RMS, "into": INTO, "into_m": INTO_M, "bf16in": BF16IN}
    if rms is not None:
        assert rms in (0, 1, 2), rms
        RMS = int(rms)
    if into is not None:
        assert into in (0, 1), into
        INTO = int(into)
    if into_m is not None:
        assert into_m in (0, 1), into_m
        INTO_M = int(into_m)
    if bf16in is not None:
        assert bf16in in (0, 1), bf16in
        BF16IN = int(bf16in)
    return prev


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def self_check(what: str, got: torch.Tensor, release_fn) -> bool:
    """K3_FUSE_CHECK: release_fn() recomputes `got` on the release path (it must not read the switches: the callers pass the release
    expressions themselves); True when the bit patterns are equal. Host sync: callers skip it while a CUDA graph is being captured."""
    ref = release_fn()
    same = got.dtype == ref.dtype and got.shape == ref.shape and bool(torch.equal(_bits(got), _bits(ref)))
    with _check_lock:
        check_stats["compared"] += 1
        n = check_stats["compared"]
        check_stats["different"] += 0 if same else 1
    if not same:
        nd = int((_bits(got) != _bits(ref)).sum()) if got.dtype == ref.dtype and got.shape == ref.shape else -1
        log.error("[k3 fuse check] %s: fused != release path (%d of %d elements differ; %s %s); switches %s",
                  what, nd, got.numel(), tuple(got.shape), got.dtype, active())
    elif n in (1, 10, 100, 1000, 10000):
        log.info("[k3 fuse check] %d eager comparisons, %d different (last: %s)", n, check_stats["different"], what)
    return same


def _np2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _on_gpu(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda


def _row_stride(x: torch.Tensor) -> int:
    assert x.dim() == 2 and (x.shape[1] == 1 or x.stride(1) == 1), (tuple(x.shape), x.stride())
    return x.stride(0) if x.shape[0] > 1 else x.shape[1]


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_RMS: the elementwise tail of moe.rms_fp32(...).to(fp16)
# ---------------------------------------------------------------------------------------------------------------

def rms_tail_reference(x: torch.Tensor, var: torch.Tensor, w32: torch.Tensor, eps: float) -> torch.Tensor:
    """The release expression after `var = x.pow(2).mean(-1, keepdim=True)`: x fp32 [T, N], var fp32 [T, 1], w32 fp32 [N] -> fp16 [T, N]"""
    return (x * torch.rsqrt(var + eps) * w32).to(torch.float16)


def scale_tail_reference(x: torch.Tensor, r: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
    """mode 2: r = rsqrt(var + eps) computed by the framework; ((x * r) * w32) and one rounding to fp16"""
    return (x * r * w32).to(torch.float16)


if triton is not None:

    @triton.jit
    def _rms_tail_kernel(X, V, W, OUT, stride_xr, stride_or, eps,
                         N: tl.constexpr, BLOCK: tl.constexpr, RSQRT: tl.constexpr, OUT16: tl.constexpr):
        # One program per row. No reduction here: V holds one fp32 per row, computed by the framework's pow + mean.
        # Operation order = the release expression: (var + eps) -> rsqrt -> (x * r) -> (* w) -> fp16. No multiplication feeds an addition,
        # so there is nothing a compiler could contract into a fused multiply-add.
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        v = tl.load(V + row)
        if RSQRT:
            r = tl.rsqrt(v + eps)
        else:
            r = v
        x = tl.load(X + row * stride_xr + offs, mask=mask, other=0.0)
        w = tl.load(W + offs, mask=mask, other=0.0)
        y = (x * r) * w
        if OUT16:
            tl.store(OUT + row * stride_or + offs, y.to(tl.float16), mask=mask)
        else:                                      # probe only (rsqrt_probe): the fp32 value before the cast
            tl.store(OUT + row * stride_or + offs, y, mask=mask)


def _tail(x: torch.Tensor, v: torch.Tensor, w32: torch.Tensor, eps: float, with_rsqrt: bool) -> torch.Tensor:
    assert x.dtype == torch.float32 and v.dtype == torch.float32 and w32.dtype == torch.float32, (x.dtype, v.dtype, w32.dtype)
    assert x.dim() == 2 and v.shape == (x.shape[0], 1) and w32.shape == (x.shape[1],), (tuple(x.shape), tuple(v.shape), tuple(w32.shape))
    if not _on_gpu(x):
        stats["rms_tail_ref"] += 1
        return rms_tail_reference(x, v, w32, eps) if with_rsqrt else scale_tail_reference(x, v, w32)
    T, N = x.shape
    assert w32.is_contiguous() and v.is_contiguous()
    out = torch.empty((T, N), dtype=torch.float16, device=x.device)
    _rms_tail_kernel[(T,)](x, v, w32, out, _row_stride(x), N, float(eps), N=N, BLOCK=_np2(N), RSQRT=bool(with_rsqrt), OUT16=True, num_warps=8)
    stats["rms_tail_kernel"] += 1
    return out


def rsqrt_probe(var: torch.Tensor, eps: float) -> torch.Tensor:
    """GPU test F1a: the tail kernel's own `rsqrt(var + eps)` as fp32, one value per row (x = w = 1, so (1 * r) * 1 = r exactly, stored without
    the cast). var fp32 [T, 1] -> fp32 [T, 1]. On a CPU: the torch expression."""
    assert var.dtype == torch.float32 and var.dim() == 2 and var.shape[1] == 1 and var.is_contiguous()
    if not _on_gpu(var):
        return torch.rsqrt(var + eps)
    T = var.shape[0]
    one = torch.ones((1,), dtype=torch.float32, device=var.device)
    out = torch.empty((T, 1), dtype=torch.float32, device=var.device)
    _rms_tail_kernel[(T,)](one, var, one, out, 0, 1, float(eps), N=1, BLOCK=1, RSQRT=True, OUT16=False, num_warps=1)
    return out


def rms_tail(x: torch.Tensor, var: torch.Tensor, w32: torch.Tensor, eps: float) -> torch.Tensor:
    """K3_FUSE_RMS=1: (x * rsqrt(var + eps) * w32).to(fp16) as one kernel; x may be a column slice of the AR#3 buffer"""
    return _tail(x, var, w32, eps, True)


def scale_tail(x: torch.Tensor, r: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
    """K3_FUSE_RMS=2: (x * r * w32).to(fp16) as one kernel"""
    return _tail(x, r, w32, 0.0, False)


def rms_f16(x: torch.Tensor, w32: torch.Tensor, eps: float, mode: int) -> torch.Tensor:
    """The routed-expert norm of the MoE block with the switch on. The first line is moe.rms_fp32's own: the reduction is not replaced."""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    if mode == 2:
        return scale_tail(x, torch.rsqrt(var + eps), w32)
    return rms_tail(x, var, w32, eps)


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_INTO (a): the EXL3 segments of a merged projection into one fp16 row, one cast
# ---------------------------------------------------------------------------------------------------------------

def into_plan(segs) -> tuple[int, int] | None:
    """(lo, hi) = the column range from the first to the last EXL3 segment, or None when there is nothing to save (fewer than two EXL3
    segments, or a matrix object without the run-into entry). Depends on the layer only."""
    ex = [s for s in segs if s.kind == "exl3"]
    if len(ex) < 2 or not all(hasattr(s.mat, "run_into") for s in ex):
        return None
    return ex[0].off, ex[-1].off + ex[-1].rows


def segs_into(segs, xin: torch.Tensor, y: torch.Tensor, lo: int, hi: int) -> None:
    """One row. Every EXL3 segment's kernel writes its fp16 result at its own columns of ONE fp16 row (the same launch as run_alloc's, another
    output address), then y[:, lo:hi] gets that row with one cast: per element the cast the release path applies segment by segment. Columns
    of [lo, hi) that belong to a non-EXL3 segment receive an unspecified value here and are overwritten by that segment afterwards."""
    assert xin.shape[0] == 1 and y.shape[0] == 1
    y16 = torch.empty((1, hi - lo), dtype=torch.float16, device=y.device)
    for s in segs:
        if s.kind == "exl3":
            s.mat.run_into(xin, y16[:, s.off - lo:s.off - lo + s.rows])
    y[:, lo:hi] = y16
    stats["segs_into"] += 1


INTO_M_MAX_ROWS = 16

if triton is not None:

    @triton.jit
    def _pack_segs_fp16_kernel(
        FLAT_ptr,     # *fp16 flat buffer of concatenated contiguous [M, rows_i] segments
        Y_ptr,        # *bf16/fp16 output [M, out_stride]
        y_stride,
        M,
        S0_SRC, S0_DST, S0_LEN,
        S1_SRC, S1_DST, S1_LEN,
        S2_SRC, S2_DST, S2_LEN,
        S3_SRC, S3_DST, S3_LEN,
        N_SEGS: tl.constexpr,
        MAX_LEN: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Pack up to 4 contiguous [M, rows_i] fp16 segment chunks into y[:, dst_i:dst_i+rows_i] in ONE launch."""
        seg_id = tl.program_id(0)
        blk = tl.program_id(1)
        row = tl.program_id(2).to(tl.int64)
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        if seg_id == 0:
            s_len, s_src, s_dst = S0_LEN, S0_SRC, S0_DST
        elif seg_id == 1:
            s_len, s_src, s_dst = S1_LEN, S1_SRC, S1_DST
        elif seg_id == 2:
            s_len, s_src, s_dst = S2_LEN, S2_SRC, S2_DST
        else:
            s_len, s_src, s_dst = S3_LEN, S3_SRC, S3_DST
        mask = offs < s_len
        vals = tl.load(FLAT_ptr + s_src + row * s_len + offs, mask=mask, other=0.0)
        tl.store(Y_ptr + row * y_stride + s_dst + offs, vals.to(Y_ptr.dtype.element_ty), mask=mask)


def into_m_plan(segs) -> tuple[int, list[tuple[int, int, int]]] | None:
    """B46: multi-row EXL3 segment plan (2 <= M <= 16). Each EXL3 segment gets a 100%-contiguous [M, rows]
    chunk inside one flat fp16 allocation (zero stride hazard for exl3_gemm!), then 1 Triton kernel packs &
    casts all segments into y in a single launch (saves 1..3 slice-copy/cast graph nodes per merged layer)."""
    ex = [s for s in segs if s.kind == "exl3"]
    if not (2 <= len(ex) <= 4) or not all(hasattr(s.mat, "run_into_m") for s in ex):
        return None
    total_cols = sum(s.rows for s in ex)
    meta = []
    col_acc = 0
    for s in ex:
        meta.append((col_acc, s.off, s.rows))
        col_acc += s.rows
    return total_cols, meta


def segs_into_m(segs, xin: torch.Tensor, y: torch.Tensor, total_cols: int, meta: list[tuple[int, int, int]]) -> None:
    """Multi-row (2 <= M <= 16) contiguous segment execution + 1-launch pack-cast into y."""
    M = int(xin.shape[0])
    assert 2 <= M <= INTO_M_MAX_ROWS and y.shape[0] == M and y.stride(1) == 1
    y16_flat = torch.empty((M * total_cols,), dtype=torch.float16, device=y.device)
    src_offs = []
    idx = 0
    for s in segs:
        if s.kind == "exl3":
            col_acc, _, rows = meta[idx]
            src_off = col_acc * M
            src_offs.append((src_off, s.off, rows))
            buf = y16_flat[src_off:src_off + M * rows].view(M, rows)
            s.mat.run_into_m(xin, buf)
            idx += 1
    if _on_gpu(y):
        n_segs = len(src_offs)
        padded = list(src_offs) + [(0, 0, 0)] * (4 - n_segs)
        max_len = max(r for _, _, r in src_offs)
        BLOCK = 512
        grid = (n_segs, (max_len + BLOCK - 1) // BLOCK, M)
        _pack_segs_fp16_kernel[grid](
            y16_flat, y, y.stride(0), M,
            padded[0][0], padded[0][1], padded[0][2],
            padded[1][0], padded[1][1], padded[1][2],
            padded[2][0], padded[2][1], padded[2][2],
            padded[3][0], padded[3][1], padded[3][2],
            N_SEGS=n_segs, MAX_LEN=max_len, BLOCK=BLOCK, num_warps=4,
        )
    else:
        for src_off, dst_off, rows in src_offs:
            y[:, dst_off:dst_off + rows] = y16_flat[src_off:src_off + M * rows].view(M, rows)
    stats["segs_into_m"] += 1


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_INTO (b): the AR#3 payload [P | s] without torch.cat
# ---------------------------------------------------------------------------------------------------------------

_payloads: dict = {}


def ar3_payload(device, rows_max: int, width: int) -> torch.Tensor:
    """fp32 [rows_max, width], one per device and thread (a worker process has one; the CPU tests run eight ranks as threads). Layers run one
    after another and the all-reduce consumes the payload before the next layer writes it, like the expert kernel's own output buffer."""
    key = (str(device), rows_max, width, threading.get_ident())
    t = _payloads.get(key)
    if t is None:
        t = _payloads[key] = torch.zeros((rows_max, width), dtype=torch.float32, device=device)
    return t


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_BF16IN: which tensors go to the dense kernel uncast
# ---------------------------------------------------------------------------------------------------------------

_bf16_ok: bool | None = None


def bf16_in_ready() -> bool:
    """True when the loaded extension takes bfloat16 input (built with kernel/fuse-bf16in.patch). With the switch on and an extension
    without it this raises: silently casting would hide that the switch does nothing."""
    global _bf16_ok
    if _bf16_ok is None:
        from . import exl3_ops as ops
        if ops.has_bf16_in():
            _bf16_ok = True
        else:
            raise RuntimeError("K3_FUSE_BF16IN=1 but the loaded exllamav3_ext has no bfloat16 input stage (exl3_gemm_bf16_in): mount the "
                               "extension built with kernel/fuse-bf16in.patch (EXL3_OVERLAY_DIR), or unset K3_FUSE_BF16IN")
    return True


def pass_bf16(x2: torch.Tensor) -> bool:
    """One contiguous bf16 row: the shape the patched kernel serves on the graph-captured path (BC_LinearEXL3::run_gr, numel == last dim)"""
    if not BF16IN or x2.dtype != torch.bfloat16 or x2.numel() != x2.shape[-1] or not x2.is_contiguous():
        return False
    if bf16_in_ready():
        stats["bf16_in"] += 1
        return True
    return False
