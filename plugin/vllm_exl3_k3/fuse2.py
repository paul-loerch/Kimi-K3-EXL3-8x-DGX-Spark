# SPDX-License-Identifier: AGPL-3.0-or-later
"""B36: second round of BIT-IDENTICAL step fusions (k3-fuse2-notes/PLAN.md). Three switches, all OFF by default; round 1's switches
(fuse.py: K3_FUSE_RMS / K3_FUSE_INTO / K3_FUSE_BF16IN, and the diagnostic K3_FUSE_CHECK) are not touched and combine freely with these.

    K3_FUSE_MASK=1    MLA empty-shard mask (vLLM v1/attention/ops/dcp.py mask_dcp_empty_shards_, 8 kernels per MLA layer): the 7 kernels that
                      compute the boolean row mask run in the FIRST MLA layer of each forward; the other 23 layers reuse that tensor and run only
                      their masked_fill_. 192 -> 31 nodes per step. Exact by construction (integer ops on the same tensors, no rounding).
    K3_FUSE_PREP=1    the three casts in front of the routed-expert kernel (z fp32 -> fp16, ids int32 -> int64, weights fp32 -> fp16) as ONE
                      elementwise kernel after top-k. 276 -> 92 nodes. Exact if Triton's fp32 -> fp16 store is torch's cast: exhaustive GPU test.
    K3_FUSE_MMOUT=1   one row: a BF16 segment of a merged projection is computed by torch.mm straight into its columns of the output row instead
                      of F.linear + slice copy. 162 nodes. Same aten function (addmm_out_cuda_impl) with another result tensor; whether cuBLAS's
                      result depends on ldc / the output address is decided on the GPU (GPU-TEST.md), not here.

Like fuse.py these are module attributes read AT EVERY CALL (`fuse2.set(mask=1)`; a CUDA graph keeps the path it was captured with). With every
switch off no line of k3-serve-fuse's path changes (tests/test_fuse2.py records the calls). K3_FUSE_CHECK=1 (fuse.py) also covers these switches:
every eager fused call is recomputed on the release path and compared bit for bit.

On a CPU the PREP kernel is replaced by an emulation of its index arithmetic with torch's casts, so CPU tests show the plumbing and the
addressing, NOT that the GPU kernel rounds like the framework.
"""
from __future__ import annotations

import logging
import threading

import torch

from . import fuse
from .fuse import _mode, _np2, _on_gpu, triton, tl

log = logging.getLogger("vllm.k3")

MASK = _mode("K3_FUSE_MASK", (0, 1))
PREP = _mode("K3_FUSE_PREP", (0, 1))
MMOUT = _mode("K3_FUSE_MMOUT", (0, 1))

stats = {"mask_computed": 0, "mask_reused": 0, "mask_passthrough": 0, "prep_kernel": 0, "prep_emulated": 0, "mm_into": 0, "mm_refused": 0}


def active() -> dict:
    return {"K3_FUSE_MASK": MASK, "K3_FUSE_PREP": PREP, "K3_FUSE_MMOUT": MMOUT}


def set(mask: int | None = None, prep: int | None = None, mmout: int | None = None) -> dict:  # noqa: A001 (used as fuse2.set)
    """Change switches at run time (tests, the GPU layer check). Returns the previous values for a later set(**prev)."""
    global MASK, PREP, MMOUT
    prev = {"mask": MASK, "prep": PREP, "mmout": MMOUT}
    for name, v in (("mask", mask), ("prep", prep), ("mmout", mmout)):
        if v is not None:
            assert v in (0, 1), (name, v)
    if mask is not None:
        MASK = int(mask)
    if prep is not None:
        PREP = int(prep)
    if mmout is not None:
        MMOUT = int(mmout)
    return prev


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_MASK: the MLA empty-shard mask once per forward
# ---------------------------------------------------------------------------------------------------------------

_tls = threading.local()            # the role of the MLA layer whose combine is running in this thread (None: not a wrapped call)
_mask_cache: dict = {}              # thread -> (key, rows): written by the producer, read by the consumers of the same forward
_orig = {}                          # "mask": vLLM's mask_dcp_empty_shards_ as it was before install_mask
_installed: list = []               # (manager, original combine, role) of every wrapped MLA layer


def _dcp():
    from vllm.v1.attention.ops import dcp
    return dcp


def empty_rows(lse: torch.Tensor, seq_lens: torch.Tensor, query_start_loc: torch.Tensor) -> torch.Tensor:
    """The boolean row mask of vLLM's mask_dcp_empty_shards_, line by line (tests/test_fuse2.py compares the source with the image's dcp.py)"""
    row_indices = torch.arange(
        lse.shape[0], device=lse.device, dtype=query_start_loc.dtype
    )
    sequence_indices = torch.searchsorted(
        query_start_loc[1:], row_indices, right=True
    ).clamp_max(seq_lens.shape[0] - 1)
    empty_rows = (row_indices >= query_start_loc[-1]) | (
        seq_lens[sequence_indices] == 0
    )
    return empty_rows


def _mask_key(lse: torch.Tensor, seq_lens: torch.Tensor, qsl: torch.Tensor) -> tuple:
    """Everything empty_rows reads: the row count, and the identity / layout of the two metadata tensors (their contents are not compared:
    [A] nothing writes them between two MLA layers of one forward; K3_FUSE_CHECK recomputes every eager reuse)"""
    def t(x):
        return (x.data_ptr(), tuple(x.shape), tuple(x.stride()), x.dtype, str(x.device))
    return (int(lse.shape[0]), str(lse.device), t(seq_lens), t(qsl))


def mask_entry(lse: torch.Tensor, seq_lens: torch.Tensor | None, query_start_loc: torch.Tensor | None) -> None:
    """Bound as vllm.v1.attention.ops.dcp.mask_dcp_empty_shards_ by install_mask. Outside a wrapped MLA combine, or with the switch off: vLLM's
    function, unchanged."""
    role = getattr(_tls, "role", None)
    if not MASK or role is None:
        stats["mask_passthrough"] += 1
        return _orig["mask"](lse, seq_lens, query_start_loc)
    produce, last = role
    tid = threading.get_ident()
    if not _dcp()._validate_dcp_empty_shard_args(seq_lens, query_start_loc):     # vLLM's own validation: no mask requested
        if last:
            _mask_cache.pop(tid, None)
        return
    if seq_lens.shape[0] == 0:                                                     # vLLM's own branch, unchanged
        lse.fill_(float("-inf"))
        if last:
            _mask_cache.pop(tid, None)
        return
    key = _mask_key(lse, seq_lens, query_start_loc)
    rows = None
    if not produce:
        hit = _mask_cache.get(tid)
        if hit is not None and hit[0] == key:
            rows = hit[1]
            stats["mask_reused"] += 1
            if fuse.CHECK and not _capturing():
                fuse.self_check("MLA empty-shard mask (reused)", rows, lambda: empty_rows(lse, seq_lens, query_start_loc))
    if rows is None:
        rows = empty_rows(lse, seq_lens, query_start_loc)
        stats["mask_computed"] += 1
        if produce:
            _mask_cache[tid] = (key, rows)
    lse.masked_fill_(rows[:, None], float("-inf"))
    if last:
        _mask_cache.pop(tid, None)


def _wrap_combine(fn, role):
    def combine(*args, **kwargs):
        if not MASK:
            return fn(*args, **kwargs)
        prev = getattr(_tls, "role", None)
        _tls.role = role
        try:
            return fn(*args, **kwargs)
        finally:
            _tls.role = prev
    combine._k3_fuse2_inner = fn
    return combine


def install_mask(model: torch.nn.Module) -> int:
    """Wrap the DCP combine of every MLA layer of `model` (module order = layer order): the first is the producer, the last drops the cache.
    Binds mask_entry as dcp.mask_dcp_empty_shards_ (looked up at call time by dcp._cp_lse_common). Returns the number of wrapped layers.
    Idempotent. With K3_FUSE_MASK=0 at run time every wrapped call is the original call."""
    dcp = _dcp()
    if "mask" not in _orig:
        _orig["mask"] = dcp.mask_dcp_empty_shards_
        dcp.mask_dcp_empty_shards_ = mask_entry
    mgrs, seen = [], {}                                 # (a dict: the module-level set() is the switch setter)
    for _, m in model.named_modules():
        mgr = getattr(m, "dcp_manager", None)
        if mgr is not None and hasattr(mgr, "combine") and id(mgr) not in seen:
            seen[id(mgr)] = True
            mgrs.append(mgr)
    for i, mgr in enumerate(mgrs):
        if getattr(mgr.combine, "_k3_fuse2_inner", None) is not None:
            continue
        role = (i == 0, i == len(mgrs) - 1)
        _installed.append((mgr, mgr.combine, role))
        mgr.combine = _wrap_combine(mgr.combine, role)
    return len(mgrs)


def uninstall_mask() -> None:
    """Back to vLLM's objects (tests)"""
    for mgr, fn, _ in _installed:
        mgr.combine = fn
    _installed.clear()
    _mask_cache.clear()
    if "mask" in _orig:
        _dcp().mask_dcp_empty_shards_ = _orig.pop("mask")


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_PREP: z16, sel, rw for the expert kernel in one launch
# ---------------------------------------------------------------------------------------------------------------

def prep_reference(buf: torch.Tensor, E: int, topk_ids: torch.Tensor, topk_w: torch.Tensor):
    """The release path's three casts (moe.py Exl3KimiMoE.forward + Exl3LatentExperts.forward)"""
    return buf[:, E:].to(torch.float16), topk_ids.to(torch.int64), topk_w.to(torch.float16)


if triton is not None:

    @triton.jit
    def _prep_kernel(BUF, IDS, W, Z16, SEL, RW, stride_b, stride_i, stride_w, E,
                     L: tl.constexpr, BL: tl.constexpr, K: tl.constexpr, BK: tl.constexpr):
        # One program per row; three unary maps, nothing else: fp32 -> fp16 (store conversion, round to nearest even), int32 -> int64
        # (sign extension), fp32 -> fp16. Outputs are dense [T, L], [T, K], [T, K] like the framework's casts produce.
        row = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, BL)
        mo = o < L
        z = tl.load(BUF + row * stride_b + E + o, mask=mo, other=0.0)
        tl.store(Z16 + row * L + o, z.to(tl.float16), mask=mo)
        k = tl.arange(0, BK)
        mk = k < K
        ids = tl.load(IDS + row * stride_i + k, mask=mk, other=0)
        tl.store(SEL + row * K + k, ids.to(tl.int64), mask=mk)
        w = tl.load(W + row * stride_w + k, mask=mk, other=0.0)
        tl.store(RW + row * K + k, w.to(tl.float16), mask=mk)


def _prep_emulate(buf, E, ids, w, z16, sel, rw):
    """CPU stand-in of _prep_kernel: the same flat addresses (row * stride + E + o; row * L + o; row * K + k) read and written through 1-D
    views of the storages, the conversions are torch's. Shows that the kernel's addressing reaches the release path's elements."""
    T, L, K = z16.shape[0], z16.shape[1], sel.shape[1]
    fb = torch.as_strided(buf, (buf.untyped_storage().nbytes() // 4 - buf.storage_offset(),), (1,))
    fi = torch.as_strided(ids, (ids.untyped_storage().nbytes() // 4 - ids.storage_offset(),), (1,))
    fw = torch.as_strided(w, (w.untyped_storage().nbytes() // 4 - w.storage_offset(),), (1,))
    o, k = torch.arange(L), torch.arange(K)
    for row in range(T):
        z16.view(-1)[row * L + o] = fb[row * buf.stride(0) + E + o].to(torch.float16)
        sel.view(-1)[row * K + k] = fi[row * ids.stride(0) + k].to(torch.int64)
        rw.view(-1)[row * K + k] = fw[row * w.stride(0) + k].to(torch.float16)


def prep(buf: torch.Tensor, E: int, topk_ids: torch.Tensor, topk_w: torch.Tensor):
    """K3_FUSE_PREP=1: (z16 [T, L] fp16, sel [T, K] int64, rw [T, K] fp16) from the AR#2 result buf [T, E + L] fp32, top-k ids int32 and weights
    fp32, in one launch"""
    assert buf.dtype == torch.float32 and buf.dim() == 2 and buf.stride(1) == 1, (buf.dtype, tuple(buf.shape), buf.stride())
    assert topk_ids.dtype == torch.int32 and topk_w.dtype == torch.float32, (topk_ids.dtype, topk_w.dtype)
    assert topk_ids.shape == topk_w.shape and topk_ids.shape[0] == buf.shape[0], (tuple(topk_ids.shape), tuple(topk_w.shape), tuple(buf.shape))
    assert topk_ids.stride(1) == 1 and topk_w.stride(1) == 1, (topk_ids.stride(), topk_w.stride())
    T, L, K = buf.shape[0], buf.shape[1] - E, topk_ids.shape[1]
    dev = buf.device
    z16 = torch.empty((T, L), dtype=torch.float16, device=dev)
    sel = torch.empty((T, K), dtype=torch.int64, device=dev)
    rw = torch.empty((T, K), dtype=torch.float16, device=dev)
    if T == 0:
        return z16, sel, rw
    if _on_gpu(buf):
        sb = buf.stride(0) if T > 1 else buf.shape[1]
        si = topk_ids.stride(0) if T > 1 else K
        sw = topk_w.stride(0) if T > 1 else K
        _prep_kernel[(T,)](buf, topk_ids, topk_w, z16, sel, rw, sb, si, sw, E, L=L, BL=_np2(L), K=K, BK=_np2(K), num_warps=4)
        stats["prep_kernel"] += 1
    else:
        _prep_emulate(buf, E, topk_ids, topk_w, z16, sel, rw)
        stats["prep_emulated"] += 1
    return z16, sel, rw


# ---------------------------------------------------------------------------------------------------------------
# K3_FUSE_MMOUT: BF16 segment straight into its columns (one row)
# ---------------------------------------------------------------------------------------------------------------

def mm_into_ok(x2: torch.Tensor, w: torch.Tensor, y: torch.Tensor, off: int, rows: int) -> bool:
    """Only the case the GPU check covers: one contiguous bf16 row, bf16 weight [rows, in] contiguous, bf16 output row, column offset and
    row width multiples of 8 elements (16 bytes: the alignment cuBLAS sees is the one of a fresh allocation's row)"""
    ok = (x2.dim() == 2 and x2.shape[0] == 1 and y.shape[0] == 1 and x2.dtype == w.dtype == y.dtype == torch.bfloat16
          and x2.is_contiguous() and w.is_contiguous() and y.is_contiguous() and w.shape[0] == rows
          and off % 8 == 0 and y.shape[1] % 8 == 0 and off + rows <= y.shape[1])
    if not ok:
        stats["mm_refused"] += 1
    return ok


def mm_into(x2: torch.Tensor, w: torch.Tensor, y: torch.Tensor, off: int, rows: int) -> None:
    """y[:, off:off + rows] = F.linear(x2, w) without the copy: F.linear(2-D, no bias) is at::matmul -> at::mm; this is at::mm_out on the view"""
    torch.mm(x2, w.t(), out=y[:, off:off + rows])
    stats["mm_into"] += 1
