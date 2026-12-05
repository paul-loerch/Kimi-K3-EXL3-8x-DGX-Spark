# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU-facing helpers: ExLlamaV3 extension access, LinearEXL3 handles, expert pointer tables, MoE scratch.

Everything that touches the compiled ExLlamaV3 extension is here, behind functions that tests replace with dense-matrix fakes.

The kernel ABIs used below are the ones verified on a GB10 by the SM121 EXL3 kernel suite (k3_common.py: coop_call, CoopScratch,
ExpertBank/ptr_table; bench_moe_tiers.py: run_layer). The namespace stubbing follows MiaAI's DeepSeek-V4.1 EXL3 overlay (exl3.py,
_install_exllamav3_namespace) and is AGPL-3.0 derived code.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

import torch

log = logging.getLogger("vllm.k3")

# The int32 marker the converter stores next to every trellis (uint32 0x83DCD12D viewed as int32). Only its presence matters to the kernels.
MUL1_MARKER_VALUE = 0x83DCD12D - (1 << 32)

# SiTU-GLU (K3): 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25), fp32 inside the kernels. Activation code 4 in exl3_moe_coop, 3 in exl3_moe (patched build).
COOP_ACT_SITU = 4
MOE_ACT_SITU = 3

_ext = None


def ext():
    """The compiled extension module (exllamav3_ext)."""
    global _ext
    if _ext is None:
        _ext = importlib.import_module("exllamav3_ext")
    return _ext


def _install_namespace() -> None:
    """Make `exllamav3.modules.quant.exl3.LinearEXL3` importable without executing exllamav3/__init__.py (it sets allocator options and pulls
    the model zoo). Only packages whose __init__ would do that are stubbed; .ext, .util and .modules.quant stay real."""
    if "exllamav3.modules.quant.exl3" in sys.modules:
        return
    spec = importlib.util.find_spec("exllamav3")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("the exllamav3 python package is not installed in this image (expected image exl3-serve:dev)")
    root = Path(list(spec.submodule_search_locations)[0])
    for name, path in (("exllamav3", root), ("exllamav3.modules", root / "modules"), ("exllamav3.model", root / "model")):
        if name in sys.modules:
            continue
        m = types.ModuleType(name)
        m.__file__ = str(path / "__init__.py")
        m.__package__ = name
        m.__path__ = [str(path)]
        sys.modules[name] = m
    if "exllamav3.model.config" not in sys.modules:
        c = types.ModuleType("exllamav3.model.config")
        c.__file__ = str(root / "model" / "config.py")
        c.__package__ = "exllamav3.model"
        c.Config = type("Config", (), {})

        class _InferParams:
            no_reconstruct = False

        class _NullConfig:
            infer_params = _InferParams()

        c.InferParams = _InferParams
        c.NullConfig = _NullConfig
        sys.modules[c.__name__] = c


def linear_cls():
    _install_namespace()
    return importlib.import_module("exllamav3.modules.quant.exl3").LinearEXL3


_marker_cache: dict = {}


def marker(device: torch.device) -> torch.Tensor:
    m = _marker_cache.get(device)
    if m is None:
        m = torch.tensor(MUL1_MARKER_VALUE, dtype=torch.int32, device=device)
        _marker_cache[device] = m
    return m


def make_handle(trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor):
    """A LinearEXL3 over already-sliced packed tensors (no copies: the handle keeps views of the module parameters, so the parameters must
    never be reallocated afterwards, which also keeps CUDA-graph addresses valid)."""
    assert trellis.dtype == torch.int16 and suh.dtype == torch.float16 and svh.dtype == torch.float16
    return linear_cls()(
        config=None, in_features=int(suh.numel()), out_features=int(svh.numel()),
        trellis=trellis, suh=suh, svh=svh, mul1=marker(trellis.device), out_dtype=torch.float16, transformers_fix=False,
    )


# ---------------------------------------------------------------------------------------------------------------
# Routed experts
# ---------------------------------------------------------------------------------------------------------------

def ptr_table(stacked: torch.Tensor) -> torch.Tensor:
    """int64 device table of the per-expert data pointers of a stacked contiguous [E, ...] tensor (the pointer-table ABI of exl3_moe_coop / exl3_moe)."""
    assert stacked.is_contiguous()
    e = stacked.shape[0]
    stride = stacked[0].numel() * stacked.element_size()
    return (stacked.data_ptr() + torch.arange(e, dtype=torch.int64) * stride).to(stacked.device)


def capturing() -> bool:
    """True while the current CUDA stream is being captured into a graph (host syncs and allocations of the prefill path are illegal then)"""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


COOP_ROWS_MAX = 16          # token rows per coop launch at top-16 (slots <= 256)


COOP_RUN_ROWS = 8           # exl3_moe_coop_kernel.cuh ROWS: slots of one expert that share one read of its weights (one "run")


def coop_runs(sel: torch.Tensor) -> int:
    """Host twin of build_runs() in exl3_moe_coop_kernel.cuh (B24 item e): the slots of a launch are sorted by expert and cut into runs of at
    most COOP_RUN_ROWS slots of the SAME expert; kernels A and B read an expert's weights once per run. The launch's weight traffic and (it is
    bandwidth-bound) its time scale with the runs, not with rows x top-k. sel [T, topk] expert ids (any integer dtype, any device)."""
    ids = sel.reshape(-1).to(torch.int64).cpu()
    if ids.numel() == 0:
        return 0
    counts = torch.bincount(ids)
    return int(((counts + COOP_RUN_ROWS - 1) // COOP_RUN_ROWS).sum())


class CoopScratch:
    """Scratch of ext.exl3_moe_coop for up to rows_max token rows at top-k (slots_max = rows_max * topk <= 256); shared by all layers of a process."""

    def __init__(self, hi: int, inter: int, ho: int, rows_max: int, topk: int, device):
        smax = rows_max * topk
        assert 1 <= smax <= 256, smax
        self.rows_max, self.smax, self.hi, self.inter, self.ho = rows_max, smax, hi, inter, ho
        self.had_g = torch.empty((smax, hi), dtype=torch.half, device=device)
        self.had_u = torch.empty_like(self.had_g)
        self.gu_g = torch.empty((smax, 1, inter), dtype=torch.half, device=device)
        self.gu_u = torch.empty_like(self.gu_g)
        self.act_out = torch.empty((smax, 1, inter), dtype=torch.half, device=device)
        self.d_out = torch.empty((smax, 1, ho), dtype=torch.float, device=device)
        ctr_len = smax * (inter // 128) + rows_max * (ho // 128) + 2 + (smax + 1) + smax + 64 + 256
        self.ctr = torch.zeros((ctr_len,), dtype=torch.int, device=device)
        self.out = torch.zeros((rows_max, ho), dtype=torch.float, device=device)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.had_g, self.had_u, self.gu_g, self.gu_u, self.act_out, self.d_out, self.ctr, self.out))


def coop_launch(sc: CoopScratch, x16: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, tabs: dict, kg: int, kd: int,
                situ_linear_beta: float, lo: int = -1, hi: int = -1, out: torch.Tensor | None = None) -> torch.Tensor:
    """One exl3_moe_coop launch. x16 [T, hi] fp16 (T <= rows_max), sel [T, topk] int64, rw [T, topk] fp16; tabs: pointer tables
    {"g": (trellis, suh, svh), "u": ..., "d": ...}. Returns out[:T] (default sc.out; fp32 partial sum over the experts of this TP slice).
    lo, hi: the kernel's expert-range filter [min_expert, max_expert): only slots with lo <= id < hi are computed, tabs then hold the hi - lo
    experts of that range (index id - lo); -1, -1 = all experts (the uniform single launch). A row without a slot in range comes back 0."""
    t = x16.shape[0]
    o = sc.out if out is None else out
    ext().exl3_moe_coop(
        x16, sel, rw, int(lo), int(hi), sc.hi,
        *tabs["g"], *tabs["u"], *tabs["d"],
        None, None, None,
        float(kg), float(kg), float(kd), False, True,
        COOP_ACT_SITU, float(situ_linear_beta), True,
        sc.had_g, sc.had_u, sc.gu_g, sc.gu_u, sc.act_out, sc.d_out, sc.ctr, o,
        None, None,
    )
    return o[:t]


# ---------------------------------------------------------------------------------------------------------------
# v1.2: one coop launch per width group on parallel CUDA-graph branches (scratch/k3-kernel/REPORT.md, "parallel" variant)
# ---------------------------------------------------------------------------------------------------------------

GROUP_MODE = os.environ.get("K3_MOE_GROUP_MODE", "parallel")      # "parallel" (graph branches) | "serial" (one stream, fallback; +78 % at M = 1)
_side_streams: dict = {}


def side_streams(device, n: int) -> list:
    """n plugin-owned side streams per device, created once and shared by all layers (layers run one after another, so group j of layer l+1
    never overlaps group j of layer l: the fork of layer l+1 waits for the main stream, which waited for every branch of layer l)"""
    key = str(device)
    have = _side_streams.setdefault(key, [])
    while len(have) < n:
        have.append(torch.cuda.Stream(device=device))
    return have[:n]


def _main_stream():
    try:
        from vllm.utils.torch_utils import current_stream          # cheap tracked stream (vLLM patches torch.cuda.set_stream)
        return current_stream()
    except Exception:                                                # noqa: BLE001
        return torch.cuda.current_stream()


def grouped_coop(scratches: list, total: torch.Tensor, x16: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, groups: list,
                 situ_linear_beta: float, mode: str | None = None) -> torch.Tensor:
    """Decode / verify batch (T <= COOP_ROWS_MAX) of a mixed-width layer. groups: [(lo, hi, tabs, kg, kd)] contiguous id ranges; scratches[j]:
    the CoopScratch of group j (own buffers and own output, so the branches share nothing they write); total [rows_max, ho] fp32.
    parallel: group 0 on the current stream, group j >= 1 on side stream j - 1; fork = side.wait_stream(main), join = main.wait_stream(side),
              both legal inside CUDA-graph capture (they become graph dependencies), then total = out_0 + out_1 (+ out_2 ...).
    serial:   one stream, the same launches one after another, same adds (bit-identical result; the latency fallback)."""
    t = x16.shape[0]
    mode = mode or GROUP_MODE
    outs = [sc.out for sc in scratches]
    if mode == "parallel" and x16.is_cuda:
        main = _main_stream()
        sides = side_streams(x16.device, len(groups) - 1)
        for s in sides:
            s.wait_stream(main)
        for j, (lo, hi, tabs, kg, kd) in enumerate(groups):
            if j == 0:
                coop_launch(scratches[0], x16, sel, rw, tabs, kg, kd, situ_linear_beta, lo, hi, outs[0])
            else:
                with torch.cuda.stream(sides[j - 1]):
                    coop_launch(scratches[j], x16, sel, rw, tabs, kg, kd, situ_linear_beta, lo, hi, outs[j])
        for s in sides:
            main.wait_stream(s)
    else:
        for j, (lo, hi, tabs, kg, kd) in enumerate(groups):
            coop_launch(scratches[j], x16, sel, rw, tabs, kg, kd, situ_linear_beta, lo, hi, outs[j])
    res = total[:t]
    torch.add(outs[0][:t], outs[1][:t], out=res)
    for j in range(2, len(groups)):
        res.add_(outs[j][:t])
    return res


# ---------------------------------------------------------------------------------------------------------------
# B34: ONE coop launch for all width groups of a mixed layer (kernel/onelaunch.patch: exl3_moe_coop_mix, kernels <bits = 0>)
# ---------------------------------------------------------------------------------------------------------------

# Read at every call, so both paths can run in one process (tests/gpu/onelaunch_layer_check.py sets it). A CUDA graph keeps the path it was captured with.
ONELAUNCH = os.environ.get("K3_GMAP_ONELAUNCH", "0") == "1"
MIX_ENTRY = "exl3_moe_coop_mix"


BF16IN_ENTRY = "exl3_gemm_bf16_in"          # B35: kernel/fuse-bf16in.patch (the dense kernel's input stage converts bfloat16 on load)
MOE_FAST_ENTRY = "exl3_moe_coop_fast_version"  # B42: kernel/p6-moe-verify.patch (M>1 bf16 A_had kHalf + fast persistent MoE kernels)


def has_bf16_in() -> bool:
    """True when the loaded extension was built with the bf16-input patch (CUDA build: the entry returns 1)"""
    e = ext()
    return hasattr(e, BF16IN_ENTRY) and int(getattr(e, BF16IN_ENTRY)()) == 1


def has_moe_fast() -> bool:
    """True when the loaded extension was built with p6-moe-verify.patch (version >= 1)"""
    e = ext()
    return hasattr(e, MOE_FAST_ENTRY) and int(getattr(e, MOE_FAST_ENTRY)()) >= 1


def has_onelaunch() -> bool:
    """True when the loaded extension was built with the one-launch patch"""
    return hasattr(ext(), MIX_ENTRY)


def coop_launch_mix(sc: CoopScratch, x16: torch.Tensor, sel: torch.Tensor, rw: torch.Tensor, tabs: dict, desc: tuple,
                    situ_linear_beta: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """One launch for a mixed-width layer. tabs: pointer tables over ALL experts of the layer in the renumbered order (the groups' tables
    concatenated); desc = gmap.mix_descriptor(groups) = (hi, gate/up bits, down bits) per width group; sel holds renumbered ids. The kernel sums
    a token's slots per group in slot order and adds the groups in order: grouped_coop's result (per-group launches + host adds), no side
    streams, no adds, one scratch. Returns out[:T] (default sc.out)."""
    t = x16.shape[0]
    o = sc.out if out is None else out
    hi, kgu, kd = desc
    ext().exl3_moe_coop_mix(
        x16, sel, rw, sc.hi,
        *tabs["g"], *tabs["u"], *tabs["d"],
        hi, kgu, kd,
        COOP_ACT_SITU, float(situ_linear_beta),
        sc.had_g, sc.had_u, sc.gu_g, sc.gu_u, sc.act_out, sc.d_out, sc.ctr, o,
    )
    return o[:t]


class TierScratch:
    """Scratch of the prefill plan (exl3_moe m16/m32/m64 tiers, rows = chunk size, deterministic slot scratch).
    Memory at T rows: 6 x T x (hi + inter) x 2 x 2 B (about 0.39 GiB at 4096) + slot scratch up to T x topk x hi x 4 B (0.92 GiB at 4096) + fhs T x hi x 4 B.
    One instance serves every group of a mixed layer (the groups run one after another on one stream)."""

    def __init__(self, hi: int, inter: int, rows: int, device, deterministic: bool = True):
        self.conc = int(ext().exl3_moe_max_concurrency(device.index if device.index is not None else 0))
        self.rows, self.hi, self.inter, self.deterministic = rows, hi, inter, deterministic
        self.sg = torch.empty((self.conc, rows, hi), dtype=torch.half, device=device)
        self.su = torch.empty_like(self.sg)
        self.ig = torch.empty((self.conc, rows, inter), dtype=torch.half, device=device)
        self.iu = torch.empty_like(self.ig)
        self.fhs = torch.zeros((rows, hi), dtype=torch.float, device=device)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.sg, self.su, self.ig, self.iu, self.fhs))


def tiers_forward(ts: TierScratch, y16: torch.Tensor, sel: torch.Tensor, w: torch.Tensor, tabs: dict, kg: int, kd: int, n_experts: int,
                  situ_linear_beta: float, groups: list | None = None) -> torch.Tensor:
    """Prefill-size MoE for this TP slice: the host-count plan of exl3_moe (one host sync per call, not capturable). y16 [T, hi] fp16, sel [T, topk]
    int64, w [T, topk] fp16. Returns fp32 [T, hi] (partial sum over this rank's slices).
    groups (v1.2): [(lo, hi, tabs, kg, kd)] contiguous id ranges of a mixed layer; every group runs the tier plan on sliced views of the expert counts
    (lo .. hi, plus one bin that is never processed), the sorted tokens / weights (from the group's first slot) and the slot-base table, all writing
    the ONE deterministic slot scratch; one gather at the end (scratch/k3-kernel/kern.py::Prefill). None = one group over all experts (v1.0 call)."""
    e = ext()
    T, topk = sel.shape
    dev = y16.device
    flat_e = sel.reshape(-1)
    flat_w = w.reshape(-1)
    flat_t = torch.arange(T, device=dev).repeat_interleave(topk)
    order = flat_e.argsort()
    token_sorted = flat_t[order]
    weight_sorted = flat_w[order]
    expert_count = torch.zeros((n_experts + 1,), dtype=torch.long, device=dev)
    expert_count.scatter_add_(0, flat_e, torch.ones_like(flat_e))
    cnt = expert_count.cpu().numpy()                                    # the one host sync of the plan
    cf = cnt[:n_experts]
    R = ts.rows
    fmask = (cf > 0) & (cf <= R)
    fused_total = int(cf[fmask].sum())
    if int((cf > R).sum()):
        raise RuntimeError(f"an expert received more than {R} rows ({int(cf.max())}); raise max_num_batched_tokens scratch (plan B: rows = chunk size)")
    import numpy as np
    det = ts.deterministic
    starts = np.concatenate(([0], np.cumsum(cnt[:-1]))).astype(np.int64)
    if det:
        inv_order = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=dev))
        base = np.zeros(n_experts + 1, dtype=np.int64)
        kind = np.zeros(n_experts + 1, dtype=np.int64)
        fc = np.where(fmask, cf, 0)
        base[:n_experts] = np.cumsum(fc) - fc
        kind[:n_experts] = fmask.astype(np.int64)
        tables = torch.from_numpy(np.stack([base, starts, kind])).to(dev)
        scratch = torch.empty((max(fused_total, 1), ts.hi), dtype=torch.float, device=dev)
    else:
        inv_order = None
        tables = None
        scratch = None
    ts.fhs[:T].zero_()
    fhs = ts.fhs[:T]
    T1, T2 = 16, 32
    plan = groups if groups is not None else [(0, n_experts, tabs, kg, kd)]
    for lo, hi, gtabs, gkg, gkd in plan:
        if lo == 0 and hi == n_experts:                                 # whole layer: exactly the v1.0 arguments (no views)
            ec, tsr, wsr, fb = expert_count, token_sorted, weight_sorted, (tables[0] if det else None)
        else:
            off = int(starts[lo])
            ec = expert_count[lo:hi + 1]                                # hi - lo bins + one that is never processed
            tsr, wsr, fb = token_sorted[off:], weight_sorted[off:], (tables[0, lo:] if det else None)
        cg, mg = cf[lo:hi], fmask[lo:hi]
        cfm = cg[mg]
        t1 = int(((cfm > T1) & (cfm <= T2)).sum())
        t2 = int((cfm > T2).sum())
        t0 = int(cfm.shape[0]) - t1 - t2
        if (not det) and os.environ.get("K3_MOE_SM121_1TIER", "0") == "1" and os.environ.get("EXL3_MOE_SM121", "1") != "0":
            tier_seq = ((int(cfm.shape[0]), 1, R, 64),)
        else:
            tier_seq = ((t2, T2 + 1, R, 64), (t1, T1 + 1, T2, 32), (t0, 1, T1, 16))
        for num_active, clo, chi, m_tile in tier_seq:
            if not num_active:
                continue
            e.exl3_moe(
                y16, fhs, ec, tsr, wsr, ts.sg, ts.su, ts.ig, ts.iu,
                MOE_ACT_SITU, gkg, gkg, gkd, *gtabs["g"], *gtabs["u"], *gtabs["d"], False, True, False, True, False, True,
                float(situ_linear_beta), num_active, scratch if det else None, fb if det else None, clo, chi, m_tile)
    if det:
        e.exl3_moe_gather(fhs, scratch, flat_e, inv_order, tables[1, :n_experts], tables[0, :n_experts], tables[2, :n_experts], weight_sorted)
    return fhs


# ---------------------------------------------------------------------------------------------------------------
# Environment contract
# ---------------------------------------------------------------------------------------------------------------

REQUIRED_ENV = {"EXL3_GEMV": "0", "EXL3_INT8_GEMV": "0"}      # tiled kernel or B46 FP32-acc SM121 GEMV=3
ALLOWED_ENV = {"EXL3_GEMV": ("0", "3"), "EXL3_INT8_GEMV": ("0",)}


def check_env() -> list[str]:
    """Environment that must hold in every worker process; returns the violations (the launcher sets them)."""
    bad = []
    for k, allowed in ALLOWED_ENV.items():
        val = os.environ.get(k)
        if val not in allowed:
            req_str = repr(allowed[0]) if len(allowed) == 1 else f"one of {allowed!r}"
            bad.append(f"{k}={val!r} (required {req_str})")
    return bad
