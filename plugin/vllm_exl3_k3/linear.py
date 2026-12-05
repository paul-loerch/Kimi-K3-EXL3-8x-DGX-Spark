# SPDX-License-Identifier: AGPL-3.0-or-later
"""EXL3 linear layers for K3 inside vLLM: parameters, pack-loader hooks, forward.

One vLLM linear module (LinearBase / ParallelLMHead) = one `ModuleRule` of layout.py = a list of segments: EXL3 units (one kernel launch each),
BF16 blocks (cuBLAS) and zero padding, written side by side into the module's output exactly like the stock merged BF16 linear (so K3's own
attention code, which splits the output by sizes, runs unchanged).

Parameters are created at their final per-rank size and filled by the k3pack loader (loader.py); vLLM's own weight_loader machinery is not used.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from vllm.model_executor.layers.linear import LinearMethodBase

from . import exl3_ops as ops
from . import fast
from . import fast_cute
from . import fuse
from . import fuse2
from . import layout as L
from . import p6

log = logging.getLogger("vllm.k3")

# Outputs of row-parallel layers (o_proj, down projections) can be large in "massive activation" layers: keep fp32 out of the kernel (design N10).
COL_OUT_FP32 = os.environ.get("K3_COL_OUT_FP32", "0") == "1"
# The LM head returns the logits in the model dtype (bf16, like the stock BF16 head). K3_HEAD_FP32=1 keeps the kernel's precision (the sampler converts to fp32 anyway):
# a lever for the parity step if bf16 rounding of the logits (8 bits of mantissa) shows up in the KL / top-1 numbers.
HEAD_FP32 = os.environ.get("K3_HEAD_FP32", "0") == "1"
# K3_FAST_KDA_PRELUDE=1 (fast.py): the BF16 segments of the KDA merged projection that go through the Triton gemv
KDA_PRELUDE_ATTRS = ("f_a", "b")


def _refuse_loader(param, loaded_weight, *a, **kw):
    raise RuntimeError("this parameter belongs to the k3pack format and is filled by the k3pack model loader; start vLLM with --load-format k3pack")


class Exl3Matrix:
    """One EXL3 matrix of one rank: the three parameters of a unit and the LinearEXL3 handle built over them after loading."""

    __slots__ = ("trellis", "suh", "svh", "in_f", "out_f", "words", "handle", "name")

    def __init__(self, name: str, in_f: int, out_f: int, words: int):
        self.name, self.in_f, self.out_f, self.words = name, in_f, out_f, words
        self.trellis = Parameter(torch.empty((in_f // 16, out_f // 16, words), dtype=torch.int16), requires_grad=False)
        self.suh = Parameter(torch.empty((in_f,), dtype=torch.float16), requires_grad=False)
        self.svh = Parameter(torch.empty((out_f,), dtype=torch.float16), requires_grad=False)
        for p in (self.trellis, self.suh, self.svh):
            p.weight_loader = _refuse_loader
        self.handle = None

    def register(self, module: torch.nn.Module, attr: str):
        module.register_parameter(f"{attr}_trellis", self.trellis)
        module.register_parameter(f"{attr}_suh", self.suh)
        module.register_parameter(f"{attr}_svh", self.svh)

    def finalize(self):
        self.handle = ops.make_handle(self.trellis.data, self.suh.data, self.svh.data)

    def forward(self, x16: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return self.handle.forward(x16, {}, out_dtype=out_dtype)

    def run_into(self, x16: torch.Tensor, y: torch.Tensor) -> None:
        """B35 (K3_FUSE_INTO): ONE row; the kernel writes into the caller's y (fp16 or fp32, a contiguous [1, out_f] view). This is
        BC_LinearEXL3.run, the function run_alloc itself calls after allocating its output (libtorch/linear.cpp): the same launch."""
        assert x16.shape[0] == 1 and y.shape == (1, self.out_f) and y.is_contiguous(), (tuple(x16.shape), tuple(y.shape))
        self.handle.bc.run(x16, y)

    def run_into_m(self, x16: torch.Tensor, y: torch.Tensor) -> None:
        """B46 (K3_FUSE_INTO_M): multi-row (2 <= M <= 16) into a guaranteed-contiguous [M, out_f] slice."""
        assert y.shape == (x16.shape[0], self.out_f) and y.is_contiguous(), (tuple(x16.shape), tuple(y.shape))
        self.handle.bc.run(x16, y)


class _Seg:
    __slots__ = ("kind", "attr", "rows", "off", "mat", "weight")

    def __init__(self, kind, attr, rows, off):
        self.kind, self.attr, self.rows, self.off, self.mat, self.weight = kind, attr, rows, off, None, None


class Exl3K3LinearMethod(LinearMethodBase):
    """Quant method for every plugin-owned LinearBase / ParallelLMHead of K3 (the rule says which)."""

    def __init__(self, qcfg, rule: L.ModuleRule, prefix: str, tp: int):
        super().__init__()
        self.qcfg, self.rule, self.prefix, self.tp = qcfg, rule, prefix, tp

    # -- construction ------------------------------------------------------------------------------------
    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: list[int], input_size: int,
                       output_size: int, params_dtype: torch.dtype, **extra_weight_attrs) -> None:
        rule = self.rule
        if input_size_per_partition != rule.in_local or sum(output_partition_sizes) != rule.out_local:
            raise ValueError(
                f"{self.prefix}: vLLM builds this linear as in={input_size_per_partition} out={list(output_partition_sizes)} per rank, "
                f"the k3pack rule expects in={rule.in_local} out={rule.out_local} ({[ (s.attr, s.rows) for s in rule.segs ]})")
        segs: list[_Seg] = []
        off = 0
        for s in rule.segs:
            seg = _Seg(s.kind, s.attr, s.rows, off)
            if s.kind == "exl3":
                words = self.qcfg.kmap.unit_words(L.unit_name(self.prefix, s.attr), is_head=(self.prefix == L.HEAD))
                il, ol = s.unit.local(self.tp)
                seg.mat = Exl3Matrix(L.unit_name(self.prefix, s.attr), il, ol, words)
                seg.mat.register(layer, s.attr)
            elif s.kind == "bf16":
                seg.weight = Parameter(torch.empty((s.rows, s.in_features), dtype=torch.bfloat16), requires_grad=False)
                seg.weight.weight_loader = _refuse_loader
                layer.register_parameter(f"{s.attr}_weight", seg.weight)
            off += s.rows
            segs.append(seg)
        layer._k3_segs = segs
        layer._k3_out = off
        layer._k3_in = input_size_per_partition
        # row-parallel layers hand a partial sum to the all-reduce: keep the kernel's fp32 accumulator precision until the cast to the model dtype
        layer._k3_fp32_out = rule.segs[0].kind == "exl3" and rule.segs[0].unit.split == "row"
        layer._k3_head = self.prefix == L.HEAD

    # -- after loading ------------------------------------------------------------------------------------
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for seg in layer._k3_segs:
            if seg.kind == "exl3":
                seg.mat.finalize()
            elif seg.kind == "bf16":
                seg.weight = seg.weight.data
        # B42 (K3_CUTE_SKINNY): pre-pack adjacent KDA (f_a, b) into one contiguous [140, H] weight (zero net extra RAM)
        # and eagerly pre-compile CuTe ShapeDynamicSkinnyGemm before any CUDA-graph capture.
        layer._k3_fb_pair = None
        if fast_cute.SKINNY:
            segs = layer._k3_segs
            for idx in range(len(segs) - 1):
                s0, s1 = segs[idx], segs[idx + 1]
                if (s0.kind == "bf16" and s1.kind == "bf16" and s0.attr == "f_a" and s1.attr == "b"
                        and s1.off == s0.off + s0.rows and s0.weight.is_cuda):
                    w_fb = torch.cat((s0.weight, s1.weight), dim=0).contiguous()
                    s0.weight = w_fb[:s0.rows]
                    s1.weight = w_fb[s0.rows:]
                    # Release duplicate backing storage on the original Parameters so net VRAM delta is 0 B
                    if hasattr(layer, "f_a_weight"):
                        layer.f_a_weight.data = s0.weight
                    if hasattr(layer, "b_weight"):
                        layer.b_weight.data = s1.weight
                    layer._k3_fb_pair = (s0.off, s0.rows + s1.rows, w_fb)
                    fast_cute.ensure_skinny_compiled(w_fb.device, w_fb.shape[1])
                    break
            for seg in segs:
                if seg.kind == "bf16" and seg.attr == "kv_a" and seg.weight.is_cuda:
                    fast_cute.ensure_skinny_compiled(seg.weight.device, seg.weight.shape[1])
        layer._k3_ready = True

    # -- forward ------------------------------------------------------------------------------------------
    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None, _release: bool = False) -> torch.Tensor:
        """_release (K3_FUSE_CHECK only): take the release path whatever the K3_FUSE_* switches say"""
        f_into, f_into_m = fuse.INTO and not _release, fuse.INTO_M and not _release
        f_bf16 = (fuse.BF16IN or p6.BF16IN_M) and not _release
        f_mm = (fuse2.MMOUT or p6.MMOUT_M) and not _release
        segs = layer._k3_segs
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        row_parallel = layer._k3_fp32_out
        if len(segs) == 1 and segs[0].kind == "exl3":
            keep32 = HEAD_FP32 and getattr(layer, "_k3_head", False)
            xin = x2 if f_bf16 and p6.pass_bf16(x2) else x2.to(torch.float16)             # B35/B42: kernel converts bf16 on load
            y = segs[0].mat.forward(xin, torch.float32 if row_parallel or COL_OUT_FP32 or keep32 else torch.float16)
            y = y if keep32 else y.to(x.dtype)
        else:
            xh = x2 if f_bf16 and p6.pass_bf16(x2) else x2.to(torch.float16)              # B35/B42: as above
            y = torch.empty((x2.shape[0], layer._k3_out), dtype=x.dtype, device=x.device)
            odt = torch.float32 if COL_OUT_FP32 else torch.float16
            plan = fuse.into_plan(segs) if f_into and x2.shape[0] == 1 and not COL_OUT_FP32 else None
            plan_m = (
                fuse.into_m_plan(segs)
                if plan is None and f_into_m and (2 <= x2.shape[0] <= fuse.INTO_M_MAX_ROWS) and not COL_OUT_FP32
                else None
            )
            if plan is not None:                                                          # B35: all EXL3 segments into one fp16 row, one cast
                fuse.segs_into(segs, xh, y, *plan)
            elif plan_m is not None:                                                      # B46: contiguous [M, out_f] chunks + 1-launch pack-cast
                fuse.segs_into_m(segs, xh, y, *plan_m)
            exl3_done = (plan is not None) or (plan_m is not None)
            fb_done = False
            fb_pair = getattr(layer, "_k3_fb_pair", None)
            if (fb_pair is not None and not _release and fast_cute.SKINNY
                    and y.dtype == torch.bfloat16 and fast_cute.skinny_ok(x2, fb_pair[2])):
                fb_off, fb_rows, w_fb = fb_pair
                y[:, fb_off:fb_off + fb_rows] = fast_cute.skinny_fb(x2, w_fb)
                fb_done = True
            for seg in segs:
                if seg.kind == "exl3":
                    if not exl3_done:
                        y[:, seg.off:seg.off + seg.rows] = seg.mat.forward(xh, odt)
                elif seg.kind == "bf16":
                    if fb_done and seg.attr in ("f_a", "b"):
                        continue
                    if (not _release and fast_cute.SKINNY and seg.attr == "kv_a"
                            and y.dtype == torch.bfloat16 and fast_cute.skinny_ok(x2, seg.weight)):
                        y[:, seg.off:seg.off + seg.rows] = fast_cute.skinny_kva(x2, seg.weight)
                    elif (fast.FAST_KDA_PRELUDE and seg.attr in KDA_PRELUDE_ATTRS and x2.shape[0] <= fast.GEMV_ROWS_MAX
                            and x2.dtype == torch.bfloat16 and y.dtype == torch.bfloat16):
                        fast.gemv_bf16_into(x2, seg.weight, y, seg.off)             # B24: one kernel, written in place (no gemv + slice copy)
                    elif f_mm and ((fuse2.MMOUT and fuse2.mm_into_ok(x2, seg.weight, y, seg.off, seg.rows))
                                   or p6.mm_into_ok(x2, seg.weight, y, seg.off, seg.rows)):
                        fuse2.mm_into(x2, seg.weight, y, seg.off, seg.rows)          # B36/B42: cuBLAS writes into its columns (no slice copy)
                    else:
                        y[:, seg.off:seg.off + seg.rows] = F.linear(x2, seg.weight)
                # "zeros": padding rows are never read (KDA splits them off the end), left uninitialized
        if fuse.CHECK and (x2.shape[0] == 1 or p6.BF16IN_M or p6.MMOUT_M or f_into_m) and (f_into or f_into_m or f_bf16 or f_mm) and not ops.capturing():   # diagnostic: both paths, same tensors
            n = sum(s.rows for s in segs if s.kind != "zeros")                            # the padding rows are never written
            fuse.self_check(f"linear {segs[0].attr}.. M={x2.shape[0]} in={x2.shape[1]} out={layer._k3_out}", y[:, :n],
                            lambda: Exl3K3LinearMethod.apply(self, layer, x, None, True).reshape(-1, layer._k3_out)[:, :n])
        if bias is not None:
            y = y + bias
        return y.reshape(*lead, y.shape[-1])
