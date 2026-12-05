# SPDX-License-Identifier: AGPL-3.0-or-later
"""The K3 latent-MoE block for EXL3 weights at TP=8 ("S1" sharding of design-serving.md section 3.3).

Per MoE layer and rank r (h = the block's input, [T, 7168], identical on all ranks):

    hs   = h[:, 896 r : 896 (r + 1)]
    A:   logits_r = hs @ Wg_r^T          (BF16 router slice, fp32 out)     [T, 896]
         z_r      = EXL3 row-slice of the latent down projection (fp32)    [T, 3584]
    AR#2 one fp32 all-reduce over [logits_r | z_r]   -> logits, z   (bit-identical on all ranks, or the ranks route differently)
    B:   ids, w = top-16(sigmoid(logits) + bias);  P_r = this rank's 384-wide slices of the 16 experts applied to z   [T, 3584] fp32
         s_r = shared experts (stock KimiMLP, partial sum)                                                            [T, 7168]
    AR#3 one fp32 all-reduce over [P_r | s_r]        -> P, s
    C:   n = RMSNorm_3584(P);  y_r = EXL3 column-slice of the latent up projection (n)        [T, 896];  out_r = y_r + s[:, slice r]
    AG#4 all-gather of out_r                          -> out [T, 7168]

Weights are plugin-owned and pre-sliced (layout.py); the collectives are vLLM's own (patched by 012/018 for small messages).
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import fused_grouped_topk
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from . import exl3_ops as ops
from . import fast
from . import fast_cute
from . import fuse
from . import fuse2
from . import fwdtime
from . import gmap
from . import layout as L
from . import mem2
from . import p6
from .linear import Exl3Matrix, _refuse_loader

log = logging.getLogger("vllm.k3")

AR3_FP32 = os.environ.get("K3_AR3_DTYPE", "fp32") == "fp32"          # bf16 halves the payload of AR#3 (stock K3 reduces bf16) but sums 8 roundings
MOE_DETERMINISTIC = os.environ.get("K3_MOE_DET", "1") == "1"         # prefill: deterministic slot scratch + gather (0.9 GiB at 4096 rows); 0 = fp32 atomics
MOE_CHECK_EVERY = int(os.environ.get("K3_MOE_CHECK", "0"))           # >0: every N-th decode call is re-computed with per-expert LinearEXL3 and compared
TIER_ROWS_ENV = os.environ.get("K3_MOE_TIER_ROWS")
PREFILL_MOE_OVERLAP = os.environ.get("K3_PREFILL_MOE_OVERLAP", "0") == "1"  # B45 Phase 2: unsplit shared-first AR#2||shared + RS(s)||routed + 3x smaller AR#3(P)
PREFILL_MOE_OVERLAP_MIN_T = int(os.environ.get("K3_PREFILL_MOE_OVERLAP_MIN_T", "256"))
PREFILL_AR_BF16 = os.environ.get("K3_PREFILL_AR_BF16", "0") == "1"   # B46: BF16 prefill collectives (keep router logits FP32; cast z, RS(s), AR#3(P) to BF16)
PREFILL_AR_BF16_MIN_T = int(os.environ.get("K3_PREFILL_AR_BF16_MIN_T", "256"))
PREFILL_2HALF = os.environ.get("K3_PREFILL_2HALF", "0") == "1"       # B46: 2-half MoE comm/compute overlap (hides AR#3(P0) + AG#4(0) behind half-1 experts!)
PREFILL_2HALF_MIN_T = int(os.environ.get("K3_PREFILL_2HALF_MIN_T", "4096"))
_PREFILL_COMM_STREAMS: dict = {}
_PREFILL_OVERLAP_BUFS: dict = {}
_PREFILL_2HALF_BUFS: dict = {}

def _prefill_comm_stream(device):
    key = str(device)
    st = _PREFILL_COMM_STREAMS.get(key)
    if st is None:
        st = _PREFILL_COMM_STREAMS[key] = torch.cuda.Stream(device=device, priority=-1)
    return st

def _prefill_overlap_bufs(device, T: int, E: int, L: int, tp: int, h_loc: int, cat_dt: torch.dtype, dt: torch.dtype, split_ar2: bool = False) -> dict:
    key = (str(device), E, L, tp, h_loc, cat_dt, dt, split_ar2)
    b = _PREFILL_OVERLAP_BUFS.get(key)
    if b is None or b["cap"] < T:
        cap = max(T, 4096)
        d: dict = {
            "cap": cap,
            "s_tp": torch.empty(tp * cap * h_loc, dtype=dt, device=device),
            "s_loc": torch.empty(cap * h_loc, dtype=dt, device=device),
        }
        if split_ar2:
            d["logits2"] = torch.empty(cap * E, dtype=torch.float32, device=device)
            d["z2"] = torch.empty(cap * L, dtype=dt, device=device)
        else:
            d["cat2"] = torch.empty(cap * (E + L), dtype=cat_dt, device=device)
        b = _PREFILL_OVERLAP_BUFS[key] = d
    return b

def _prefill_2half_bufs(device, T_half: int, E: int, L: int, tp: int, h_loc: int, dt: torch.dtype, out_dt: torch.dtype, split_ar2: bool) -> dict:
    key = (str(device), E, L, tp, h_loc, dt, out_dt, split_ar2)
    b = _PREFILL_2HALF_BUFS.get(key)
    if b is None or b["cap"] < T_half:
        cap = max(T_half, 2048)
        slots = []
        for _ in range(2):
            sd = {
                "s_tp": torch.empty(tp * cap * h_loc, dtype=dt, device=device),
                "s_loc": torch.empty(cap * h_loc, dtype=dt, device=device),
                "p_ar": torch.empty(cap * L, dtype=dt, device=device),
                "out_r": torch.empty(cap * h_loc, dtype=out_dt, device=device),
                "ag_dst": torch.empty(tp * cap * h_loc, dtype=out_dt, device=device),
            }
            if split_ar2:
                sd["logits2"] = torch.empty(cap * E, dtype=torch.float32, device=device)
                sd["z2"] = torch.empty(cap * L, dtype=dt, device=device)
            else:
                sd["cat2"] = torch.empty(cap * (E + L), dtype=torch.float32, device=device)
            slots.append(sd)
        b = _PREFILL_2HALF_BUFS[key] = {"cap": cap, "slots": slots}
    return b


class _FinalizeMethod(QuantizeMethodBase):
    """Hooks a plugin-owned non-Linear module into vLLM's process_weights_after_loading driver."""

    def create_weights(self, layer, *a, **k):
        raise NotImplementedError

    def apply(self, layer, *a, **k):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        layer._k3_finalize()


class Exl3Slice(nn.Module):
    """One EXL3 matrix of one rank outside the LinearBase machinery (the S1 latent projections)."""

    def __init__(self, name: str, in_f: int, out_f: int, words: int):
        super().__init__()
        self.mat = Exl3Matrix(name, in_f, out_f, words)
        self.mat.register(self, "w")
        self.quant_method = _FinalizeMethod()

    def _k3_finalize(self):
        self.mat.finalize()
        rdims = getattr(self, "_k3_router_dims", None)
        if rdims is not None and fast_cute.ROUTER and self.mat.trellis.is_cuda:
            fast_cute.ensure_router_compiled(self.mat.trellis.device, rdims[0], rdims[1])

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if (fuse.BF16IN or p6.BF16IN_M) and p6.pass_bf16(x):                              # B35/B42: kernel converts bf16 on load
            return self.mat.forward(x, out_dtype)
        return self.mat.forward(x if x.dtype == torch.float16 else x.to(torch.float16), out_dtype)


def situ_reference(g: torch.Tensor, u: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    """SituAndMul.forward_native in fp32: beta tanh(g/beta) sigmoid(g) * linear_beta tanh(u/linear_beta)"""
    g, u = g.float(), u.float()
    return beta * torch.tanh(g / beta) * torch.sigmoid(g) * linear_beta * torch.tanh(u / linear_beta)


_SCRATCH: dict = {}


def coop_scratch(device, hi, inter, topk, slot: int = 0) -> ops.CoopScratch:
    """slot j = the scratch of width group j (slot 0 is the uniform layers' scratch, so uniform layers allocate exactly what v1.0 did)"""
    key = (str(device), hi, inter, topk) if slot == 0 else (str(device), hi, inter, topk, slot)
    sc = _SCRATCH.get(key)
    if sc is None:
        sc = _SCRATCH[key] = ops.CoopScratch(hi, inter, hi, ops.COOP_ROWS_MAX, topk, device)
    return sc


def group_total(device, hi) -> torch.Tensor:
    key = ("total", str(device), hi)
    t = _SCRATCH.get(key)
    if t is None:
        t = _SCRATCH[key] = torch.zeros((ops.COOP_ROWS_MAX, hi), dtype=torch.float32, device=device)
    return t


def tier_scratch(device, hi, inter, rows, deterministic) -> ops.TierScratch:
    key = ("tier", str(device), hi, inter, rows, deterministic)
    sc = _SCRATCH.get(key)
    if sc is None:
        sc = _SCRATCH[key] = ops.TierScratch(hi, inter, rows, device, deterministic)
    return sc


def _bank_params(mod: nn.Module, n: int, H: int, I: int, gw: int, dw: int) -> None:
    """The nine stacked tensors of n experts on `mod` (names layout.EXPERT_TENSORS)"""
    def P(shape, dt):
        p = Parameter(torch.empty(shape, dtype=dt), requires_grad=False)
        p.weight_loader = _refuse_loader
        return p

    mod.g_trellis = P((n, H // 16, I // 16, gw), torch.int16)
    mod.u_trellis = P((n, H // 16, I // 16, gw), torch.int16)
    mod.d_trellis = P((n, I // 16, H // 16, dw), torch.int16)
    mod.g_suh, mod.g_svh = P((n, H), torch.float16), P((n, I), torch.float16)
    mod.u_suh, mod.u_svh = P((n, H), torch.float16), P((n, I), torch.float16)
    mod.d_suh, mod.d_svh = P((n, I), torch.float16), P((n, H), torch.float16)


def _bank_tables(mod: nn.Module) -> dict:
    for n in L.EXPERT_TENSORS:
        assert getattr(mod, n).data.is_contiguous(), n
    return {k: (ops.ptr_table(getattr(mod, f"{k}_trellis").data), ops.ptr_table(getattr(mod, f"{k}_suh").data),
                ops.ptr_table(getattr(mod, f"{k}_svh").data)) for k in L.EXPERT_KINDS}


class Exl3ExpertGroup(nn.Module):
    """v1.2: the experts [lo, hi) of a mixed-width layer (renumbered ids), all at gate/up gw and down dw words per tile. Parameters are named like
    the uniform layer's (``experts.groups.<j>.g_trellis`` ...); finalized by the parent."""

    def __init__(self, lo: int, hi: int, hidden: int, inter_loc: int, gw: int, dw: int):
        super().__init__()
        self.lo, self.hi, self.gw, self.dw = lo, hi, gw, dw
        _bank_params(self, hi - lo, hidden, inter_loc, gw, dw)
        self.tabs = None

    @property
    def kg(self) -> float:
        return self.gw / 16.0

    @property
    def kd(self) -> float:
        return self.dw / 16.0


class Exl3LatentExperts(nn.Module):
    """All routed experts of one layer for this rank's 384-wide slice and their pointer tables.

    uniform layer (v1.0 / v1.1): nine stacked tensors on this module, one exl3_moe_coop launch over all experts (unchanged fast path).
    mixed layer (v1.2):          `groups` = [(gw, dw, n), ...] in renumbered order; one Exl3ExpertGroup per width, one coop launch per group on
                                 parallel graph branches (decode / verify), the tier plan per group with one shared scratch and one gather (prefill).
    """

    def __init__(self, n_experts: int, hidden: int, inter_loc: int, gu_words: int, d_words: int, topk: int, linear_beta: float, tier_rows: int,
                 groups: tuple | list | None = None):
        super().__init__()
        if mem2.SCALE8:                                 # the 8-bit scale vectors are written for the one-bank expert class only
            raise ValueError("K3_SCALE8 is not carried by the gmap expert class (per-group 8-bit scale vectors are not implemented): unset it")
        E, H, I = n_experts, hidden, inter_loc
        self.E, self.H, self.I, self.topk, self.linear_beta, self.tier_rows = E, H, I, topk, linear_beta, tier_rows
        self.gu_words, self.d_words = gu_words, d_words
        self.groups = None
        if groups:
            if len(groups) < 2 or sum(int(g[2]) for g in groups) != E:
                raise ValueError(f"expert groups {groups} do not split {E} experts into >= 2 width groups")
            mods, lo = [], 0
            for gw, dw, n in groups:
                mods.append(Exl3ExpertGroup(lo, lo + int(n), H, I, int(gw), int(dw)))
                lo += int(n)
            self.groups = nn.ModuleList(mods)
            self.gu_words = self.d_words = None
        else:
            _bank_params(self, E, H, I, gu_words, d_words)
        self.expert_order: list[int] | None = None          # diagnostics: original id of every renumbered expert (loader, from k3groups.json)
        self.quant_method = _FinalizeMethod()
        self.tabs = None
        self.mix_tabs = None                                # B34 (K3_GMAP_ONELAUNCH): pointer tables over all experts + the group descriptor
        self.mix_desc = None
        self._calls = 0
        self._ref_cache: dict = {}

    @property
    def grouped(self) -> bool:
        return self.groups is not None

    @property
    def kg(self) -> float:
        return self.gu_words / 16.0

    @property
    def kd(self) -> float:
        return self.d_words / 16.0

    def config_key(self) -> tuple:
        """distinct launch configuration (pre-tuning dedup)"""
        if self.grouped:
            return tuple((g.gw, g.dw, g.lo, g.hi) for g in self.groups)
        return ((self.gu_words, self.d_words, 0, self.E),)

    def _k3_finalize(self):
        if self.grouped:
            for g in self.groups:
                g.tabs = _bank_tables(g)
            if ops.ONELAUNCH:
                self._k3_build_mix()
        else:
            self.tabs = _bank_tables(self)

    def _k3_build_mix(self):
        """B34: what one launch over all width groups needs: the groups' pointer tables concatenated in the renumbered order (9 x E int64, the
        weights are not copied) and the descriptor (upper id bound, widths) of every group. Refuses, with the reason, what the kernel cannot do."""
        if not ops.has_onelaunch():
            raise RuntimeError(f"{gmap.ONELAUNCH_ENV}=1 but the loaded exllamav3_ext has no {ops.MIX_ENTRY}: mount the extension built with "
                               f"kernel/onelaunch.patch (EXL3_OVERLAY_DIR), or unset {gmap.ONELAUNCH_ENV} (one launch per width group)")
        if self.topk > gmap.MIX_MAX_TOPK:
            raise ValueError(f"{gmap.ONELAUNCH_ENV}=1 serves top-k <= {gmap.MIX_MAX_TOPK}, this model routes {self.topk} experts per token")
        self.mix_desc = gmap.mix_descriptor([(g.gw, g.dw, g.hi - g.lo) for g in self.groups])
        self.mix_tabs = {k: tuple(torch.cat([g.tabs[k][j] for g in self.groups]) for j in range(3)) for k in L.EXPERT_KINDS}
        assert self.mix_desc[0][-1] == self.E and all(t.numel() == self.E for k in L.EXPERT_KINDS for t in self.mix_tabs[k])

    def launch_groups(self) -> list:
        """[(lo, hi, tabs, kg, kd)] of a mixed layer"""
        return [(g.lo, g.hi, g.tabs, g.kg, g.kd) for g in self.groups]

    # -- kernels (replaced by dense fakes in the CPU tests) ----------------------------------------------------
    def _coop(self, z16, sel, rw, out=None):
        """out (B35, K3_FUSE_INTO): where the kernel writes the sum instead of the scratch's own buffer, [rows_max, H] fp32 with dense rows (a
        column slice of the AR#3 payload). Only passed when direct_out() is true; None = the calls of the release path, unchanged."""
        if self.grouped:
            dev = z16.device
            if ops.ONELAUNCH:                               # B34: one launch for all width groups, the layer's slot-0 scratch
                if self.mix_tabs is None:
                    self._k3_build_mix()
                if out is not None:
                    return ops.coop_launch_mix(coop_scratch(dev, self.H, self.I, self.topk), z16, sel, rw, self.mix_tabs, self.mix_desc, self.linear_beta, out)
                return ops.coop_launch_mix(coop_scratch(dev, self.H, self.I, self.topk), z16, sel, rw, self.mix_tabs, self.mix_desc, self.linear_beta)
            assert out is None, "per-group launches sum on the host: no direct output"
            scs = [coop_scratch(dev, self.H, self.I, self.topk, slot=j) for j in range(len(self.groups))]
            return ops.grouped_coop(scs, group_total(dev, self.H), z16, sel, rw, self.launch_groups(), self.linear_beta)
        sc = coop_scratch(z16.device, self.H, self.I, self.topk)
        if out is not None:
            return ops.coop_launch(sc, z16, sel, rw, self.tabs, self.kg, self.kd, self.linear_beta, out=out)
        return ops.coop_launch(sc, z16, sel, rw, self.tabs, self.kg, self.kd, self.linear_beta)

    def direct_out(self, T: int) -> bool:
        """B35: this call is ONE expert launch that can write to a caller's buffer (uniform layer, or a mixed layer with K3_GMAP_ONELAUNCH)"""
        return T <= ops.COOP_ROWS_MAX and (not self.grouped or ops.ONELAUNCH)

    def _tiers(self, z16, sel, rw):
        ts = tier_scratch(z16.device, self.H, self.I, self.tier_rows, MOE_DETERMINISTIC)
        if self.grouped:
            return ops.tiers_forward(ts, z16, sel, rw, None, None, None, self.E, self.linear_beta, groups=self.launch_groups())
        return ops.tiers_forward(ts, z16, sel, rw, self.tabs, self.kg, self.kd, self.E, self.linear_beta)

    def forward(self, z16: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, out: torch.Tensor | None = None,
                prepped: tuple | None = None) -> torch.Tensor:
        """z16 [T, H] fp16 latent; topk_ids [T, topk] int32 (renumbered ids on a mixed layer); topk_w [T, topk] fp32. -> [T, H] fp32 partial sum
        over this rank's slices. out (B35): see _coop; the caller checks direct_out(T) first. prepped (B36, K3_FUSE_PREP): (sel int64, rw fp16)
        already made by fuse2.prep together with z16; None = the casts of the release path."""
        T = z16.shape[0]
        if prepped is None:
            sel = topk_ids.to(torch.int64)
            rw = topk_w.to(torch.float16)
        else:
            sel, rw = prepped
        if T <= ops.COOP_ROWS_MAX:
            out = self._coop(z16, sel, rw) if out is None else self._coop(z16, sel, rw, out)
            self._calls += 1
            if MOE_CHECK_EVERY and self._calls % MOE_CHECK_EVERY == 0 and not ops.capturing():
                self._check(z16, sel, rw, out)
            return out
        if ops.capturing():
            raise RuntimeError(f"MoE prefill path (T={T} > {ops.COOP_ROWS_MAX}) called inside CUDA graph capture; limit the capture sizes to <= {ops.COOP_ROWS_MAX}")
        if T <= self.tier_rows:
            return self._tiers(z16, sel, rw)
        # A prefill chunk larger than the MoE scratch is processed in sub-batches of tier_rows tokens: the scratch (and its peak) is bounded by
        # K3_MOE_TIER_ROWS instead of the scheduler's chunk size; every token's experts are summed in a fixed order, so the split does not change a row
        out = torch.empty((T, self.H), dtype=torch.float32, device=z16.device)
        for s in range(0, T, self.tier_rows):
            out[s:s + self.tier_rows] = self._tiers(z16[s:s + self.tier_rows], sel[s:s + self.tier_rows], rw[s:s + self.tier_rows])
        return out

    # -- debugging: the same computation with one LinearEXL3 per expert matrix -------------------------------------
    def bank_of(self, e: int) -> tuple[nn.Module, int]:
        """(module holding renumbered expert e, index inside it)"""
        if not self.grouped:
            return self, e
        for g in self.groups:
            if g.lo <= e < g.hi:
                return g, e - g.lo
        raise IndexError(e)

    def _ref_handles(self, e: int):
        h = self._ref_cache.get(e)
        if h is None:
            b, i = self.bank_of(e)
            mk = lambda t, su, sv: ops.make_handle(t.data[i], su.data[i], sv.data[i])
            h = (mk(b.g_trellis, b.g_suh, b.g_svh), mk(b.u_trellis, b.u_suh, b.u_svh), mk(b.d_trellis, b.d_suh, b.d_svh))
            self._ref_cache[e] = h
        return h

    def reference(self, z16, sel, rw) -> torch.Tensor:
        T = z16.shape[0]
        out = torch.zeros((T, self.H), dtype=torch.float32, device=z16.device)
        for t in range(T):
            for k in range(sel.shape[1]):
                hg, hu, hd = self._ref_handles(int(sel[t, k]))
                x = z16[t:t + 1].contiguous()
                g, u = hg.forward(x, {}, out_dtype=torch.float32), hu.forward(x, {}, out_dtype=torch.float32)
                a = situ_reference(g, u, 4.0, self.linear_beta).to(torch.float16)
                out[t] += rw[t, k].float() * hd.forward(a, {}, out_dtype=torch.float32)[0]
        return out

    def _check(self, z16, sel, rw, out):
        ref = self.reference(z16, sel, rw)
        err = ((out.float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        level = logging.WARNING if err > 6e-3 else logging.INFO
        log.log(level, "[k3 moe check] T=%d rel L2 coop vs per-expert reference = %.3e%s", z16.shape[0], err,
                f" (groups {[(g.gw, g.dw, g.hi - g.lo) for g in self.groups]})" if self.grouped else "")

    def original_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """renumbered ids -> original converter expert ids (diagnostics, parity dumps)"""
        if self.expert_order is None:
            return ids
        return torch.as_tensor(self.expert_order, dtype=torch.long, device=ids.device)[ids.long()]

    def nbytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def rms_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm in fp32 (x fp32 [T, N], weight bf16 [N]) -> fp32"""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight.float()


class Exl3KimiMoE(nn.Module):
    """Drop-in replacement for vLLM's KimiMoE (same constructor), S1 sharding, EXL3 weights."""

    use_mega_moe = False

    def __init__(self, config, vllm_config, quant_config=None, prefix: str = "", layer_idx: int = 0, use_sequence_parallel: bool = False,
                 run_gemm_rs_ar: bool = False):
        super().__init__()
        from vllm.models.kimi_k3.nvidia.model import KimiMLP, can_shard_sequence_parallel_shared_expert
        if use_sequence_parallel:
            raise NotImplementedError("the EXL3 K3 MoE block supports tensor parallelism only (no sequence parallel / expert parallel)")
        self.tp = get_tensor_model_parallel_world_size()
        self.rank = get_tensor_model_parallel_rank()
        self.layer_idx = layer_idx
        H = config.hidden_size
        self.H, self.E, self.topk = H, config.num_experts, config.num_experts_per_token
        self.L = config.routed_expert_hidden_size
        if self.H % self.tp or (self.H // self.tp) % 128:
            raise ValueError(f"hidden size {H} does not split into 128-aligned slices at TP={self.tp}")
        self.h_loc = H // self.tp
        self.renorm = config.moe_renormalize
        self.scoring = config.moe_router_activation_func
        self.scale = config.routed_scaling_factor
        self.eps = config.rms_norm_eps
        kmap: L.KMap = quant_config.kmap
        m = prefix
        # router: row slice of the BF16 gate (input features), fp32 logits (cuBLAS bf16 x bf16 -> fp32)
        self.gate = GateLinear(input_size=self.h_loc, output_size=self.E, bias=False, out_dtype=torch.float32, prefix=f"{prefix}.gate")
        self.gate.e_score_correction_bias = Parameter(torch.empty(self.E, dtype=torch.float32))
        # shared experts: the stock module (EXL3 gate_up/down through the linear method), partial sums
        self.shared_experts = KimiMLP(
            hidden_size=H, intermediate_size=config.moe_intermediate_size * config.num_shared_experts, hidden_act=config.hidden_act,
            quant_config=quant_config, reduce_results=False, use_sequence_parallel=False,
            can_shard_sequence_parallel=can_shard_sequence_parallel_shared_expert(vllm_config), run_gemm_rs_ar=run_gemm_rs_ar,
            prefix=f"{prefix}.shared_experts", activation_situ_beta=config.activation_situ_beta,
            activation_situ_linear_beta=config.activation_situ_linear_beta)
        wd = kmap.unit_words(L.unit_name(f"{m}.routed_expert_down_proj", "w"))
        wu = kmap.unit_words(L.unit_name(f"{m}.routed_expert_up_proj", "w"))
        self.routed_expert_down_proj = Exl3Slice(f"{m}.routed_expert_down_proj", self.h_loc, self.L, wd)
        self.routed_expert_down_proj._k3_router_dims = (self.h_loc, self.E)
        self.routed_expert_norm = RMSNorm(self.L, eps=self.eps)
        self.routed_expert_up_proj = Exl3Slice(f"{m}.routed_expert_up_proj", self.L, self.h_loc, wu)
        groups = kmap.expert_groups.get(layer_idx)
        gw, dw = (None, None) if groups else kmap.expert_words(layer_idx)
        from vllm.config import get_current_vllm_config
        max_bt = get_current_vllm_config().scheduler_config.max_num_batched_tokens
        if TIER_ROWS_ENV and TIER_ROWS_ENV.strip().lower() == "auto":
            tier_rows = min(max_bt, 8192 if not MOE_DETERMINISTIC else 4096)
        elif TIER_ROWS_ENV:
            tier_rows = int(TIER_ROWS_ENV)
        else:
            tier_rows = min(max_bt, 4096)
        # v1.2 mixed layer: the experts are renumbered into contiguous width groups and the router's gate rows / bias were permuted the same way
        # by the packer (groups.py), so the routing below already yields renumbered ids; nothing else in the block changes
        self.experts = Exl3LatentExperts(self.E, self.L, config.moe_intermediate_size // self.tp, gw, dw, self.topk,
                                         config.activation_situ_linear_beta, tier_rows, groups=groups)
        self._k3_norm_w32 = None                                                           # K3_FAST_GLUE: fp32 copy of the norm weight (made on first use)

    def _proj_gate_and_z(self, hidden_states: torch.Tensor, a: int) -> tuple[torch.Tensor, torch.Tensor]:
        hs = hidden_states[:, a:a + self.h_loc].contiguous()
        if fast_cute.ROUTER and fast_cute.router_ok(hs, self.gate.weight):
            logits_r = fast_cute.router_gemm(hs, self.gate.weight)                        # B42: CuTe ll_bf16_gemm fp32 [T, E]
        else:
            logits_r, _ = self.gate(hs)                                                   # fp32 [T, E]
        z_r = self.routed_expert_down_proj(hs, torch.float32)                             # fp32 [T, L]
        return logits_r, z_r

    # -- the block -----------------------------------------------------------------------------------------------
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        T, H = hidden_states.shape
        ft = fwdtime.ON                                                                   # K3_FWD_TIMES diagnostic (off by default; dead after its n forwards)
        if ft:
            fwdtime.mark(self.layer_idx, 0, hidden_states)
        a = self.rank * self.h_loc
        use_bf16_ar = PREFILL_AR_BF16 and T >= PREFILL_AR_BF16_MIN_T and not ops.capturing()
        if (PREFILL_MOE_OVERLAP and PREFILL_2HALF and T >= PREFILL_2HALF_MIN_T
                and T >= PREFILL_MOE_OVERLAP_MIN_T and T > ops.COOP_ROWS_MAX
                and self.tp > 1 and not ops.capturing()):
            return self._forward_prefill_2half(hidden_states, T, a, ft, use_bf16_ar)
        logits_r, z_r = self._proj_gate_and_z(hidden_states, a)
        if PREFILL_MOE_OVERLAP and T >= PREFILL_MOE_OVERLAP_MIN_T and T > ops.COOP_ROWS_MAX and self.tp > 1 and not ops.capturing():
            return self._forward_prefill_overlap(hidden_states, logits_r, z_r, T, a, ft, use_bf16_ar=use_bf16_ar)
        if use_bf16_ar:
            # B46: keep router logits FP32 (bit-identical routing on all 8 ranks), reduce latent z in BF16 (-50% AR#2 bytes)
            logits = tensor_model_parallel_all_reduce(logits_r)
            z_bf16 = tensor_model_parallel_all_reduce(z_r.to(hidden_states.dtype).contiguous())
            z16 = z_bf16.to(torch.float16)
            topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                  1, 1, self.scoring, self.scale)
            prepped = None
        else:
            cat2 = torch.cat((logits_r, z_r), dim=-1)
            if ft:
                fwdtime.mark(self.layer_idx, 1, cat2)
            buf = tensor_model_parallel_all_reduce(cat2)                                  # AR#2
            if ft:
                fwdtime.mark(self.layer_idx, 2, buf)
            logits = buf[:, :self.E].contiguous()
            if fuse2.PREP and buf.dtype == torch.float32:                                 # B36: z16, ids, weights for the expert kernel in ONE kernel
                topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                      1, 1, self.scoring, self.scale)
                z16, sel, rw = fuse2.prep(buf, self.E, topk_ids, topk_w)                  # top-k does not read z: the cast moved after it, same values
                prepped = (sel, rw)
                if fuse.CHECK and not ops.capturing():                                    # diagnostic: the release casts of the same tensors
                    for what, got, i in (("expert input z16", z16, 0), ("expert ids", sel, 1), ("expert weights", rw, 2)):
                        fuse.self_check(what, got, lambda i=i: fuse2.prep_reference(buf, self.E, topk_ids, topk_w)[i])
            else:
                z16 = buf[:, self.E:].to(torch.float16)
                topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                      1, 1, self.scoring, self.scale)
                prepped = None
        if fuse.INTO and AR3_FP32 and not use_bf16_ar and self.experts.direct_out(T):     # B35: the payload [P | s] without torch.cat
            pay = fuse.ar3_payload(hidden_states.device, ops.COOP_ROWS_MAX, self.L + H)
            if prepped is None:
                self.experts(z16, topk_ids, topk_w, pay[:, :self.L])                      # the expert kernel writes P into the payload's first L columns
            else:
                self.experts(z16, topk_ids, topk_w, pay[:, :self.L], prepped=prepped)
            s = self.shared_experts(hidden_states)                                        # [T, H], partial
            pay[:T, self.L:] = s                                                          # the release path's s.to(fp32), written in place
            cat3 = pay[:T]
            fuse.stats["ar3_direct"] += 1
            if fuse.CHECK and not ops.capturing():                                        # diagnostic: the release path's payload from a second expert launch
                fuse.self_check("AR#3 payload", cat3, lambda: torch.cat((self.experts(z16, topk_ids, topk_w).to(torch.float32), s.to(torch.float32)), dim=-1))
        else:
            p = self.experts(z16, topk_ids, topk_w) if prepped is None else self.experts(z16, topk_ids, topk_w, prepped=prepped)  # fp32 [T, L], partial
            s = self.shared_experts(hidden_states)                                        # [T, H], partial
            dt = hidden_states.dtype if use_bf16_ar else (torch.float32 if AR3_FP32 else hidden_states.dtype)
            cat3 = torch.cat((p.to(dt), s.to(dt)), dim=-1)
        if ft:
            fwdtime.mark(self.layer_idx, 3, cat3)
        buf3 = tensor_model_parallel_all_reduce(cat3)                                     # AR#3
        if ft:
            fwdtime.mark(self.layer_idx, 4, buf3)
        fp32 = buf3.dtype == torch.float32
        if fuse.RMS and fp32 and not fast.FAST_RMS:                                       # B35: pow + mean unchanged, the elementwise tail as one kernel
            n = fuse.rms_f16(buf3[:, :self.L], self._norm_weight_fp32(), self.eps, fuse.RMS)
            if fuse.CHECK and not ops.capturing():                                        # diagnostic: the release norm on the same AR#3 result
                fuse.self_check("routed-expert norm", n, lambda: rms_fp32(buf3[:, :self.L], self._norm_weight_fp32(), self.eps).to(torch.float16))
        elif fast.FAST_RMS and fp32:                                                      # B24: one kernel instead of 8
            n = fast.rms_f16(buf3[:, :self.L], self.routed_expert_norm.weight.data, self.eps)
        elif fast.FAST_GLUE and fp32:                                                     # B24: the weight's bf16 -> fp32 cast once, not per step
            n = rms_fp32(buf3[:, :self.L], self._norm_weight_fp32(), self.eps).to(torch.float16)
        else:
            n = rms_fp32(buf3[:, :self.L].float(), self.routed_expert_norm.weight, self.eps).to(torch.float16)
        y = self.routed_expert_up_proj(n, torch.float32)                                  # fp32 [T, h_loc]
        if fast.FAST_GLUE and fp32:                                                       # B24: add + cast as one kernel (bit-identical)
            out_r = fast.add_cast(y, buf3[:, self.L + a:self.L + a + self.h_loc], hidden_states.dtype)
        else:
            out_r = (y + buf3[:, self.L + a:self.L + a + self.h_loc].float()).to(hidden_states.dtype)
        if ft:
            fwdtime.mark(self.layer_idx, 5, out_r)
            out = tensor_model_parallel_all_gather(out_r, dim=-1)                         # AG#4
            fwdtime.mark(self.layer_idx, 6, out)
            return out
        return tensor_model_parallel_all_gather(out_r, dim=-1)                            # AG#4

    def _forward_prefill_overlap(
        self,
        hidden_states: torch.Tensor,
        logits_r: torch.Tensor,
        z_r: torch.Tensor,
        T: int,
        a: int,
        ft: bool,
        *,
        use_bf16_ar: bool = False,
    ) -> torch.Tensor:
        """B45/B46 lossless prefill overlap (T >= 256, outside CUDA graphs):
        1) Launch AR#2 on dedicated comm_stream while compute stream runs shared_experts(hidden_states).
           With K3_PREFILL_AR_BF16=1: router logits stay FP32 (exact routing on all 8 ranks!), latent z
           reduces in BF16 (-50% bytes), RS(s) reduces in BF16 (-50% bytes), AR#3(P) reduces in BF16 (-50% bytes)!
        2) Launch destination-major RS(s) [tp, T, h_loc] -> s_loc [T, h_loc] on comm_stream while compute
           stream runs FULL unsplit routed experts.
        3) Launch AR#3(P only) strictly after RS(s) on the same comm_stream (single comm stream -> deadlock-free)."""
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group
        dev = hidden_states.device
        comp_stream = torch.cuda.current_stream(dev)
        comm_stream = _prefill_comm_stream(dev)
        tp_pg = get_tp_group().device_group

        dt = hidden_states.dtype if use_bf16_ar else (torch.float32 if AR3_FP32 else hidden_states.dtype)
        cat_dt = torch.result_type(logits_r, z_r)
        ob = _prefill_overlap_bufs(dev, T, self.E, self.L, self.tp, self.h_loc, cat_dt, dt, split_ar2=use_bf16_ar)

        if use_bf16_ar:
            logits2 = ob["logits2"][:T * self.E].view(T, self.E)
            z2 = ob["z2"][:T * self.L].view(T, self.L)
            logits2.copy_(logits_r)
            z2.copy_(z_r)
            if ft:
                fwdtime.mark(self.layer_idx, 1, z2)
            ev_cat2 = torch.cuda.Event()
            ev_cat2.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_cat2)
                dist.all_reduce(logits2, group=tp_pg)                                     # FP32 exact router logits
                dist.all_reduce(z2, group=tp_pg)                                          # BF16 latent z (-50% bytes!)
                ev_ar2 = torch.cuda.Event()
                ev_ar2.record(comm_stream)
        else:
            cat2 = ob["cat2"][:T * (self.E + self.L)].view(T, self.E + self.L)
            torch.cat((logits_r, z_r), dim=-1, out=cat2)
            if ft:
                fwdtime.mark(self.layer_idx, 1, cat2)
            ev_cat2 = torch.cuda.Event()
            ev_cat2.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_cat2)
                dist.all_reduce(cat2, group=tp_pg)
                ev_ar2 = torch.cuda.Event()
                ev_ar2.record(comm_stream)

        # Overlap shared_experts behind AR#2; cast + transpose directly into static s_tp
        s = self.shared_experts(hidden_states)                                            # [T, H], partial
        s_tp = ob["s_tp"][:self.tp * T * self.h_loc].view(self.tp, T, self.h_loc)
        s_tp.copy_(s.view(T, self.tp, self.h_loc).transpose(0, 1))
        s_loc = ob["s_loc"][:T * self.h_loc].view(T, self.h_loc)
        ev_s = torch.cuda.Event()
        ev_s.record(comp_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_s)
            dist.reduce_scatter_tensor(s_loc, s_tp, group=tp_pg)                          # RS(s): hidden behind routed MoE!

        # Wait AR#2 -> run full unsplit routed experts while RS(s) flies on NIC!
        comp_stream.wait_event(ev_ar2)
        if use_bf16_ar:
            if ft:
                fwdtime.mark(self.layer_idx, 2, z2)
            logits = logits2
            z16 = z2.to(torch.float16)
            topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                  1, 1, self.scoring, self.scale)
            prepped = None
        else:
            buf = cat2
            if ft:
                fwdtime.mark(self.layer_idx, 2, buf)
            logits = buf[:, :self.E].contiguous()
            if fuse2.PREP and buf.dtype == torch.float32:
                topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                      1, 1, self.scoring, self.scale)
                z16, sel, rw = fuse2.prep(buf, self.E, topk_ids, topk_w)
                prepped = (sel, rw)
            else:
                z16 = buf[:, self.E:].to(torch.float16)
                topk_w, topk_ids = fused_grouped_topk(hidden_states, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                      1, 1, self.scoring, self.scale)
                prepped = None
        p = self.experts(z16, topk_ids, topk_w) if prepped is None else self.experts(z16, topk_ids, topk_w, prepped=prepped)
        p_ar = p.to(dt).contiguous()
        if ft:
            fwdtime.mark(self.layer_idx, 3, p_ar)
        ev_p = torch.cuda.Event()
        ev_p.record(comp_stream)
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(ev_p)
            dist.all_reduce(p_ar, group=tp_pg)                                            # AR#3(P only): 3x smaller (6x smaller w/ BF16!)
            ev_ar3 = torch.cuda.Event()
            ev_ar3.record(comm_stream)
        comp_stream.wait_event(ev_ar3)
        if ft:
            fwdtime.mark(self.layer_idx, 4, p_ar)

        fp32 = p_ar.dtype == torch.float32
        if fuse.RMS and fp32 and not fast.FAST_RMS:
            n = fuse.rms_f16(p_ar, self._norm_weight_fp32(), self.eps, fuse.RMS)
        elif fast.FAST_RMS and fp32:
            n = fast.rms_f16(p_ar, self.routed_expert_norm.weight.data, self.eps)
        elif fast.FAST_GLUE and fp32:
            n = rms_fp32(p_ar, self._norm_weight_fp32(), self.eps).to(torch.float16)
        else:
            n = rms_fp32(p_ar.float(), self.routed_expert_norm.weight, self.eps).to(torch.float16)
        y = self.routed_expert_up_proj(n, torch.float32)                                  # fp32 [T, h_loc]
        if fast.FAST_GLUE and fp32:
            out_r = fast.add_cast(y, s_loc, hidden_states.dtype)
        else:
            out_r = (y + s_loc.float()).to(hidden_states.dtype)
        if ft:
            fwdtime.mark(self.layer_idx, 5, out_r)
            out = tensor_model_parallel_all_gather(out_r, dim=-1)                         # AG#4
            fwdtime.mark(self.layer_idx, 6, out)
            return out
        return tensor_model_parallel_all_gather(out_r, dim=-1)

    def _forward_prefill_2half(
        self,
        hidden_states: torch.Tensor,
        T: int,
        a: int,
        ft: bool,
        use_bf16_ar: bool,
    ) -> torch.Tensor:
        """B46 2-Half MoE Comm/Compute Overlap (K3_PREFILL_2HALF=1, T >= 4096, outside CUDA graphs):
        Splits tokens cleanly into two independent halves [0:T0] and [T0:T] inside the MoE block only
        (zero causal dependency across tokens in MoE; zero KDA/MLA causal hazard!).
        Issues ALL NCCL collectives in strictly identical deterministic order on a SINGLE comm_stream across
        all 8 ranks -> 100% deadlock-free:
            AR#2(0) -> RS(0) -> AR#2(1) -> AR#3(0) -> RS(1) -> AG#4(0) -> AR#3(1) -> AG#4(1)
        Hides AR#2(0), RS(0), AR#2(1), AR#3(0), RS(1), AND AG#4(0) behind GPU compute!"""
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group
        dev = hidden_states.device
        comp_stream = torch.cuda.current_stream(dev)
        comm_stream = _prefill_comm_stream(dev)
        tp_pg = get_tp_group().device_group

        T0 = T // 2
        T1 = T - T0
        h0 = hidden_states[:T0]
        h1 = hidden_states[T0:]
        dt = hidden_states.dtype if use_bf16_ar else (torch.float32 if AR3_FP32 else hidden_states.dtype)
        out_dt = hidden_states.dtype
        hb = _prefill_2half_bufs(dev, max(T0, T1), self.E, self.L, self.tp, self.h_loc, dt, out_dt, split_ar2=use_bf16_ar)
        sl = hb["slots"]

        def _kick_ar2(idx: int, Ti: int, lr: torch.Tensor, zr: torch.Tensor):
            ev_in = torch.cuda.Event()
            ev_out = torch.cuda.Event()
            if use_bf16_ar:
                lg = sl[idx]["logits2"][:Ti * self.E].view(Ti, self.E)
                zb = sl[idx]["z2"][:Ti * self.L].view(Ti, self.L)
                lg.copy_(lr)
                zb.copy_(zr)
                ev_in.record(comp_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_in)
                    dist.all_reduce(lg, group=tp_pg)
                    dist.all_reduce(zb, group=tp_pg)
                    ev_out.record(comm_stream)
                return lg, zb, ev_out
            cat = sl[idx]["cat2"][:Ti * (self.E + self.L)].view(Ti, self.E + self.L)
            torch.cat((lr, zr), dim=-1, out=cat)
            ev_in.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_in)
                dist.all_reduce(cat, group=tp_pg)
                ev_out.record(comm_stream)
            return cat, None, ev_out

        def _kick_rs(idx: int, Ti: int, s_part: torch.Tensor):
            s_tp = sl[idx]["s_tp"][:self.tp * Ti * self.h_loc].view(self.tp, Ti, self.h_loc)
            s_tp.copy_(s_part.view(Ti, self.tp, self.h_loc).transpose(0, 1))
            s_loc = sl[idx]["s_loc"][:Ti * self.h_loc].view(Ti, self.h_loc)
            ev_in = torch.cuda.Event()
            ev_out = torch.cuda.Event()
            ev_in.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_in)
                dist.reduce_scatter_tensor(s_loc, s_tp, group=tp_pg)
                ev_out.record(comm_stream)
            return s_loc, ev_out

        def _run_routed_and_kick_ar3(idx: int, Ti: int, hi: torch.Tensor, buf_a, buf_b, ev_ar2):
            comp_stream.wait_event(ev_ar2)
            if use_bf16_ar:
                logits = buf_a
                z16 = buf_b.to(torch.float16)
                topk_w, topk_ids = fused_grouped_topk(hi, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                      1, 1, self.scoring, self.scale)
                prepped = None
            else:
                logits = buf_a[:, :self.E].contiguous()
                if fuse2.PREP and buf_a.dtype == torch.float32:
                    topk_w, topk_ids = fused_grouped_topk(hi, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                          1, 1, self.scoring, self.scale)
                    z16, sel, rw = fuse2.prep(buf_a, self.E, topk_ids, topk_w)
                    prepped = (sel, rw)
                else:
                    z16 = buf_a[:, self.E:].to(torch.float16)
                    topk_w, topk_ids = fused_grouped_topk(hi, logits, self.topk, self.renorm, self.gate.e_score_correction_bias.data,
                                                          1, 1, self.scoring, self.scale)
                    prepped = None
            p = self.experts(z16, topk_ids, topk_w) if prepped is None else self.experts(z16, topk_ids, topk_w, prepped=prepped)
            p_ar = sl[idx]["p_ar"][:Ti * self.L].view(Ti, self.L)
            p_ar.copy_(p)
            ev_in = torch.cuda.Event()
            ev_out = torch.cuda.Event()
            ev_in.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_in)
                dist.all_reduce(p_ar, group=tp_pg)
                ev_out.record(comm_stream)
            return p_ar, ev_out

        def _run_tail_and_kick_ag4(idx: int, Ti: int, p_ar, ev_ar3, s_loc, ev_rs):
            comp_stream.wait_event(ev_ar3)
            comp_stream.wait_event(ev_rs)
            fp32 = p_ar.dtype == torch.float32
            if fuse.RMS and fp32 and not fast.FAST_RMS:
                n = fuse.rms_f16(p_ar, self._norm_weight_fp32(), self.eps, fuse.RMS)
            elif fast.FAST_RMS and fp32:
                n = fast.rms_f16(p_ar, self.routed_expert_norm.weight.data, self.eps)
            elif fast.FAST_GLUE and fp32:
                n = rms_fp32(p_ar, self._norm_weight_fp32(), self.eps).to(torch.float16)
            else:
                n = rms_fp32(p_ar.float(), self.routed_expert_norm.weight, self.eps).to(torch.float16)
            y = self.routed_expert_up_proj(n, torch.float32)
            out_r = sl[idx]["out_r"][:Ti * self.h_loc].view(Ti, self.h_loc)
            if fast.FAST_GLUE and fp32:
                out_r.copy_(fast.add_cast(y, s_loc, out_dt))
            else:
                out_r.copy_((y + s_loc.float()).to(out_dt))
            ag_dst = sl[idx]["ag_dst"][:self.tp * Ti * self.h_loc].view(self.tp, Ti, self.h_loc)
            ev_in = torch.cuda.Event()
            ev_out = torch.cuda.Event()
            ev_in.record(comp_stream)
            with torch.cuda.stream(comm_stream):
                comm_stream.wait_event(ev_in)
                dist.all_gather_into_tensor(ag_dst, out_r, group=tp_pg)
                ev_out.record(comm_stream)
            return ag_dst, ev_out

        # Deterministic overlapped 2-half schedule (single comm_stream -> zero deadlocks!)
        l0, z0 = self._proj_gate_and_z(h0, a)
        a0, b0, ev_ar2_0 = _kick_ar2(0, T0, l0, z0)                                       # Comm 1: AR#2(0)

        s0 = self.shared_experts(h0)                                                      # Comp || AR#2(0)
        s_loc0, ev_rs0 = _kick_rs(0, T0, s0)                                              # Comm 2: RS(0)

        l1, z1 = self._proj_gate_and_z(h1, a)                                             # Comp || RS(0)
        a1, b1, ev_ar2_1 = _kick_ar2(1, T1, l1, z1)                                       # Comm 3: AR#2(1)

        p0, ev_ar3_0 = _run_routed_and_kick_ar3(0, T0, h0, a0, b0, ev_ar2_0)              # Comp: experts(0) || RS(0)+AR#2(1); Comm 4: AR#3(0)

        s1 = self.shared_experts(h1)                                                      # Comp: shared(1) || AR#3(0)
        s_loc1, ev_rs1 = _kick_rs(1, T1, s1)                                              # Comm 5: RS(1)

        ag0, ev_ag4_0 = _run_tail_and_kick_ag4(0, T0, p0, ev_ar3_0, s_loc0, ev_rs0)       # Comp: up_proj(0); Comm 6: AG#4(0)

        p1, ev_ar3_1 = _run_routed_and_kick_ar3(1, T1, h1, a1, b1, ev_ar2_1)              # Comp: experts(1) || RS(1)+AG#4(0)!; Comm 7: AR#3(1)

        ag1, ev_ag4_1 = _run_tail_and_kick_ag4(1, T1, p1, ev_ar3_1, s_loc1, ev_rs1)       # Comp: up_proj(1); Comm 8: AG#4(1)

        comp_stream.wait_event(ev_ag4_0)
        comp_stream.wait_event(ev_ag4_1)
        out = torch.empty((T, self.H), dtype=out_dt, device=dev)
        out[:T0].copy_(ag0.transpose(0, 1).reshape(T0, self.H))
        out[T0:].copy_(ag1.transpose(0, 1).reshape(T1, self.H))
        return out

    def _norm_weight_fp32(self) -> torch.Tensor:
        w = self._k3_norm_w32
        if w is None:
            w = self._k3_norm_w32 = self.routed_expert_norm.weight.data.float()
        return w
