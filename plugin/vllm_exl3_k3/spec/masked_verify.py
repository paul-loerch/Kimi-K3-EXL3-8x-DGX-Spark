# SPDX-License-Identifier: AGPL-3.0-or-later
"""B45: Zero-CPU-sync Masked Verification with Exact Dinkelbach Stopping (ported from DSV4.1 Patch-026).

Opt-in: `K3_SPEC_MASKED_VERIFY=1 | chain | causal | auto | fixed:<c> | off` (default: off = inert).

Why:
  Under async scheduling or when `k* < M_graph - 1`, the target CUDA graph still executes `1 + K`
  tokens (e.g. M=6). On GB10, K3's 92 EXL3 MoE layers activate 16/384 experts per token; draft
  tokens past the optimal cap `k*` waste LPDDR5X expert reads.

Exact Lossless Dinkelbach Control:
  * Pre-block decoupled `chain` mode (default when `=1`): reads deterministic argmax-shadow-chain
    confidences `c_0..c_{K-1}` computed STRICTLY BEFORE any stochastic draw `X_0..X_{K-1}` (zero
    dependence on stochastic drafts -> 100% unbiased at ANY `T >= 0`!), and picks the exact
    Dinkelbach average-reward optimum:
        k* = argmax_{k in 0..K_CAP} (N_k - rho * C_k)
    where `N_k = 1 + sum_{j=1..k} prod_{i<j} c_i`, `C_k = T_step(k, ctx)`, and `rho` is the rolling
    EMA achieved throughput (`ema_toks / ema_ms`, tok/ms).
  * Strict `causal` mode (`=causal`): advances from `j-1` to `j` ONLY while `S_j > rho * (C_j - C_{j-1})`
    (never retroactively shortens an already-drawn prefix).
  * CopyIndex / Session-Ring hits pass `force_kmax_gpu=1` to override `cap = K_CAP`.
"""
from __future__ import annotations

import logging
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

from . import sched_depth

log = logging.getLogger("vllm.k3.spec")

TAG = "[k3-masked-verify]"
ENV = "K3_SPEC_MASKED_VERIFY"
ENV_MAX_REQS = "K3_SPEC_MASKED_VERIFY_MAX_REQS"
ENV_THR = "K3_SPEC_MASKED_VERIFY_THR"

_OFF, _FIXED, _AUTO, _CHAIN, _CAUSAL = 0, 1, 3, 4, 5
_DEFAULT_THR = (0.0, 0.3, 0.6, 0.7, 0.8)


def parse_mode(raw: str | None = None) -> tuple[int, int]:
    """Parse K3_SPEC_MASKED_VERIFY: off|0 -> (0,0), 1|on|chain -> (4,0), causal -> (5,0), auto -> (3,0), fixed:c -> (1,c)."""
    s = (os.environ.get(ENV, "0") if raw is None else raw).strip().lower()
    if s in ("", "0", "off", "false", "no"):
        return _OFF, 0
    if s in ("1", "on", "true", "yes", "chain"):
        return _CHAIN, 0
    if s == "causal":
        return _CAUSAL, 0
    if s == "auto":
        return _AUTO, 0
    if s.startswith("fixed:"):
        c = int(s.split(":", 1)[1])
        if not (0 <= c <= 5):
            raise ValueError(f"{TAG} {ENV}={s!r}: fixed cap must be in 0..5")
        return _FIXED, c
    raise RuntimeError(f"{TAG} {ENV}={s!r}: expected off|0|1|chain|causal|auto|fixed:<c>")


def enabled() -> bool:
    return parse_mode()[0] != _OFF


if triton is not None:

    @triton.jit
    def _mv_policy_kernel(
        chain_ptr,         # [B, K] fp32 pre-block argmax-chain confidences (decoupled from stochastic draws!)
        chain_stride,
        idx_ptr,           # [B] int64 request state index
        cap_ptr,           # [max_num_reqs] int32 output cap in 0..K
        chain_state_ptr,   # [max_num_reqs, K] fp32 persisted state
        cs_stride,
        thr_ptr,           # [K] fp32 thresholds (KIND == _AUTO)
        cost_ptr,          # [K + 1] fp32 step costs C_0..C_K = T_step(0..K, ctx)
        rho_ptr,           # [1] fp32 rolling Dinkelbach average-reward slope rho (tok/ms)
        force_kmax_ptr,    # [B] int32/int64 flag (!=0 -> override cap to K_CAP, e.g. copy hit)
        cal_a,             # fp32 Platt logit calibration slope
        cal_b,             # fp32 Platt logit calibration bias
        FIXED_C,
        K_CAP,             # runtime upper bound <= K
        KIND: tl.constexpr,
        K: tl.constexpr,
        HAS_FORCE: tl.constexpr,
        USE_CAL: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        r = tl.load(idx_ptr + b).to(tl.int64)
        if r < 0:
            return

        if HAS_FORCE:
            if tl.load(force_kmax_ptr + b) != 0:
                tl.store(cap_ptr + r, tl.zeros((), tl.int32) + K_CAP)
                return

        best_c = tl.zeros((), tl.int32) + K_CAP
        if KIND == 1:
            best_c = tl.minimum(tl.zeros((), tl.int32) + FIXED_C, K_CAP)

        c0 = tl.load(chain_ptr + b * chain_stride).to(tl.float32)
        if KIND == 3:
            best_c = tl.zeros((), tl.int32)
            for k in tl.static_range(K):
                best_c += ((k < K_CAP) & (tl.load(thr_ptr + k) <= c0)).to(tl.int32)

        rho = tl.load(rho_ptr).to(tl.float32)
        c_prev = tl.load(cost_ptr).to(tl.float32)
        s = tl.full((), 1.0, tl.float32)
        e = tl.full((), 1.0, tl.float32)
        # Dinkelbach objective at k=0: N_0 - rho * C_0 = 1.0 - rho * C_0
        best = 1.0 - rho * c_prev
        alive = True
        if KIND == 4 or KIND == 5:
            best_c = tl.zeros((), tl.int32)

        for i in tl.static_range(K):
            ch = tl.load(chain_ptr + b * chain_stride + i).to(tl.float32)
            ch = tl.minimum(tl.maximum(ch, 0.0), 1.0)
            tl.store(chain_state_ptr + r * cs_stride + i, ch)
            if KIND == 4 or KIND == 5:
                if USE_CAL:
                    p_cl = tl.minimum(tl.maximum(ch, 1e-6), 1.0 - 1e-6)
                    z = cal_a * tl.log(p_cl / (1.0 - p_cl)) + cal_b
                    ch = tl.sigmoid(z)
                s = s * ch
                e = e + s
                c_cur = tl.load(cost_ptr + i + 1).to(tl.float32)
                if KIND == 4:
                    # Exact pre-block Dinkelbach: argmax_k (N_k - rho * C_k)
                    sc = e - rho * c_cur
                    better = ((i + 1) <= K_CAP) & (sc > best)
                    best = tl.where(better, sc, best)
                    best_c = tl.where(better, i + 1, best_c)
                else:
                    # Strict causal stopping: advance iff S_j > rho * (C_j - C_{j-1})
                    cont = alive & ((i + 1) <= K_CAP) & (s > rho * (c_cur - c_prev))
                    best_c = tl.where(cont, i + 1, best_c)
                    alive = cont
                c_prev = c_cur

        tl.store(cap_ptr + r, best_c.to(tl.int32))

    @triton.jit
    def _mv_src_kernel(
        src_ptr,
        idx_ptr,
        cap_ptr,
        n_tok,
        n_pad,
        Q: tl.constexpr,
        ON: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """src[t] = b * Q (anchor token) if token t is past request b's cap, else t."""
        t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = t < n_pad
        out = t
        if ON:
            valid = m & (t < n_tok)
            b = t // Q
            j = t - b * Q
            r = tl.load(idx_ptr + b, mask=valid, other=0).to(tl.int64)
            c = tl.load(cap_ptr + r, mask=valid, other=Q)
            out = tl.where(valid & (j > c), b * Q, t)
        tl.store(src_ptr + t, out.to(tl.int32), mask=m)

    @triton.jit
    def _mv_remap_kernel(
        ids_ptr,
        ids_stride,
        w_ptr,
        w_stride,
        src_ptr,
        TOPK: tl.constexpr,
        TOPK_P: tl.constexpr,
    ):
        """In-place: rows with src[t] != t borrow src[t]'s expert ids and routing weights."""
        t = tl.program_id(0).to(tl.int64)
        s = tl.load(src_ptr + t).to(tl.int64)
        if s != t:
            k = tl.arange(0, TOPK_P)
            mk = k < TOPK
            ids = tl.load(ids_ptr + s * ids_stride + k, mask=mk)
            w = tl.load(w_ptr + s * w_stride + k, mask=mk)
            tl.store(ids_ptr + t * ids_stride + k, ids, mask=mk)
            tl.store(w_ptr + t * w_stride + k, w, mask=mk)


class _MVState:
    def __init__(self) -> None:
        self.installed = False
        self.enabled = False
        self.kind = _OFF
        self.fixed_c = 0
        self.max_reqs = 1
        self.K = 0
        self.device: torch.device | None = None
        self.cap: torch.Tensor | None = None          # [max_num_reqs] int32
        self.chain_state: torch.Tensor | None = None  # [max_num_reqs, K] fp32
        self.src: torch.Tensor | None = None          # [max_num_tokens] int32
        self.thr: torch.Tensor | None = None          # [K] fp32
        self.costs: torch.Tensor | None = None        # [K + 1] fp32
        self.rho: torch.Tensor | None = None          # [1] fp32 rolling Dinkelbach rho (tok/ms)
        self.rho_ema_decay = sched_depth.DEFAULT_DINKELBACH_EMA
        self.ema_toks = 0.0
        self.ema_ms = 0.0
        self.step_on = False
        self.dirty = 0
        self.last_ctx_bucket = -1
        self.cal_a = 1.0
        self.cal_b = 0.0
        self.stats = {"policy_calls": 0, "before_fwd_on": 0, "before_fwd_off": 0, "remap_calls": 0, "rho_updates": 0}


_ST = _MVState()
_ORIG: dict[str, object] = {}


def init_buffers(
    device: torch.device,
    max_num_reqs: int,
    max_num_tokens: int,
    k_steps: int,
    mode_str: str | None = None,
) -> None:
    """Allocate persistent CUDA-graph-safe masked verification buffers."""
    kind, fixed_c = parse_mode(mode_str)
    if kind == _OFF:
        _ST.enabled = False
        return
    if kind == _FIXED and fixed_c > k_steps:
        raise ValueError(f"{TAG} fixed:{fixed_c} exceeds k_steps={k_steps}")
    dev = torch.device(device)
    _ST.device = dev
    _ST.kind = kind
    _ST.fixed_c = fixed_c
    _ST.K = int(k_steps)
    _ST.max_reqs = int(os.environ.get(ENV_MAX_REQS, "1"))
    _ST.cal_a = float(os.environ.get(sched_depth.ENV_CONF_CAL_A, "1.0"))
    _ST.cal_b = float(os.environ.get(sched_depth.ENV_CONF_CAL_B, "0.0"))
    _ST.rho_ema_decay = sched_depth.dinkelbach_ema_decay()

    _ST.cap = torch.full((max_num_reqs,), _ST.K, dtype=torch.int32, device=dev)
    _ST.chain_state = torch.ones((max_num_reqs, _ST.K), dtype=torch.float32, device=dev)
    _ST.src = torch.arange(max_num_tokens, dtype=torch.int32, device=dev)

    thr_raw = os.environ.get(ENV_THR, "").strip()
    if thr_raw:
        thr_vals = [float(x) for x in thr_raw.split(",") if x.strip()]
    else:
        thr_vals = list(_DEFAULT_THR[: _ST.K])
    assert len(thr_vals) == _ST.K, f"{TAG} expected {_ST.K} thresholds, got {thr_vals}"
    _ST.thr = torch.tensor(thr_vals, dtype=torch.float32, device=dev)

    costs = sched_depth.t_step_curve(0, k_max=_ST.K)
    _ST.costs = torch.tensor(costs, dtype=torch.float32, device=dev)
    rho0 = sched_depth.dinkelbach_rho_init()
    _ST.ema_ms = float(costs[min(3, _ST.K)])
    _ST.ema_toks = rho0 * _ST.ema_ms
    _ST.rho = torch.tensor([rho0], dtype=torch.float32, device=dev)
    _ST.last_ctx_bucket = 0
    _ST.dirty = 0
    _ST.step_on = False
    _ST.enabled = True
    log.info("%s initialized buffers (kind=%d fixed_c=%d K=%d rho0=%.4f tok/ms max_reqs=%d costs=%s)",
             TAG, kind, fixed_c, _ST.K, rho0, _ST.max_reqs, [round(c, 1) for c in costs])


def is_active() -> bool:
    return bool(_ST.enabled and _ST.kind != _OFF)


def set_rho(rho_val: float) -> None:
    """Set Dinkelbach rolling throughput rho (tok/ms) in place on GPU (graph-safe)."""
    if _ST.rho is not None and rho_val > 0.0:
        _ST.ema_toks = float(rho_val) * max(_ST.ema_ms, 1.0)
        _ST.rho.fill_(float(rho_val))


def observe_step(num_sampled_toks: int, k_verified: int, ctx_len: int = 0) -> float:
    """Update rolling Dinkelbach EMA rho = ema_toks / ema_ms from realized step counts (no extra GPU sync)."""
    if not is_active() or _ST.rho is None:
        return sched_depth.DEFAULT_DINKELBACH_RHO
    k_use = min(max(int(k_verified), 0), _ST.K)
    toks = max(1.0, float(num_sampled_toks))
    costs = sched_depth.t_step_curve(int(ctx_len), k_max=_ST.K)
    ms = float(costs[k_use])
    d = _ST.rho_ema_decay
    _ST.ema_toks = d * _ST.ema_toks + (1.0 - d) * toks
    _ST.ema_ms = d * _ST.ema_ms + (1.0 - d) * ms
    rho_new = _ST.ema_toks / max(_ST.ema_ms, 1e-3)
    _ST.rho.fill_(rho_new)
    _ST.stats["rho_updates"] += 1
    return rho_new


def update_cost_curve(ctx_len: int) -> None:
    """Refresh GPU cost table when context length crosses a 16k-token bucket (amortized, graph-safe)."""
    if not is_active() or _ST.costs is None:
        return
    bucket = max(0, int(ctx_len)) // 16384
    if bucket == _ST.last_ctx_bucket:
        return
    _ST.last_ctx_bucket = bucket
    costs = sched_depth.t_step_curve(int(ctx_len), k_max=_ST.K)
    _ST.costs.copy_(torch.tensor(costs, dtype=torch.float32, device=_ST.costs.device), non_blocking=True)


def after_propose(
    chain_conf: torch.Tensor,
    idx_mapping: torch.Tensor,
    ctx_len: int = 0,
    *,
    k_cap: int | None = None,
    force_kmax_gpu: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-CPU-sync GPU Dinkelbach policy: writes `cap[idx_mapping] = k* in 0..k_cap` from pre-block confidences."""
    if not is_active() or _ST.cap is None:
        return None
    if chain_conf.dim() == 1:
        chain_conf = chain_conf.unsqueeze(0)
    n = int(chain_conf.shape[0])
    if n == 0:
        return _ST.cap
    update_cost_curve(ctx_len)
    k_lim = _ST.K if k_cap is None else min(int(k_cap), _ST.K)
    has_force = force_kmax_gpu is not None
    force_ptr = force_kmax_gpu if has_force else idx_mapping
    use_cal = (_ST.cal_a != 1.0) or (_ST.cal_b != 0.0)
    _mv_policy_kernel[(n,)](
        chain_conf,
        chain_conf.stride(0),
        idx_mapping,
        _ST.cap,
        _ST.chain_state,
        _ST.chain_state.stride(0),
        _ST.thr,
        _ST.costs,
        _ST.rho,
        force_ptr,
        float(_ST.cal_a),
        float(_ST.cal_b),
        int(_ST.fixed_c),
        int(k_lim),
        KIND=_ST.kind,
        K=_ST.K,
        HAS_FORCE=has_force,
        USE_CAL=use_cal,
        num_warps=1,
    )
    _ST.stats["policy_calls"] += 1
    return _ST.cap


def _eligible_q(ib) -> int:
    """Return uniform Q = 1 + k_draft if batch is eligible for masked verification, else 0."""
    nd = getattr(ib, "num_draft_tokens_per_req", None)
    if (
        not (0 < ib.num_reqs <= _ST.max_reqs)
        or getattr(ib, "has_prefill", False)
        or nd is None
        or len(nd) != ib.num_reqs
    ):
        return 0
    k0 = int(nd[0])
    if k0 <= 0 or k0 > _ST.K or not bool((nd == k0).all()):
        return 0
    q = k0 + 1
    if ib.num_tokens != ib.num_reqs * q or ib.num_tokens >= 1024:
        return 0
    return q


def before_forward(input_batch, dummy_run: bool = False) -> bool:
    """Before target forward (eager): populate persistent GPU `src` remap table (zero CPU sync)."""
    if not is_active() or _ST.src is None:
        return False
    q = 0 if dummy_run else _eligible_q(input_batch)
    n_pad = int(getattr(input_batch, "num_tokens_after_padding", input_batch.num_tokens))
    if n_pad > _ST.src.shape[0]:
        q = 0
    if q > 0:
        _mv_src_kernel[(triton.cdiv(n_pad, 256),)](
            _ST.src,
            input_batch.idx_mapping,
            _ST.cap,
            int(input_batch.num_tokens),
            n_pad,
            Q=q,
            ON=True,
            BLOCK=256,
        )
        _ST.dirty = max(_ST.dirty, n_pad)
        _ST.step_on = True
        _ST.stats["before_fwd_on"] += 1
        return True
    if _ST.dirty > 0:
        _mv_src_kernel[(triton.cdiv(_ST.dirty, 256),)](
            _ST.src,
            input_batch.idx_mapping,
            _ST.cap,
            0,
            _ST.dirty,
            Q=_ST.K + 1,
            ON=False,
            BLOCK=256,
        )
        _ST.dirty = 0
    _ST.step_on = False
    _ST.stats["before_fwd_off"] += 1
    return False


def remap_topk(topk_weights: torch.Tensor, topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inside every target MoE layer (CUDA-graph safe): capped drafts borrow anchor's experts."""
    if not is_active() or _ST.src is None:
        return topk_weights, topk_ids
    n, topk = topk_ids.shape
    if n == 0 or n > _ST.src.shape[0]:
        return topk_weights, topk_ids
    _mv_remap_kernel[(n,)](
        topk_ids,
        topk_ids.stride(0),
        topk_weights,
        topk_weights.stride(0),
        _ST.src,
        TOPK=topk,
        TOPK_P=triton.next_power_of_2(topk),
        num_warps=1,
    )
    _ST.stats["remap_calls"] += 1
    return topk_weights, topk_ids


def invalid_drafts(input_batch, invalid: torch.Tensor | None) -> torch.Tensor | None:
    """Mark drafts beyond `cap[req]` as invalid (`True`) for RejectionSampler."""
    if not (_ST.enabled and _ST.step_on) or _ST.cap is None:
        return invalid
    mv = input_batch.expanded_local_pos > _ST.cap[input_batch.expanded_idx_mapping]
    return mv if invalid is None else (invalid | mv)


def install() -> bool:
    """Install Patch-026 masked verification hooks when `K3_SPEC_MASKED_VERIFY` is active."""
    if not enabled():
        return False
    if _ST.installed:
        return True
    if triton is None:
        raise RuntimeError(f"{TAG} requires Triton on CUDA")

    from .. import moe as k3_moe
    from vllm.v1.worker.gpu import model_runner as mr_mod
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod

    # 1. Target EXL3 MoE router hook (CUDA-graph safe!)
    _ORIG["fused_grouped_topk"] = k3_moe.fused_grouped_topk

    def _wrapped_fused_grouped_topk(*args, **kwargs):
        topk_w, topk_ids = _ORIG["fused_grouped_topk"](*args, **kwargs)
        return remap_topk(topk_w, topk_ids)

    k3_moe.fused_grouped_topk = _wrapped_fused_grouped_topk

    # 2. Allocate persistent GPU buffers once after model load
    _ORIG["load_model"] = mr_mod.GPUModelRunner.load_model

    def _wrapped_load_model(self, *args, **kwargs):
        ret = _ORIG["load_model"](self, *args, **kwargs)
        k_steps = int(getattr(self, "num_speculative_steps", 0) or 0)
        if k_steps > 0:
            init_buffers(self.device, int(self.max_num_reqs), int(self.max_num_tokens), k_steps)
            st_obj = getattr(self, "step_timing", None)
            if st_obj is not None and not getattr(st_obj, "_k3_mv_hooked", False):
                orig_rb = st_obj.record_batch

                def _wrapped_record_batch(input_batch, *rb_args, **rb_kwargs):
                    before_forward(input_batch, dummy_run=False)
                    return orig_rb(input_batch, *rb_args, **rb_kwargs)

                st_obj.record_batch = _wrapped_record_batch
                st_obj._k3_mv_hooked = True
        return ret

    mr_mod.GPUModelRunner.load_model = _wrapped_load_model

    # 3. Reset `src` to identity on dummy/capture runs
    if hasattr(mr_mod.GPUModelRunner, "_dummy_run"):
        _ORIG["dummy_run"] = mr_mod.GPUModelRunner._dummy_run

        def _wrapped_dummy_run(self, *args, **kwargs):
            if _ST.dirty > 0 and _ST.src is not None:
                _ST.src[: _ST.dirty].copy_(torch.arange(_ST.dirty, dtype=torch.int32, device=_ST.src.device))
                _ST.dirty = 0
                _ST.step_on = False
            return _ORIG["dummy_run"](self, *args, **kwargs)

        mr_mod.GPUModelRunner._dummy_run = _wrapped_dummy_run

    # 4. Mask drafts past cap[req] in RejectionSampler.__call__
    _ORIG["rs_call"] = rs_mod.RejectionSampler.__call__
    _apply_invalid_drafts = invalid_drafts

    def _wrapped_rs_call(self, logits, input_batch, draft_logits=None, invalid_drafts=None):
        inv = _apply_invalid_drafts(input_batch, invalid_drafts)
        return _ORIG["rs_call"](self, logits, input_batch, draft_logits, inv)

    rs_mod.RejectionSampler.__call__ = _wrapped_rs_call

    _ST.installed = True
    log.info("%s installed (%s=%s): EXL3 MoE topk remap + Dinkelbach policy + RejectionSampler invalid_drafts mask",
             TAG, ENV, os.environ.get(ENV, ""))
    return True
