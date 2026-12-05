# SPDX-License-Identifier: AGPL-3.0-or-later
"""B46: Native SM_121 (GB10) Fused Conv1d + Parent-Aware KDA RecoverSSM Verify & Cross-Layer Commit.

Opt-in via `K3_KDA_VERIFY_SM121=1` (default 0 = stock Triton RecoverSSM unchanged).

Features:
  * Replaces `causal_conv1d_update` + Triton `kda_recoverssm_verify` (138 launches/step across 69 KDA
    layers) with 1 native SM_121 fused CUDA launch per layer (69 launches/step), 100% CUDA-graph safe.
  * Keeps `conv_state` immutable during verify by staging the raw window `[h0, h1, h2, x_0..x_{Q-1}]`
    into a per-layer `pending_conv` buffer (~21.8 MiB/rank across 69L at max_num_seqs=4, Q=6) so
    multi-CTA V-tiles are 100% race-free AND arbitrary prefix-closed trees (`M <= 8`) are supported!
  * Replaces Triton `_prepare_commit_plan_kernel` + `_compact_conv_state_kernel` + `_commit_kda_state_kernel`
    with native SM_121 float4-coalesced cross-layer commit kernels supporting linear chains, branched
    trees (`accepted_path`), SD/DS conv layouts, and prefix-cache `ALIGN_MODE` boundary checkpoints.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import shutil
import sys
from typing import Any, Sequence

import torch

log = logging.getLogger("vllm.k3.kda")

ENV_VAR = "K3_KDA_VERIFY_SM121"
ENV_BV_VERIFY = "K3_KDA_VERIFY_BV"
ENV_BV_COMMIT = "K3_KDA_COMMIT_BV"
ENV_FUSE_ONORM = "K3_KDA_FUSE_ONORM"
EXT_NAME = "_k3kda_verify_sm121_ext"
HEAD_DIM = 128
CONV_WIDTH = 4
MAX_Q = 8

_EXT = None
_TRIED = False
_INSTALLED = False
_ORIG: dict[str, Any] = {}


def enabled() -> bool:
    raw = os.environ.get(ENV_VAR, "0").strip().lower()
    if raw in ("0", "off", "false", ""):
        return False
    if raw in ("1", "on", "true"):
        return True
    raise ValueError(f"{ENV_VAR}={raw!r} must be 0 or 1")


def _bv_verify() -> int:
    return int(os.environ.get(ENV_BV_VERIFY, "32"))


def _bv_commit() -> int:
    return int(os.environ.get(ENV_BV_COMMIT, "32"))


def _fuse_onorm() -> bool:
    return os.environ.get(ENV_FUSE_ONORM, "1").strip().lower() not in ("0", "off", "false")


def _cu_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "k3kda_verify_sm121.cu")


def _source_sha12() -> str:
    with open(_cu_path(), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def _load_so(so_path: str):
    spec = importlib.util.spec_from_file_location(EXT_NAME, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load extension spec from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[EXT_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def build_extension(build_dir: str, out_so_path: str | None = None, verbose: bool = False):
    """Compile k3kda_verify_sm121.cu for sm_121 into `build_dir` and optionally copy .so to `out_so_path`."""
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1")
    mod = load(
        name=EXT_NAME,
        sources=[_cu_path()],
        build_directory=build_dir,
        extra_cuda_cflags=[
            "-O3",
            "-gencode", "arch=compute_121,code=sm_121",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3"],
        verbose=verbose,
    )
    if out_so_path is not None:
        built_so = mod.__file__
        assert built_so and os.path.exists(built_so), f"compiled .so missing: {built_so}"
        tmp = out_so_path + f".tmp.{os.getpid()}"
        shutil.copy2(built_so, tmp)
        os.replace(tmp, out_so_path)
    return mod


def get_extension():
    """Load pre-compiled AOT `_k3kda_verify_sm121_ext.so` or compile/cache it for sm_121."""
    global _EXT, _TRIED
    if _EXT is not None:
        return _EXT
    if _TRIED:
        return None
    _TRIED = True

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(pkg_dir, f"{EXT_NAME}.so")
    if os.path.exists(cand):
        try:
            _EXT = _load_so(cand)
            log.info("[k3-kda-sm121] loaded AOT sm_121 extension from %s", cand)
            return _EXT
        except Exception as e:  # noqa: BLE001
            log.warning("[k3-kda-sm121] failed to load AOT %s (%s); trying cache build", cand, e)

    try:
        from . import _k3kda_verify_sm121_ext as ext  # type: ignore[attr-defined]
        _EXT = ext
        log.info("[k3-kda-sm121] loaded package AOT sm_121 extension")
        return _EXT
    except Exception:
        pass

    cache_root = os.environ.get("K3_KDA_SM121_CACHE_DIR") or os.path.join(
        os.environ.get("VLLM_CACHE_ROOT", "/tmp"),
        "k3_kda_verify_sm121",
    )
    tag = f"{_source_sha12()}_pt{torch.__version__.replace('+', '_')}"
    build_dir = os.path.join(cache_root, tag)
    cached_so = os.path.join(build_dir, f"{EXT_NAME}.so")
    if os.path.exists(cached_so):
        try:
            _EXT = _load_so(cached_so)
            log.info("[k3-kda-sm121] loaded cached sm_121 extension from %s", cached_so)
            return _EXT
        except Exception as e:  # noqa: BLE001
            log.warning("[k3-kda-sm121] cached .so load failed (%s); rebuilding", e)

    try:
        _EXT = build_extension(build_dir, out_so_path=cached_so)
        log.info("[k3-kda-sm121] compiled and cached sm_121 extension at %s", cached_so)
        return _EXT
    except Exception as e:  # noqa: BLE001
        log.warning("[k3-kda-sm121] sm_121 extension unavailable (%s); keeping stock Triton", e)
        return None


def allocate_pending_conv(
    max_num_reqs: int,
    conv_dim: int,
    spec_query_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Allocate race-free pending conv timeline `[max_num_reqs, conv_dim, spec_query_len + 3]`."""
    return torch.empty(
        (max_num_reqs, conv_dim, spec_query_len + CONV_WIDTH - 1),
        dtype=dtype,
        device=device,
    )


def verify_sm121(
    *,
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    pending_conv: torch.Tensor | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    parent: torch.Tensor | None = None,
    lower_bound: float | None = -5.0,
    null_block_id: int = 0,
    spec_query_len: int = 6,
    bv_mode: int | None = None,
) -> torch.Tensor:
    """Direct SM_121 fused depth-4 conv1d + parent-aware KDA RecoverSSM verify."""
    ext = _EXT or get_extension()
    assert ext is not None, "k3kda_verify_sm121 extension not loaded"
    ext.launch_kda_verify_sm121(
        mixed_qkv,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        conv_weight,
        conv_bias,
        conv_state,
        pending_conv,
        checkpoint_state,
        correction_cache,
        kg_cache,
        out,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        parent,
        float(lower_bound if lower_bound is not None else 0.0),
        lower_bound is not None,
        int(null_block_id),
        int(spec_query_len),
        int(_bv_verify() if bv_mode is None else bv_mode),
    )
    return out


def verify_onorm_sm121(
    *,
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    g2: torch.Tensor,
    norm_w: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    pending_conv: torch.Tensor | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    out: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    parent: torch.Tensor | None = None,
    lower_bound: float | None = -5.0,
    norm_eps: float = 1e-5,
    null_block_id: int = 0,
    spec_query_len: int = 6,
    bv_mode: int | None = None,
) -> torch.Tensor:
    """Fused conv1d + KDA RecoverSSM verify + exact gated RMSNorm (o_norm).

    When `bv_mode == 128` and `parent is None`, executes in ONE single SM_121 launch (`BV=128`).
    Otherwise runs `launch_kda_verify_sm121` (`BV=32` or `BV=16` tree) + native in-place `launch_kda_onorm_sm121`.
    """
    ext = _EXT or get_extension()
    assert ext is not None, "k3kda_verify_sm121 extension not loaded"
    bv = _bv_verify() if bv_mode is None else int(bv_mode)
    if bv == 128 and parent is None:
        ext.launch_kda_verify_onorm_sm121(
            mixed_qkv, raw_g, raw_beta, g2, norm_w,
            A_log, dt_bias, conv_weight, conv_bias, conv_state, pending_conv,
            checkpoint_state, correction_cache, kg_cache, out,
            query_start_loc, state_indices, num_accepted_tokens,
            float(lower_bound if lower_bound is not None else 0.0),
            lower_bound is not None,
            float(norm_eps),
            int(null_block_id),
            int(spec_query_len),
        )
        return out
    verify_sm121(
        mixed_qkv=mixed_qkv, raw_g=raw_g, raw_beta=raw_beta,
        A_log=A_log, dt_bias=dt_bias, conv_weight=conv_weight, conv_bias=conv_bias,
        conv_state=conv_state, pending_conv=pending_conv, checkpoint_state=checkpoint_state,
        correction_cache=correction_cache, kg_cache=kg_cache, out=out,
        query_start_loc=query_start_loc, state_indices=state_indices,
        num_accepted_tokens=num_accepted_tokens, parent=parent,
        lower_bound=lower_bound, null_block_id=null_block_id,
        spec_query_len=spec_query_len, bv_mode=bv,
    )
    ext.launch_kda_onorm_sm121(out, g2, norm_w, float(norm_eps))
    return out


def commit_sm121(
    *,
    conv_base_addrs: torch.Tensor,
    conv_block_strides: torch.Tensor,
    conv_dim_strides: torch.Tensor,
    conv_tok_strides: torch.Tensor,
    pending_base_addrs: torch.Tensor,
    pending_req_strides: torch.Tensor,
    pending_dim_stride: int,
    pending_tok_stride: int,
    conv_dim: int,
    state_base_addrs: torch.Tensor,
    state_block_strides: torch.Tensor,
    corr_base_addrs: torch.Tensor,
    corr_block_strides: torch.Tensor,
    kg_base_addrs: torch.Tensor,
    kg_block_strides: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    boundary_state_indices: torch.Tensor,
    boundary_recovery_lens: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    num_computed_tokens: torch.Tensor | None = None,
    mamba_block_size: int | None = None,
    accepted_path: torch.Tensor | None = None,
    lower_bound: float | None = -5.0,
    null_block_id: int = 0,
    spec_query_len: int = 6,
    num_layers: int = 1,
    num_heads: int = 12,
    state_ref: torch.Tensor | None = None,
    corr_ref: torch.Tensor | None = None,
    kg_ref: torch.Tensor | None = None,
    bv_mode: int | None = None,
) -> None:
    """Direct SM_121 cross-layer conv_state + FP32 KDA state commit."""
    ext = _EXT or get_extension()
    assert ext is not None, "k3kda_verify_sm121 extension not loaded"
    assert state_ref is not None and corr_ref is not None and kg_ref is not None
    ext.launch_kda_commit_sm121(
        conv_base_addrs,
        conv_block_strides,
        conv_dim_strides,
        conv_tok_strides,
        pending_base_addrs,
        pending_req_strides,
        int(pending_dim_stride),
        int(pending_tok_stride),
        int(conv_dim),
        state_base_addrs,
        state_block_strides,
        corr_base_addrs,
        corr_block_strides,
        kg_base_addrs,
        kg_block_strides,
        A_log,
        dt_bias,
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        request_indices,
        block_table,
        num_computed_tokens,
        int(mamba_block_size or 1),
        accepted_path,
        float(lower_bound if lower_bound is not None else 0.0),
        lower_bound is not None,
        int(null_block_id),
        int(spec_query_len),
        int(num_layers),
        int(num_heads),
        int(state_ref.stride(1)),
        int(state_ref.stride(2)),
        int(corr_ref.stride(1)),
        int(corr_ref.stride(2)),
        int(corr_ref.stride(3)),
        int(kg_ref.stride(1)),
        int(kg_ref.stride(2)),
        int(kg_ref.stride(3)),
        int(_bv_commit() if bv_mode is None else bv_mode),
    )


def _layer_eligible(layer) -> bool:
    """Check whether a KimiK3DeltaAttention layer matches the SM121 fused verify/commit contract."""
    if getattr(layer, "recoverssm_backend", None) == "cute":
        return False
    if not getattr(layer, "use_recoverssm", False):
        return False
    if getattr(layer, "head_dim", 0) != HEAD_DIM or getattr(layer, "conv_size", 0) != CONV_WIDTH:
        return False
    if not (1 <= int(getattr(layer, "spec_query_len", 0)) <= MAX_Q):
        return False
    kv = getattr(layer, "kv_cache", None)
    if kv is None or len(kv) < 2:
        return False
    conv_state, state = kv[:2]
    if not (conv_state.is_cuda and state.is_cuda):
        return False
    if conv_state.dtype != torch.bfloat16 or state.dtype != torch.float32:
        return False
    if state.stride(3) != 1 or (state.stride(2) % 4) != 0 or (state.data_ptr() % 16) != 0:
        return False
    return True


def _ensure_pending_conv(layer) -> torch.Tensor:
    pc = getattr(layer, "_k3_pending_conv", None)
    if pc is None:
        rec = layer.recoverssm_records
        max_reqs = int(rec.correction.shape[0])
        conv_dim = 3 * int(layer.local_projection_size)
        pc = allocate_pending_conv(
            max_reqs,
            conv_dim,
            int(layer.spec_query_len),
            layer.kv_cache[0].dtype,
            layer.kv_cache[0].device,
        )
        layer._k3_pending_conv = pc
    return pc


def install() -> bool:
    """Hook KimiK3DeltaAttention._recoverssm_verify and KDARecoverSSMCommitContext when K3_KDA_VERIFY_SM121=1."""
    global _INSTALLED
    if not enabled():
        return False
    if _INSTALLED:
        return True

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) != (12, 1):
            log.warning(
                "[k3-kda-sm121] %s=1 requested on sm_%d%d (targets sm_121); keeping stock Triton RecoverSSM",
                ENV_VAR, major, minor,
            )
            return False

    ext = get_extension()
    if ext is None:
        log.warning("[k3-kda-sm121] %s=1 requested but extension failed to load; keeping stock Triton", ENV_VAR)
        return False

    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.models.kimi_k3.nvidia.kda import KimiK3DeltaAttention
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadata
    from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMCommitContext
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    _ORIG["kda_init"] = KimiK3DeltaAttention.__init__
    _ORIG["forward"] = KimiK3DeltaAttention._forward
    _ORIG["verify"] = KimiK3DeltaAttention._recoverssm_verify
    _ORIG["ctx_create"] = KDARecoverSSMCommitContext.create
    _ORIG["ctx_commit"] = KDARecoverSSMCommitContext.commit

    def _sm121_kda_init(self, *args, **kwargs):
        _ORIG["kda_init"](self, *args, **kwargs)
        if getattr(self, "use_recoverssm", False) and self.head_dim == HEAD_DIM and self.conv_size == CONV_WIDTH:
            rec = getattr(self, "recoverssm_records", None)
            if rec is not None and 1 <= int(self.spec_query_len) <= MAX_Q:
                conv_dtype = self.get_state_dtype()[0]
                self._k3_pending_conv = allocate_pending_conv(
                    int(rec.correction.shape[0]),
                    3 * int(self.local_projection_size),
                    int(self.spec_query_len),
                    conv_dtype,
                    rec.correction.device,
                )

    def _sm121_recoverssm_verify(
        self,
        m,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        if (
            not _layer_eligible(self)
            or mixed_qkv.dtype != torch.bfloat16
            or mixed_qkv.stride(1) != 1
            or raw_g.dtype != torch.bfloat16
            or raw_beta.dtype != torch.bfloat16
        ):
            return _ORIG["verify"](self, m, mixed_qkv, raw_g, raw_beta, conv_weight, query_start_loc, out)

        num_tokens = mixed_qkv.shape[0]
        if out is None:
            out = mixed_qkv.new_empty((1, num_tokens, self.local_num_heads, self.head_dim))
        state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
        records = self.recoverssm_records
        conv_state, state = self.kv_cache[:2]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        pending_conv = _ensure_pending_conv(self)
        parent = getattr(m, "k3_tree_parent", None)
        verify_sm121(
            mixed_qkv=mixed_qkv,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            conv_weight=conv_weight,
            conv_bias=self.conv1d.bias,
            conv_state=conv_state,
            pending_conv=pending_conv,
            checkpoint_state=state,
            correction_cache=records.correction,
            kg_cache=records.key_gate,
            out=out,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            num_accepted_tokens=m.num_accepted_tokens,
            parent=parent,
            lower_bound=self.gate_lower_bound,
            null_block_id=NULL_BLOCK_ID,
            spec_query_len=self.spec_query_len,
        )
        return out

    @classmethod
    def _sm121_ctx_create(cls, layers: Sequence[Any], **kwargs):
        ctx = _ORIG["ctx_create"].__func__(cls, layers, **kwargs)
        if layers and all(_layer_eligible(layer) for layer in layers):
            pcs = tuple(_ensure_pending_conv(layer) for layer in layers)
            device = ctx.checkpoints[0].device
            ctx._k3_sm121_pending_convs = pcs
            ctx._k3_sm121_pending_addrs = torch.tensor(
                [t.data_ptr() for t in pcs], dtype=torch.int64, device=device
            )
            ctx._k3_sm121_pending_req_strides = torch.tensor(
                [t.stride(0) for t in pcs], dtype=torch.int64, device=device
            )
            ctx._k3_sm121_pending_dim_stride = int(pcs[0].stride(1))
            ctx._k3_sm121_pending_tok_stride = int(pcs[0].stride(2))
            ctx._k3_sm121_enabled = True
            pc_mb = sum(t.numel() * t.element_size() for t in pcs) / 1048576.0
            log.info(
                "[k3-kda-sm121] attached SM121 cross-layer commit for %d KDA layers (pending_conv=%.2f MiB, bv_v=%d, bv_c=%d)",
                len(layers), pc_mb, _bv_verify(), _bv_commit(),
            )
        else:
            ctx._k3_sm121_enabled = False
        return ctx

    def _sm121_ctx_commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
        accepted_path: torch.Tensor | None = None,
    ) -> None:
        if not getattr(self, "_k3_sm121_enabled", False):
            return _ORIG["ctx_commit"](
                self,
                num_accepted_tokens,
                state_indices,
                query_start_loc,
                request_indices=request_indices,
                block_table=block_table,
                num_computed_tokens=num_computed_tokens,
                mamba_block_size=mamba_block_size,
            )
        batch = int(state_indices.shape[0])
        if batch == 0:
            return
        state_ref = self.checkpoints[0]
        commit_sm121(
            conv_base_addrs=self.conv_state_base_addrs,
            conv_block_strides=self.conv_state_block_strides,
            conv_dim_strides=self.conv_state_dim_strides,
            conv_tok_strides=self.conv_state_token_strides,
            pending_base_addrs=self._k3_sm121_pending_addrs,
            pending_req_strides=self._k3_sm121_pending_req_strides,
            pending_dim_stride=self._k3_sm121_pending_dim_stride,
            pending_tok_stride=self._k3_sm121_pending_tok_stride,
            conv_dim=int(self.conv_states[0].shape[1]),
            state_base_addrs=self.state_base_addrs,
            state_block_strides=self.state_block_strides,
            corr_base_addrs=self.correction_cache_base_addrs,
            corr_block_strides=self.correction_cache_block_strides,
            kg_base_addrs=self.kg_cache_base_addrs,
            kg_block_strides=self.kg_cache_block_strides,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_accepted_tokens=num_accepted_tokens,
            state_indices=state_indices,
            query_start_loc=query_start_loc,
            commit_lens=self.commit_lens,
            final_state_indices=self.final_state_indices,
            boundary_state_indices=self.boundary_state_indices,
            boundary_recovery_lens=self.boundary_recovery_lens,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
            accepted_path=accepted_path,
            lower_bound=self.lower_bound,
            null_block_id=NULL_BLOCK_ID,
            spec_query_len=self.spec_query_len,
            num_layers=len(self.checkpoints),
            num_heads=int(state_ref.shape[1]),
            state_ref=state_ref,
            corr_ref=self.correction_caches[0],
            kg_ref=self.kg_caches[0],
        )

    @eager_break_during_capture
    def _sm121_forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        if _fuse_onorm() and _layer_eligible(self):
            forward_context = get_forward_context()
            attn_metadata_raw = forward_context.attn_metadata
            if isinstance(attn_metadata_raw, dict):
                m = attn_metadata_raw.get(self.prefix)
                if (
                    isinstance(m, KimiK3KDAMetadata)
                    and m.num_spec_decodes > 0
                    and m.num_prefills == 0
                    and m.num_decodes == 0
                    and self.o_norm.bias is None
                    and getattr(self.o_norm, "activation", "sigmoid") == "sigmoid"
                    and mixed_qkv.dtype == torch.bfloat16
                    and mixed_qkv.stride(1) == 1
                    and g1.dtype == torch.bfloat16
                    and g2.dtype == torch.bfloat16
                    and g2.stride(-1) == 1
                    and beta.dtype == torch.bfloat16
                ):
                    num_actual_tokens = m.num_actual_tokens
                    mq = mixed_qkv[:num_actual_tokens]
                    g1_s = g1[:, :num_actual_tokens]
                    g2_s = g2[:num_actual_tokens]
                    beta_s = beta[:, :num_actual_tokens]
                    out_s = core_attn_out[:, :num_actual_tokens]
                    conv_weights = self.conv1d.weight.view(
                        self.conv1d.weight.size(0), self.conv1d.weight.size(2)
                    )
                    conv_state, state = self.kv_cache[:2]
                    if not is_conv_state_dim_first():
                        conv_state = conv_state.transpose(-1, -2)
                    state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
                    spec_cu_seqlens = m.spec_query_start_loc[: m.num_spec_decodes + 1]
                    records = self.recoverssm_records
                    pending_conv = _ensure_pending_conv(self)
                    parent = getattr(m, "k3_tree_parent", None)
                    verify_onorm_sm121(
                        mixed_qkv=mq,
                        raw_g=g1_s,
                        raw_beta=beta_s,
                        g2=g2_s,
                        norm_w=self.o_norm.weight,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        conv_weight=conv_weights,
                        conv_bias=self.conv1d.bias,
                        conv_state=conv_state,
                        pending_conv=pending_conv,
                        checkpoint_state=state,
                        correction_cache=records.correction,
                        kg_cache=records.key_gate,
                        out=out_s,
                        query_start_loc=spec_cu_seqlens,
                        state_indices=state_indices,
                        num_accepted_tokens=m.num_accepted_tokens,
                        parent=parent,
                        lower_bound=self.gate_lower_bound,
                        norm_eps=self.o_norm.eps,
                        null_block_id=NULL_BLOCK_ID,
                        spec_query_len=self.spec_query_len,
                    )
                    return
        _ORIG["forward"](self, mixed_qkv, g1, g2, beta, core_attn_out)

    KimiK3DeltaAttention.__init__ = _sm121_kda_init
    KimiK3DeltaAttention._forward = _sm121_forward
    KimiK3DeltaAttention._recoverssm_verify = _sm121_recoverssm_verify
    KDARecoverSSMCommitContext.create = _sm121_ctx_create
    KDARecoverSSMCommitContext.commit = _sm121_ctx_commit

    _INSTALLED = True
    log.info(
        "[k3-kda-sm121] installed SM_121 fused conv1d + parent-aware KDA RecoverSSM verify & commit (bv_v=%d, bv_c=%d, fuse_onorm=%s)",
        _bv_verify(), _bv_commit(), _fuse_onorm(),
    )
    return True


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build AOT _k3kda_verify_sm121_ext.so for sm_121")
    ap.add_argument("--build", action="store_true", help="Compile AOT .so")
    ap.add_argument("--build-dir", default="/tmp/build_k3kda_verify_sm121")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{EXT_NAME}.so"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.build:
        build_extension(args.build_dir, out_so_path=args.out, verbose=args.verbose)
        print(f"BUILT OK: {args.out} ({os.path.getsize(args.out)} bytes)")
