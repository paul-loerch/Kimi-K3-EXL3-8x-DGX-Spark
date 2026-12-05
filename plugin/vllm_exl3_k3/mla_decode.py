# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in K3 MLA decode (K3_MLA_DECODE=k3; default off = the image's TRITON_MLA kernel, unchanged).

Rebinds TritonMLAImpl.forward_mqa in every vLLM process (the plugin is a general plugin) to a K3-specific sm_121 kernel
(k3mla_kernel.py, vendored from k3mla.py): one CTA reads each KV tile once for a group
of heads x ALL rows of a verify block (instead of one program per row and 16 heads), split-KV with a fixed split count
per (requests, rows) shape (CUDA-graph safe), fp32 LSE, deterministic merge.

What it changes against the stock forward_mqa:
  * LSE is fp32 (as patch 101 does for the stock path).
  * Causal multi-token decode WITH DCP is supported: row j of a verify block of M tokens sees the local tokens of the
    global positions < S - (M-1-j), S = attn_metadata.decode.dcp_tot_seq_lens (closed form of get_dcp_local_seq_lens,
    computed inside the kernel). The stock assert "causal multi-token decode is not supported with DCP" does not apply
    on this path. (Patch 103 does the same for the stock kernel; the two are independent.)
  * Rows without a visible token give out 0 / lse -inf (stock: NaN / -inf); the DCP combine weighs them 0 either way.
Falls back to the stock method (same call) for anything outside the kernel's contract: fp8 KV cache, a latent other than
512 + 64, VLLM_BATCH_INVARIANT, a non-uniform decode block.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.k3.mla")

ENV = "K3_MLA_DECODE"
_installed = False
_orig_forward_mqa = None
_stats = {"k3": 0, "fallback": 0}
_spec = {"on": False, "check": False, "checked": 0}     # K3_SPEC (spec/__init__.py); all False = the release path, unchanged
MAX_ROWS_PER_LAUNCH = 4                                 # the GPU-tested kernel shapes are M = 1, 2, 4 (3 pads to 4)


def enable_spec(check: bool = False) -> None:
    """Called by spec.install() only (K3_SPEC on): split wide verify blocks, refuse the stock fallback for multi-token blocks."""
    _spec["on"], _spec["check"] = True, bool(check)


def split_rows(M: int, cap: int = MAX_ROWS_PER_LAUNCH) -> list[tuple[int, int]]:
    """(first row, rows) of each kernel launch for a verify block of M rows: 5 -> [(0, 4), (4, 1)], 6 -> [(0, 4), (4, 2)]."""
    out, r = [], 0
    while r < M:
        m = min(cap, M - r)
        out.append((r, m))
        r += m
    return out


def sub_block_len_offset(M: int, r0: int, m: int) -> int:
    """Rows r0 .. r0+m-1 of an M-row causal block are an m-row causal block of a sequence that is this many tokens shorter
    (row j of M sees global positions < S - (M-1-j); with j = r0 + i: < (S - (M - r0 - m)) - (m-1-i))."""
    return M - r0 - m


def dcp_local_len(g, rank: int, dcp_size: int, interleave: int):
    """Rank-local token count of the global prefix length g (tensor or int): the closed form of vLLM's get_dcp_local_seq_lens
    (backends/utils.py:1180-1192) and of the kernel's causal_dcp rule."""
    per = interleave * dcp_size
    full = g // per
    rem = g - full * per
    over = rem - rank * interleave
    if hasattr(over, "clamp"):
        return full * interleave + over.clamp(min=0, max=interleave)
    return full * interleave + min(max(over, 0), interleave)


def run_blocks(K, q, kv_cache, block_table, lens, *, B, M, ext_mode, o, lse, workspace_for, kernel_kwargs):
    """Wide verify block (M > MAX_ROWS_PER_LAUNCH) as several launches of tested shapes. q [B*M, H, D], o [B*M, H, 512], lse [B*M, H]."""
    import torch
    H = q.shape[1]
    qv, ov, lv = q.view(B, M, H, q.shape[-1]), o.view(B, M, H, o.shape[-1]), lse.view(B, M, H)
    for r0, m in split_rows(M):
        off = sub_block_len_offset(M, r0, m) if ext_mode != "uniform" else 0
        sub_lens = (lens - off).clamp(min=0) if off else lens
        sub_mode = ext_mode
        if m == 1 and ext_mode != "uniform":
            # one row: the GPU-tested M = 1 shape is the uniform rule on the row's own (rank-local) extent
            sub_mode = "uniform"
            if ext_mode == "causal_dcp":
                sub_lens = dcp_local_len(sub_lens, kernel_kwargs["dcp_rank"], kernel_kwargs["dcp_size"], kernel_kwargs["interleave"])
        q_sub = qv[:, r0:r0 + m].reshape(B * m, H, q.shape[-1]).contiguous()     # rows b * m + j, unit strides (a copy only when B > 1)
        did_sm = False
        if mode() == "sm121" and q_sub.dtype == torch.bfloat16 and kv_cache.dtype == torch.bfloat16:
            from . import k3mla_sm121 as SM
            scfg = SM.sm121_config(B, m, H) if SM.available() else None
            if scfg is not None:
                hg, S, bn, st = scfg
                ws = workspace_for(B * m, H, S)
                if ws.numel() >= K.workspace_floats(B * m, H, S):
                    o_sub, l_sub = SM.k3_mla_decode_sm121(
                        q_sub, kv_cache, block_table, sub_lens, M=m, ext_mode=sub_mode,
                        workspace=ws, hg=hg, num_splits=S, bn=bn, stages=st, **kernel_kwargs)
                    did_sm = True
        if not did_sm:
            cfg = K.default_config(m, H)
            S = K.num_splits_for(B, m, H, cfg)
            ws = workspace_for(B * m, H, S)
            assert ws.numel() >= K.workspace_floats(B * m, H, S), (ws.numel(), B, m, H, S)
            o_sub, l_sub = K.k3_mla_decode(q_sub, kv_cache, block_table, sub_lens, M=m, ext_mode=sub_mode, cfg=cfg, num_splits=S,
                                           workspace=ws, **kernel_kwargs)
        ov[:, r0:r0 + m] = o_sub.view(B, m, H, -1)
        lv[:, r0:r0 + m] = l_sub.view(B, m, H)
    return o, lse


def extent_mismatches(K, global_lens, local_lens, M, rank, dcp_size, interleave) -> list[tuple]:
    """Review B16 F5 as a host check: the closed form the kernel applies must give, for the LAST row of every request, exactly the
    rank-local length the metadata builder computed (decode.seq_lens). Returns [(request, global, kernel extent, builder local)]."""
    bad = []
    for b, (g, loc) in enumerate(zip(global_lens, local_lens)):
        ext = K.row_extents_host(int(g), M, "causal_dcp", rank, dcp_size, interleave)
        if ext[-1] != int(loc) or any(not 0 <= y - x <= 1 for x, y in zip(ext, ext[1:])):
            bad.append((b, int(g), ext[-1], int(loc)))
    return bad


def mode() -> str:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off", "stock"):
        return "stock"
    if v in ("k3", "sm121"):
        return v
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 'k3', 'sm121', or unset / 'stock'")


def plan(num_decodes: int, query_len: int, causal: bool, dcp_world_size: int) -> str:
    """Which per-row extent rule the kernel applies (pure function, CPU-tested)."""
    if query_len <= 1 or not causal:
        return "uniform"          # M = 1 decode or a non-causal draft block: every row sees seq_lens (local under DCP)
    if dcp_world_size <= 1:
        return "causal"           # row j sees seq_lens - (M-1-j)
    return "causal_dcp"           # row j: local share of global positions < dcp_tot_seq_lens - (M-1-j)


def eligible(impl, q, kv_cache) -> str | None:
    """None if the K3 kernel handles this call, else the reason for the fallback."""
    import torch
    import vllm.envs as envs
    if envs.VLLM_BATCH_INVARIANT:
        return "VLLM_BATCH_INVARIANT"
    if kv_cache.dtype != torch.bfloat16 and kv_cache.dtype != torch.float16:
        return f"kv cache dtype {kv_cache.dtype}"
    qd = q[0].dtype if isinstance(q, tuple) else q.dtype
    if qd != kv_cache.dtype:
        return f"q dtype {qd} != kv dtype {kv_cache.dtype}"
    if impl.kv_lora_rank != 512 or kv_cache.shape[-1] != 576:
        return f"latent {impl.kv_lora_rank} / record {kv_cache.shape[-1]}"
    return None


def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
    """Drop-in for TritonMLAImpl.forward_mqa (same arguments, returns (o [B, H, 512], lse [B, H] fp32))."""
    import torch
    reason = eligible(self, q, kv_c_and_k_pe_cache)
    if reason is not None:
        if _spec["on"] and attn_metadata.decode is not None and attn_metadata.decode.seq_lens.shape[0] \
                and (q[0] if isinstance(q, tuple) else q).shape[0] != attn_metadata.decode.seq_lens.shape[0]:
            # K3_SPEC: the stock kernel asserts on a DCP verify block and its workspace is reserved for one row per request
            raise RuntimeError(f"[k3-spec] verify block outside the K3 MLA kernel's contract ({reason}); speculation cannot use the stock fallback")
        _stats["fallback"] += 1
        if _stats["fallback"] == 1:
            log.warning("[k3-mla] falling back to the stock TRITON_MLA decode: %s", reason)
        return _orig_forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer)
    from . import k3mla_kernel as K
    assert kv_c_and_k_pe_cache.numel() > 0
    assert attn_metadata.decode is not None
    if type(q) is tuple:
        q = torch.cat(q, dim=-1)
    B, H = q.shape[0], q.shape[1]
    o = torch.empty(B, H, self.kv_lora_rank, dtype=q.dtype, device=q.device)
    lse = torch.empty(B, H, dtype=torch.float32, device=q.device)
    block_table = attn_metadata.decode.block_table
    seq_lens = attn_metadata.decode.seq_lens
    num_decodes = seq_lens.shape[0]
    query_len, remainder = divmod(B, num_decodes) if num_decodes else (1, 0)
    assert remainder == 0, f"non-uniform decode block: {B} query rows over {num_decodes} requests"
    if num_decodes == 0:
        # review B16 F7: a graph captured here would contain no attention kernel at all; unreachable from Kimi-K3's layer
        # (forward_mqa only runs with num_decode_tokens > 0), so refuse it loudly under capture instead of baking zeros in.
        assert not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()), "k3-mla: num_decodes == 0 during CUDA-graph capture"
        return o.zero_(), lse.fill_(float("-inf"))
    ext_mode = plan(num_decodes, query_len, bool(getattr(attn_metadata, "causal", True)), self.dcp_world_size)
    lens = seq_lens
    interleave = 1
    if ext_mode == "causal_dcp":
        lens = attn_metadata.decode.dcp_tot_seq_lens
        assert lens is not None and lens.shape[0] == num_decodes, "DCP verify needs the global sequence lengths"
        interleave = int(self._vllm_config.parallel_config.cp_kv_cache_interleave_size)
    if _spec["on"] and query_len > 1:
        if _spec["check"] and ext_mode == "causal_dcp" and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
            bad = extent_mismatches(K, lens.tolist(), seq_lens.tolist(), query_len, int(self.dcp_rank), int(self.dcp_world_size), interleave)
            assert not bad, f"[k3-spec] DCP extents differ from the builder's local lengths (request, global, kernel, builder): {bad[:4]}"
            _spec["checked"] += 1
        max_sm = MAX_ROWS_PER_LAUNCH
        if mode() == "sm121":
            from . import k3mla_sm121 as SM
            max_sm = 6 if SM.m6_enabled() else 5
        if query_len > max_sm:
            run_blocks(K, q, kv_c_and_k_pe_cache, block_table, lens, B=num_decodes, M=query_len, ext_mode=ext_mode, o=o, lse=lse,
                       workspace_for=lambda rows, h, s_: _workspace(rows, h, s_, q.device),
                       kernel_kwargs=dict(sm_scale=self.scale, dcp_rank=int(self.dcp_rank), dcp_size=int(self.dcp_world_size),
                                          interleave=interleave))
            _stats["k3"] += 1
            return o, lse
    used_sm121 = False
    if mode() == "sm121" and q.dtype == torch.bfloat16 and kv_c_and_k_pe_cache.dtype == torch.bfloat16:
        from . import k3mla_sm121 as SM
        scfg = SM.sm121_config(num_decodes, query_len, H) if SM.available() else None
        if scfg is not None:
            hg, S, bn, st = scfg
            ws = _workspace(B, H, S, q.device)
            if ws.numel() >= K.workspace_floats(B, H, S):
                SM.k3_mla_decode_sm121(
                    q, kv_c_and_k_pe_cache, block_table, lens, M=query_len, ext_mode=ext_mode, out=o, lse=lse,
                    sm_scale=self.scale, dcp_rank=int(self.dcp_rank), dcp_size=int(self.dcp_world_size),
                    interleave=interleave, workspace=ws, hg=hg, num_splits=S, bn=bn, stages=st,
                )
                used_sm121 = True
    if not used_sm121:
        cfg = K.default_config(query_len, H)
        S = K.num_splits_for(num_decodes, query_len, H, cfg)
        ws = _workspace(B, H, S, q.device)
        # review B16 F4: never let the kernel wrapper fall back to its own torch.empty (k3mla.py:269) -- a too-small view is a bug, fail loudly
        assert ws.numel() >= K.workspace_floats(B, H, S), (ws.numel(), B, H, S)
        K.k3_mla_decode(q, kv_c_and_k_pe_cache, block_table, lens, M=query_len, ext_mode=ext_mode, out=o, lse=lse,
                        sm_scale=self.scale, dcp_rank=int(self.dcp_rank), dcp_size=int(self.dcp_world_size),
                        interleave=interleave, cfg=cfg, num_splits=S, workspace=ws)
    _stats["k3"] += 1
    if _stats["k3"] == 1:   # review B16 F3: proof of USE (not only install) in every worker; runs once, in the eager warm-up before capture
        log.info("[k3-mla] first K3 decode call: rows=%d heads=%d M=%d requests=%d splits=%d ext=%s page=%d dcp=%d/%d kv=%s",
                 B, H, query_len, num_decodes, S, ext_mode, kv_c_and_k_pe_cache.shape[1], int(self.dcp_rank),
                 int(self.dcp_world_size), kv_c_and_k_pe_cache.dtype)
    return o, lse


def _workspace(rows, H, S, device):
    """Split partials: the shared decode workspace the stock path reserves (rows x H x splits(max_model_len) x 513 fp32,
    >= what this kernel needs because its split count is <= the stock one); a direct allocation without a workspace manager."""
    import torch
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized
    shape = (rows, H, S, 513)
    if is_workspace_manager_initialized():
        (ws,) = current_workspace_manager().get_simultaneous((shape, torch.float32))
        return ws.view(-1)
    return torch.empty(rows * H * S * 513, dtype=torch.float32, device=device)


def install() -> bool:
    """Called from register_all(); rebinds only when K3_MLA_DECODE=k3. Returns True if installed."""
    global _installed, _orig_forward_mqa
    if mode() not in ("k3", "sm121"):
        return False
    if mode() == "sm121":
        from . import k3mla_sm121
        k3mla_sm121.available()
    if _installed:
        return True
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl
    _orig_forward_mqa = TritonMLAImpl.forward_mqa
    TritonMLAImpl.forward_mqa = forward_mqa
    TritonMLAImpl._k3_mla_decode = True
    _installed = True
    log.info("[k3-mla] K3 MLA decode kernel installed (K3_MLA_DECODE=k3): TritonMLAImpl.forward_mqa rebound; fp32 LSE; "
             "DCP causal multi-token decode enabled on this path")
    return True
