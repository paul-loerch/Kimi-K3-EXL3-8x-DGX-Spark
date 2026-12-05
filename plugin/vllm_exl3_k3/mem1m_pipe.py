# SPDX-License-Identifier: AGPL-3.0-or-later
"""B45: Double-Buffered 2-Stream 1M Context Slab Pipelining (opt-in K3_MEM1M_PIPE=1; default off).

Overlaps slab `i+1`'s latent gather + DCP all-gather + KV reorg + `kv_b_proj` on a dedicated
high-priority CUDA stream (`priority=-1`) behind slab `i`'s `k3_mla_prefill_split_kv` compute
on the main stream!

Design:
  * Extra VRAM: ONE cached second latent workspace `ws_b = empty_like(workspace)` (~22.8 MiB for
    `K3_MEM1M_CTX_ROWS=18432`, DCP=8, bf16), alternating `ws[0] / ws[1]` across even/odd slabs.
  * Bounded depth-2 pipeline: `prep_stream` waits on `attn_done[nxt_slot]` before launching slab
    `i+1` prep (so at most 2 `kv_nope` tensors are live at once and `ws[nxt_slot]` is never clobbered).
  * Memory lifetime safety: every tensor produced on `prep_stream` and consumed on `main_stream`
    calls `.record_stream(main_stream)` before release; `prep_stream` waits on `start_ev` from
    `main_stream` before slab 0; `main_stream.wait_stream(prep_stream)` runs at loop exit.
  * Bit-exact parity: slab attention and `accumulate_mla_context_chunk` execute in the EXACT SAME
    serial order `0, 1, ..., n-1` on identical inputs -> `torch.equal` (`max_abs == 0.0`) vs `mem1m.py`!
  * Safe fallback: when `n <= 1`, `torch.cuda.is_current_stream_capturing()`, or CPU tensors,
    delegates directly to serial `mem1m.lean_context_parallel_compute_prefill_context`.
"""
from __future__ import annotations

import logging
import os

import torch

from . import mem1m

log = logging.getLogger("vllm.k3.mem1m_pipe")

ENV = "K3_MEM1M_PIPE"
ENV_OVERLAP_KVB = "K3_MEM1M_PIPE_OVERLAP_KVB"

_installed = False
_orig_context = None
_M = None
_PREP_STREAMS: dict[torch.device, torch.cuda.Stream] = {}
_WS_CACHE: dict[tuple[torch.device, tuple[int, ...], torch.dtype], torch.Tensor] = {}
_EVENTS_CACHE: dict[torch.device, tuple[torch.cuda.Event, list[torch.cuda.Event], list[torch.cuda.Event]]] = {}

_stats = {
    "calls": 0,
    "pipelined_calls": 0,
    "serial_fallbacks": 0,
    "slabs": 0,
    "split_kv_slabs": 0,
    "extra_ws_bytes": 0,
}


def enabled() -> bool:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off", "false"):
        return False
    if v in ("1", "on", "true"):
        return True
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are '1' or unset / '0'")


def overlap_kvb_enabled() -> bool:
    return os.environ.get(ENV_OVERLAP_KVB, "1").strip().lower() not in ("0", "off", "false")


def _get_prep_stream(device: torch.device) -> torch.cuda.Stream:
    dev = torch.device(device)
    s = _PREP_STREAMS.get(dev)
    if s is None:
        s = torch.cuda.Stream(device=dev, priority=-1)
        _PREP_STREAMS[dev] = s
    return s


def _get_second_workspace(workspace: torch.Tensor) -> torch.Tensor:
    key = (torch.device(workspace.device), tuple(workspace.shape), workspace.dtype)
    ws_b = _WS_CACHE.get(key)
    if ws_b is None:
        ws_b = torch.empty_like(workspace)
        _WS_CACHE[key] = ws_b
        _stats["extra_ws_bytes"] = ws_b.numel() * ws_b.element_size()
        log.info(
            "[k3-mem1m-pipe] allocated double-buffered latent workspace %s %s (%.2f MiB)",
            tuple(ws_b.shape), ws_b.dtype, _stats["extra_ws_bytes"] / 1048576.0,
        )
    return ws_b


def _get_events(device: torch.device):
    dev = torch.device(device)
    evs = _EVENTS_CACHE.get(dev)
    if evs is None:
        start_ev = torch.cuda.Event(enable_timing=False)
        prep_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        attn_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        evs = (start_ev, prep_done, attn_done)
        _EVENTS_CACHE[dev] = evs
    return evs


def clear_buffers() -> None:
    """Release cached double-buffered workspaces (useful for unit-test cleanup)."""
    _WS_CACHE.clear()
    _stats["extra_ws_bytes"] = 0


def _prepare_slab(
    self,
    M,
    chunk,
    kv_c_and_k_pe_cache,
    prefill_metadata,
    chunked_context,
    workspace,
    k_scale,
    dcp_world_size: int,
    use_fp8_prefill: bool,
    kv_b_proj_input_dtype,
    hoisted_kvb,
    run_kvb: bool,
):
    """Run cp_gather + dcp kv_gather + reorg_kvcache (+ optionally kv_b_proj) on current stream."""
    assert chunk.padded_local_seq_lens is not None
    assert chunk.local_context_lens_allranks is not None
    assert chunk.padded_local_cu_seq_lens is not None
    assert chunk.padded_local_token_to_seq is not None
    assert chunk.local_starts is not None

    toks = chunk.num_local_context_tokens
    padded_local_cu_seq_lens = chunk.padded_local_cu_seq_lens
    block_table = prefill_metadata.block_table[chunk.request_slice]
    if self.kv_cache_dtype == "fp8_ds_mla":
        M.ops.cp_gather_and_upconvert_fp8_kv_cache(
            src_cache=kv_c_and_k_pe_cache,
            dst=workspace[:toks],
            block_table=block_table,
            workspace_starts=padded_local_cu_seq_lens,
            batch_size=chunk.num_requests,
            seq_starts=chunk.starts,
        )
    elif M.is_quantized_kv_cache(self.kv_cache_dtype):
        assert k_scale is not None
        M.ops.gather_and_maybe_dequant_cache(
            src_cache=kv_c_and_k_pe_cache,
            dst=workspace,
            block_table=block_table,
            cu_seq_lens=padded_local_cu_seq_lens,
            token_to_seq=chunk.padded_local_token_to_seq,
            num_tokens=toks,
            kv_cache_dtype=self.kv_cache_dtype,
            scale=k_scale,
            seq_starts=chunk.starts,
        )
    else:
        M.ops.cp_gather_cache(
            src_cache=kv_c_and_k_pe_cache,
            dst=workspace[:toks],
            block_table=block_table,
            cu_seq_lens=padded_local_cu_seq_lens,
            batch_size=chunk.num_requests,
            seq_starts=chunk.starts,
        )

    allgather_offset = workspace.shape[0] // (dcp_world_size + 1)
    assert allgather_offset * (dcp_world_size + 1) == workspace.shape[0]
    assert toks <= allgather_offset
    local_gathered_kvcache = workspace[:toks]
    cur_allgather_workspace = workspace[allgather_offset : allgather_offset * (1 + dcp_world_size)]
    assert toks * dcp_world_size <= cur_allgather_workspace.shape[0]
    cur_allgather_kvcache = cur_allgather_workspace[: toks * dcp_world_size]

    chunked_context.dcp_manager.kv_gather(cur_allgather_kvcache, local_gathered_kvcache)
    assert cur_allgather_kvcache.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim
    allgatered_kv_c_normed, allgatered_k_pe = cur_allgather_kvcache.unsqueeze(1).split(
        [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )

    kv_c_normed, k_pe = M.reorg_kvcache(
        allgatered_kv_c_normed,
        allgatered_k_pe,
        padded_local_chunk_seq_lens_lst=chunk.padded_local_seq_lens,
        local_context_lens_allranks=chunk.local_context_lens_allranks,
        local_starts=chunk.local_starts,
        sum_seq_len=chunk.num_context_tokens,
        max_seq_len=chunk.max_seq_len,
        toks=toks,
    )

    if not run_kvb:
        return kv_c_normed, k_pe, False

    kv_nope = _run_kv_b_proj(self, M, kv_c_normed, use_fp8_prefill, kv_b_proj_input_dtype, hoisted_kvb)
    del kv_c_normed
    return kv_nope, k_pe, True


def _run_kv_b_proj(self, M, kv_c_normed, use_fp8_prefill: bool, kv_b_proj_input_dtype, hoisted_kvb):
    if hoisted_kvb is not None and not use_fp8_prefill:
        return M.torch.nn.functional.linear(kv_c_normed.to(hoisted_kvb.dtype), hoisted_kvb).view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
    if kv_b_proj_input_dtype is not None:
        kv_c_normed = kv_c_normed.to(kv_b_proj_input_dtype)
    return self.kv_b_proj(kv_c_normed)[0].view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)


def _compute_slab_attn(
    self,
    M,
    chunk,
    q,
    kv_nope,
    k_pe,
    prefill_metadata,
    use_fp8_prefill: bool,
    fused_mla_kv_concat_fn,
):
    if os.environ.get("K3_MLA_PREFILL", "").strip().lower() == "k3":
        from . import mla_prefill
        if (
            mla_prefill.enabled()
            and not use_fp8_prefill
            and self.qk_nope_head_dim == mla_prefill.D_NOPE
            and self.qk_rope_head_dim == mla_prefill.D_ROPE
            and self.v_head_dim == mla_prefill.D_V
            and q.is_cuda
            and q.dtype in (M.torch.bfloat16, M.torch.float16)
        ):
            _stats["split_kv_slabs"] += 1
            packed = (
                int(chunk.cu_seq_lens.shape[0]) == 2
                and kv_nope.shape[0] == chunk.num_context_tokens == chunk.max_seq_len
            )
            return mla_prefill.k3_mla_prefill_split_kv(
                q=q[chunk.token_slice],
                kv_nope=kv_nope,
                k_pe=k_pe,
                cu_seqlens_q=chunk.query_start_loc,
                cu_seqlens_k=chunk.cu_seq_lens,
                max_seqlen_q=chunk.max_query_len,
                max_seqlen_k=chunk.max_seq_len,
                softmax_scale=self.scale,
                causal=False,
                return_softmax_lse=True,
                trusted_packed=packed,
            )

    if fused_mla_kv_concat_fn is not None:
        k, v = fused_mla_kv_concat_fn(kv_nope, k_pe, use_fp8_prefill)
    else:
        if use_fp8_prefill:
            kv_nope = kv_nope.to(prefill_metadata.q_data_type)
            k_pe = k_pe.to(prefill_metadata.q_data_type)
        k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = self._concat_k_nope_k_pe(k_nope, k_pe)

    return prefill_metadata.prefill_backend.run_prefill_context_chunk(chunk=chunk, q=q[chunk.token_slice], k=k, v=v)


def pipelined_context_parallel_compute_prefill_context(
    self,
    q,
    kv_c_and_k_pe_cache,
    attn_metadata,
    k_scale,
    dcp_world_size,
    fused_mla_kv_concat_fn=None,
    *,
    M_override=None,
):
    """2-stream double-buffered DCP context slab loop (bit-exact twin of mem1m.py)."""
    M = M_override if M_override is not None else (_M if _M is not None else mem1m._M)
    assert attn_metadata.prefill is not None
    prefill_metadata = attn_metadata.prefill
    assert prefill_metadata.prefill_backend is not None
    chunked_context = prefill_metadata.chunked_context
    assert chunked_context is not None

    chunks = chunked_context.chunks
    n = len(chunks)
    _stats["calls"] += 1
    _stats["slabs"] += n

    if n <= 1 or (not q.is_cuda) or torch.cuda.is_current_stream_capturing():
        _stats["serial_fallbacks"] += 1
        if M_override is not None:
            prev_m = mem1m._M
            mem1m._M = M_override
            try:
                return mem1m.lean_context_parallel_compute_prefill_context(
                    self, q, kv_c_and_k_pe_cache, attn_metadata, k_scale, dcp_world_size, fused_mla_kv_concat_fn
                )
            finally:
                mem1m._M = prev_m
        return mem1m.lean_context_parallel_compute_prefill_context(
            self, q, kv_c_and_k_pe_cache, attn_metadata, k_scale, dcp_world_size, fused_mla_kv_concat_fn
        )

    _stats["pipelined_calls"] += 1
    use_fp8_prefill = prefill_metadata.q_data_type == M.current_platform.fp8_dtype()
    kv_b_proj_input_dtype = M._get_kv_b_proj_input_dtype(self.kv_b_proj, use_fp8_prefill)
    hoisted_kvb = mem1m._hoisted_kvb_bf16(self.kv_b_proj, q.dtype) if (not use_fp8_prefill) else None
    run_kvb_on_prep = overlap_kvb_enabled()

    ws0 = chunked_context.workspace
    ws1 = _get_second_workspace(ws0)
    workspaces = (ws0, ws1)

    main_stream = torch.cuda.current_stream(q.device)
    prep_stream = _get_prep_stream(q.device)
    start_ev, prep_done, attn_done = _get_events(q.device)

    # Ensure prep_stream sees kv_c_and_k_pe_cache & hoisted_kvb produced on main_stream
    start_ev.record(main_stream)
    prep_stream.wait_event(start_ev)
    if hoisted_kvb is not None:
        hoisted_kvb.record_stream(prep_stream)

    prepared: list[tuple | None] = [None, None]
    output = None
    output_lse = None

    # Prime slab 0 on prep_stream (slot 0)
    with torch.cuda.stream(prep_stream):
        prepared[0] = _prepare_slab(
            self, M, chunks[0], kv_c_and_k_pe_cache, prefill_metadata, chunked_context,
            workspaces[0], k_scale, dcp_world_size, use_fp8_prefill, kv_b_proj_input_dtype,
            hoisted_kvb, run_kvb=run_kvb_on_prep,
        )
        prep_done[0].record(prep_stream)

    for i in range(n):
        slot = i & 1
        nxt = i + 1
        if nxt < n:
            nxt_slot = nxt & 1
            with torch.cuda.stream(prep_stream):
                if nxt >= 2:
                    # Wait until main_stream finished slab (nxt - 2) using nxt_slot -> bounds peak memory to 2 slabs!
                    prep_stream.wait_event(attn_done[nxt_slot])
                prepared[nxt_slot] = _prepare_slab(
                    self, M, chunks[nxt], kv_c_and_k_pe_cache, prefill_metadata, chunked_context,
                    workspaces[nxt_slot], k_scale, dcp_world_size, use_fp8_prefill, kv_b_proj_input_dtype,
                    hoisted_kvb, run_kvb=run_kvb_on_prep,
                )
                prep_done[nxt_slot].record(prep_stream)

        # Wait on main_stream for slab i's prep to finish, then run attention + merge in exact serial order
        main_stream.wait_event(prep_done[slot])
        first_tensor, k_pe, kvb_done = prepared[slot]
        prepared[slot] = None
        first_tensor.record_stream(main_stream)
        k_pe.record_stream(main_stream)

        if kvb_done:
            kv_nope = first_tensor
        else:
            kv_nope = _run_kv_b_proj(self, M, first_tensor, use_fp8_prefill, kv_b_proj_input_dtype, hoisted_kvb)
            del first_tensor

        attn_output, attn_softmax_lse = _compute_slab_attn(
            self, M, chunks[i], q, kv_nope, k_pe, prefill_metadata, use_fp8_prefill, fused_mla_kv_concat_fn
        )
        attn_done[slot].record(main_stream)

        if output is None:
            output, output_lse = M.init_mla_context_partial(
                chunked_context, attn_output, attn_softmax_lse, num_tokens=q.shape[0]
            )
        M.accumulate_mla_context_chunk(chunks[i], attn_output, attn_softmax_lse, output, output_lse)
        del kv_nope, k_pe, attn_output, attn_softmax_lse

    # Guarantee prep_stream has no dangling work past this layer call
    main_stream.wait_stream(prep_stream)
    del hoisted_kvb
    return output, output_lse


def install() -> bool:
    """Install 2-stream 1M slab pipelining when K3_MEM1M_PIPE=1 (works atop mem1m.install() or standalone)."""
    global _installed, _orig_context, _M
    if not enabled():
        return False
    if _installed:
        return True
    # Ensure mem1m._M is initialized (and mem1m's slab cap / trim hooks if K3_MEM1M=1)
    if mem1m.mode():
        mem1m.install()
    import vllm.model_executor.layers.attention.mla_attention as M
    mem1m._check_image(M)
    _M = M
    if mem1m._M is None:
        mem1m._M = M
    _orig_context = M.MLACommonBaseImpl._context_parallel_compute_prefill_context
    M.MLACommonBaseImpl._context_parallel_compute_prefill_context = pipelined_context_parallel_compute_prefill_context
    _installed = True
    log.info(
        "[k3-mem1m-pipe] installed (%s=1, overlap_kvb=%s): double-buffered 2-stream DCP context slab pipelining",
        ENV, overlap_kvb_enabled(),
    )
    return True


def uninstall() -> None:
    global _installed, _orig_context, _M
    if not _installed:
        return
    _M.MLACommonBaseImpl._context_parallel_compute_prefill_context = _orig_context
    _orig_context = None
    _M = None
    _installed = False
    clear_buffers()
