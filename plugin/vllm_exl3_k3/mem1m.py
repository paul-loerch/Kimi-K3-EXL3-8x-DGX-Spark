# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in memory fix for long cached contexts under DCP (K3_MEM1M=1; default off = nothing is imported, rebound or changed).

Identical to k3-serve-fuse2's mem1m.py when K3_MLA_PREFILL is off; when K3_MLA_PREFILL=k3 is ALSO set
(opt-in), `_slab_partial` calls `mla_prefill.k3_mla_prefill_split_kv` directly on `(q, kv_nope, k_pe)`,
skipping `fused_mla_kv_concat` and `F.pad(v)` completely (-170 MiB peak per slab, zero V-pad FLOPs).
"""
from __future__ import annotations

import hashlib
import logging
import os

log = logging.getLogger("vllm.k3.mem1m")

ENV = "K3_MEM1M"
ENV_ROWS = "K3_MEM1M_CTX_ROWS"
ENV_TRIM = "K3_MEM1M_TRIM_GIB"
GiB = 2 ** 30

MLA_ATTENTION_SHA = "af3300b09fda788591861cff8f59ef2d41b02f17164763647d75f33330406f0d"

_installed = False
_orig = {}
_M = None
_stats = {"calls": 0, "slabs": 0, "max_slabs": 0, "trims": 0, "trim_bytes": 0, "trim_ms": 0.0, "split_kv_slabs": 0}


def mode() -> bool:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off"):
        return False
    if v in ("1", "on"):
        return True
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are '1' (lean context slabs) or unset / '0'")


def ctx_rows() -> int:
    raw = os.environ.get(ENV_ROWS, "").strip()
    if raw == "":
        return 0
    try:
        n = int(raw)
    except ValueError:
        n = -1
    if n < 0:
        raise RuntimeError(f"{ENV_ROWS}={raw!r}: expected a non-negative integer (context tokens per slab, 0 = stock)")
    return n


def trim_gib() -> float:
    raw = os.environ.get(ENV_TRIM, "").strip()
    if raw == "":
        return 0.0
    try:
        x = float(raw)
    except ValueError:
        x = -1.0
    if not (x >= 0.0) or x == float("inf"):
        raise RuntimeError(f"{ENV_TRIM}={raw!r}: expected a non-negative number of GiB (0 = never trim)")
    return x


def capped_rows(stock_rows: int, aligned_want: int) -> int:
    assert stock_rows > 0 and aligned_want > 0
    return min(stock_rows, aligned_want)


def slab_bytes(rows: int, local_heads: int = 12, qk_nope: int = 128, rope: int = 64, v_dim: int = 128, latent: int = 512,
               itemsize: int = 2) -> dict:
    lat = rows * (latent + rope) * itemsize
    xh = rows * latent * itemsize
    kv_nope = rows * local_heads * (qk_nope + v_dim) * itemsize
    k = rows * local_heads * (qk_nope + rope) * itemsize
    return {"latent": lat, "xh": xh, "kv_nope": kv_nope, "linear_tmp": kv_nope, "k": k,
            "held": lat + kv_nope + k,
            "peak_one": lat + xh + 2 * kv_nope,
            "peak_stock_two": (kv_nope + k) + lat + xh + 2 * kv_nope}


def should_trim(reserved: int, allocated: int, threshold_bytes: int, capturing: bool) -> bool:
    if threshold_bytes <= 0 or capturing:
        return False
    return reserved - allocated >= threshold_bytes


def _hoisted_kvb_bf16(kv_b_proj, target_dtype):
    """B43 (K3_PREFILL_HOIST_KVB=1): reconstruct EXL3 kv_b_proj ONCE per layer (3 MiB transient, 0 B persistent)."""
    if os.environ.get("K3_PREFILL_HOIST_KVB", "0").strip() != "1":
        return None
    segs = getattr(kv_b_proj, "_k3_segs", None)
    if segs is None or len(segs) != 1 or segs[0].kind != "exl3" or segs[0].mat.handle is None:
        return None
    # LinearEXL3.get_weight_tensor() returns [in_f, out_f] = [512, 3072] fp16 -> transpose to [3072, 512] target_dtype!
    return segs[0].mat.handle.get_weight_tensor().T.to(target_dtype).contiguous()


def _slab_partial(self, M, chunk, q, kv_c_and_k_pe_cache, prefill_metadata, chunked_context, workspace, k_scale, dcp_world_size,
                  use_fp8_prefill, kv_b_proj_input_dtype, fused_mla_kv_concat_fn, hoisted_kvb=None, prof_ev=None):
    """One context slab: mla_attention.py:3111-3207 verbatim (plus opt-in K3_MLA_PREFILL=k3 zero-concat split-KV path)."""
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
            src_cache=kv_c_and_k_pe_cache, dst=workspace[:toks], block_table=block_table, workspace_starts=padded_local_cu_seq_lens,
            batch_size=chunk.num_requests, seq_starts=chunk.starts)
    elif M.is_quantized_kv_cache(self.kv_cache_dtype):
        assert k_scale is not None
        M.ops.gather_and_maybe_dequant_cache(
            src_cache=kv_c_and_k_pe_cache, dst=workspace, block_table=block_table, cu_seq_lens=padded_local_cu_seq_lens,
            token_to_seq=chunk.padded_local_token_to_seq, num_tokens=toks, kv_cache_dtype=self.kv_cache_dtype, scale=k_scale,
            seq_starts=chunk.starts)
    else:
        M.ops.cp_gather_cache(
            src_cache=kv_c_and_k_pe_cache, dst=workspace[:toks], block_table=block_table, cu_seq_lens=padded_local_cu_seq_lens,
            batch_size=chunk.num_requests, seq_starts=chunk.starts)
    allgather_offset = workspace.shape[0] // (dcp_world_size + 1)
    assert allgather_offset * (dcp_world_size + 1) == workspace.shape[0]
    assert toks <= allgather_offset
    local_gathered_kvcache = workspace[:toks]
    cur_allgather_workspace = workspace[allgather_offset: allgather_offset * (1 + dcp_world_size)]
    assert toks * dcp_world_size <= cur_allgather_workspace.shape[0]
    cur_allgather_kvcache = cur_allgather_workspace[: toks * dcp_world_size]
    if prof_ev is not None:
        e_cp = M.torch.cuda.Event(enable_timing=True); e_cp.record(); prof_ev.append(("cp", e_cp))
    chunked_context.dcp_manager.kv_gather(cur_allgather_kvcache, local_gathered_kvcache)
    if prof_ev is not None:
        e_ag = M.torch.cuda.Event(enable_timing=True); e_ag.record(); prof_ev.append(("ag", e_ag))
    assert cur_allgather_kvcache.shape[-1] == self.kv_lora_rank + self.qk_rope_head_dim
    allgatered_kv_c_normed, allgatered_k_pe = cur_allgather_kvcache.unsqueeze(1).split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

    kv_c_normed, k_pe = M.reorg_kvcache(
        allgatered_kv_c_normed, allgatered_k_pe, padded_local_chunk_seq_lens_lst=chunk.padded_local_seq_lens,
        local_context_lens_allranks=chunk.local_context_lens_allranks, local_starts=chunk.local_starts,
        sum_seq_len=chunk.num_context_tokens, max_seq_len=chunk.max_seq_len, toks=toks)
    if prof_ev is not None:
        e_reorg = M.torch.cuda.Event(enable_timing=True); e_reorg.record(); prof_ev.append(("reorg", e_reorg))
    if hoisted_kvb is not None and not use_fp8_prefill:
        kv_nope = M.torch.nn.functional.linear(kv_c_normed.to(hoisted_kvb.dtype), hoisted_kvb).view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
    else:
        if kv_b_proj_input_dtype is not None:
            kv_c_normed = kv_c_normed.to(kv_b_proj_input_dtype)
        kv_nope = self.kv_b_proj(kv_c_normed)[0].view(-1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
    if prof_ev is not None:
        e_kvb = M.torch.cuda.Event(enable_timing=True); e_kvb.record(); prof_ev.append(("kvb", e_kvb))
    del kv_c_normed

    # Opt-in K3_MLA_PREFILL=k3: consume (kv_nope, k_pe) directly, skipping K-concat and V-pad completely.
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


def lean_context_parallel_compute_prefill_context(self, q, kv_c_and_k_pe_cache, attn_metadata, k_scale, dcp_world_size,
                                                  fused_mla_kv_concat_fn=None):
    M = _M
    assert attn_metadata.prefill is not None
    prefill_metadata = attn_metadata.prefill
    assert prefill_metadata.prefill_backend is not None
    chunked_context = prefill_metadata.chunked_context
    assert chunked_context is not None

    use_fp8_prefill = prefill_metadata.q_data_type == M.current_platform.fp8_dtype()
    kv_b_proj_input_dtype = M._get_kv_b_proj_input_dtype(self.kv_b_proj, use_fp8_prefill)
    output = None
    output_lse = None
    workspace = chunked_context.workspace
    n = len(chunked_context.chunks)
    _stats["calls"] += 1
    _stats["slabs"] += n
    if n > _stats["max_slabs"]:
        _stats["max_slabs"] = n
    if _stats["calls"] == 1:
        log.info("[k3-mem1m] first lean context call: slabs=%d workspace_rows=%d (slab <= %d context tokens) dcp=%d q=%s",
                 n, workspace.shape[0], workspace.shape[0] // (dcp_world_size + 1) * dcp_world_size, dcp_world_size, tuple(q.shape))

    hoisted_kvb = _hoisted_kvb_bf16(self.kv_b_proj, q.dtype) if (n >= 2 and not use_fp8_prefill) else None
    do_prof = (os.environ.get("K3_PREFILL_PROF", "0").strip() == "1" and n >= 16 and _stats["calls"] % 24 == 1)
    prof_rows = []
    for chunk in chunked_context.chunks:
        ev = [] if do_prof else None
        if do_prof:
            e0 = M.torch.cuda.Event(enable_timing=True); e0.record(); ev.append(("s0", e0))
        attn_output, attn_softmax_lse = _slab_partial(
            self, M, chunk, q, kv_c_and_k_pe_cache, prefill_metadata, chunked_context, workspace, k_scale, dcp_world_size,
            use_fp8_prefill, kv_b_proj_input_dtype, fused_mla_kv_concat_fn, hoisted_kvb=hoisted_kvb, prof_ev=ev)
        if do_prof:
            ea = M.torch.cuda.Event(enable_timing=True); ea.record(); ev.append(("attn", ea))
        if output is None:
            if len(chunked_context.chunks) == 1 and not chunked_context.empty_token_slices:
                del hoisted_kvb
                return attn_output, attn_softmax_lse
            output, output_lse = M.init_mla_context_partial(chunked_context, attn_output, attn_softmax_lse, num_tokens=q.shape[0])
        M.accumulate_mla_context_chunk(chunk, attn_output, attn_softmax_lse, output, output_lse)
        if do_prof:
            em = M.torch.cuda.Event(enable_timing=True); em.record(); ev.append(("merge", em))
            prof_rows.append(ev)
        del attn_output, attn_softmax_lse
    del hoisted_kvb
    if do_prof and prof_rows:
        M.torch.cuda.synchronize()
        acc = {"cp": 0.0, "ag": 0.0, "reorg": 0.0, "kvb": 0.0, "attn": 0.0, "merge": 0.0}
        for ev in prof_rows:
            for (k0, e0), (k1, e1) in zip(ev, ev[1:]):
                if k1 in acc:
                    acc[k1] += e0.elapsed_time(e1)
        tot = sum(acc.values())
        log.info("[k3-mem1m-prof] call=%d slabs=%d tot=%.1fms (x24L=%.2fs): cp=%.1f ag=%.1f reorg=%.1f kvb=%.1f attn=%.1f merge=%.1f (hoist=%s)",
                 _stats["calls"], n, tot, tot * 24 / 1000.0,
                 acc["cp"], acc["ag"], acc["reorg"], acc["kvb"], acc["attn"], acc["merge"],
                 os.environ.get("K3_PREFILL_HOIST_KVB", "0"))
    return output, output_lse


def _make_capped_size(orig, align, want_rows):
    def determine_chunked_prefill_workspace_size(vllm_config):
        stock = orig(vllm_config)
        rows = capped_rows(stock, align(vllm_config, want_rows))
        if rows != stock:
            log.info("[k3-mem1m] context slab capped: %d -> %d rows (%s=%d)", stock, rows, ENV_ROWS, want_rows)
        return rows
    return determine_chunked_prefill_workspace_size


def maybe_trim(threshold_bytes: int, torch_mod=None) -> bool:
    import time
    torch = torch_mod
    if torch is None:
        import torch
    if not torch.cuda.is_available():
        return False
    reserved, allocated = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
    if not should_trim(reserved, allocated, threshold_bytes, torch.cuda.is_current_stream_capturing()):
        return False
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    ms = (time.perf_counter() - t0) * 1e3
    freed = reserved - torch.cuda.memory_reserved()
    _stats["trims"] += 1
    _stats["trim_bytes"] += freed
    _stats["trim_ms"] += ms
    if _stats["trims"] <= 3 or _stats["trims"] % 100 == 0:
        log.info("[k3-mem1m] trim #%d: reserved %.2f -> %.2f GiB (allocated %.2f), %.1f ms (total %.0f ms)", _stats["trims"],
                 reserved / GiB, (reserved - freed) / GiB, allocated / GiB, ms, _stats["trim_ms"])
    return True


def _make_trimming_execute_model(orig, threshold_bytes):
    def execute_model(self, scheduler_output):
        out = orig(self, scheduler_output)
        try:
            maybe_trim(threshold_bytes)
        except Exception:  # noqa: BLE001
            log.exception("[k3-mem1m] trim failed; continuing without")
        return out
    return execute_model


def _check_image(M) -> None:
    got = hashlib.sha256(open(M.__file__, "rb").read()).hexdigest()
    if got != MLA_ATTENTION_SHA and os.environ.get("K3_ALLOW_OTHER_IMAGE") != "1":
        raise RuntimeError(f"{ENV}=1: {M.__file__} sha256 {got[:12]}.. differs from the pinned {MLA_ATTENTION_SHA[:12]}..; the lean context loop is "
                           "a twin of that exact file. Unset the flag or set K3_ALLOW_OTHER_IMAGE=1 (at your own risk).")


def install() -> bool:
    global _installed, _M
    on, rows, trim = mode(), ctx_rows(), trim_gib()
    if not on:
        return False
    if _installed:
        return True
    import vllm.model_executor.layers.attention.mla_attention as M
    _check_image(M)
    _M = M
    _orig["context"] = M.MLACommonBaseImpl._context_parallel_compute_prefill_context
    M.MLACommonBaseImpl._context_parallel_compute_prefill_context = lean_context_parallel_compute_prefill_context
    if rows > 0:
        builder = M.MLACommonMetadataBuilder
        _orig["size"] = builder.determine_chunked_prefill_workspace_size
        builder.determine_chunked_prefill_workspace_size = staticmethod(
            _make_capped_size(_orig["size"], M.align_mla_chunked_context_workspace_size, rows))
    if trim > 0:
        from vllm.v1.worker.gpu_worker import Worker
        _orig["execute_model"] = Worker.execute_model
        Worker.execute_model = _make_trimming_execute_model(_orig["execute_model"], int(trim * GiB))
    _installed = True
    log.info("[k3-mem1m] installed (%s=1): lean DCP context slab loop; slab cap %s; allocator trim %s", ENV,
             f"{rows} rows ({ENV_ROWS})" if rows > 0 else "off (stock slab size)",
             f">= {trim:g} GiB cached ({ENV_TRIM})" if trim > 0 else "off")
    return True


def uninstall() -> None:
    global _installed, _M
    if not _installed:
        return
    M = _M
    M.MLACommonBaseImpl._context_parallel_compute_prefill_context = _orig.pop("context")
    if "size" in _orig:
        M.MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size = staticmethod(_orig.pop("size"))
    if "execute_model" in _orig:
        from vllm.v1.worker.gpu_worker import Worker
        Worker.execute_model = _orig.pop("execute_model")
    _installed, _M = False, None
