# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scheduler-side patch for the 1M-token growing-session use case: keep the state at the END OF A RESPONSE reusable ("tail snapshot").

Stock behaviour (measured on the real scheduler, tests/sim_cache): with `--prefix-cache-retention-interval N` the KDA (Mamba, align mode) groups
keep a state snapshot per N tokens plus the prompt's replay boundary (`num_prompt_tokens - 1`, floor-aligned to the 768-token hash block); the MLA
group registers a partial entry for the prompt tail only. States produced while DECODING are never registered, so the next turn of a chat
recomputes `previous response + new user tokens (+ <768 slack)` although the engine just computed exactly that state. For a 2,000-token answer
that is 3x the work of a 1,024-token user turn; for a 20,000-token reasoning trace it is 20x.

This patch registers, per request, the LAST COMPLETED 768-token boundary of the decode phase in both kinds of group:
  * KDA groups: the finished state block (full-block hash of the boundary block, which the stock policy would have dropped); the previous decode
    snapshot of the same request is un-registered again (rolling: a 30k-token trace does not flood the cache), and at most K3_TAIL_KEEP (default 4)
    decode snapshots are kept alive across requests (the oldest are un-registered; they are superseded by the next turn's chain anyway).
  * MLA group: a partial hash entry on the block holding the tail (stock does that for the prompt tail only), so a hybrid hit may land there.

Second change (K3_GRID_STOPS=0 disables): KDA state exists only at chunk ends, and stock vLLM neither aligns chunk ends to the retention grid nor
re-aligns after a prefix hit, so `--prefix-cache-retention-interval N` retains only chunk ends that happen to fall on the N grid (measured: with
--max-num-batched-tokens 8192 and N=49152 NOTHING is retained, and after any hit at an arbitrary position the grid is lost for the rest of the prefill).
`_mamba_block_aligned_split` is wrapped so that a chunk is cut at the next multiple of N (N is a multiple of the 6144 scheduler block, hence of 768):
at most one extra short chunk per N tokens, and the grid snapshots are independent of the batch size and of the start offset.

Acts only in the engine-core process, only for Mamba "align" managers, only after the prompt, only when a retention interval is configured
(None = dense = everything is kept anyway). K3_TAIL_SNAPSHOT=0 disables it.

Correctness argument (validate on hardware, NOTES test T-cache): in align mode the running state of a request lives in the block of the latest
position; when a 768-token boundary is crossed the runner copies the state into the next block and the previous block keeps the exact boundary
state until it is reused. A block that is no longer the running block is a valid snapshot of the prefix it is keyed with; stock vLLM relies on this
for prompt-phase blocks and for dense retention. The patch keys only blocks that `cache_blocks` reports as completed (the same rule the base
class applies); `cached_blocks_this_step` defers sibling hits to the next step. A partial MLA entry covers the first `tail - block_start` tokens
of its block; the producer only appends behind them, a consumer copy-on-writes (stock partial-hit path).
"""
from __future__ import annotations

import logging
import os
from collections import deque

log = logging.getLogger("vllm.k3")
_installed = False


class _Tails:
    """Decode-phase snapshots registered by the patch in one MambaManager: per request (rolling) and globally bounded."""

    def __init__(self, keep: int):
        self.keep = keep
        self.by_req: dict = {}
        self.order: deque = deque()

    def put(self, mgr, rid, blk, bhash, tail, stock_keep):
        prev = self.by_req.pop(rid, None)
        if prev is not None:
            self.order.remove(prev)
            self._drop(mgr, prev)
        ent = (rid, blk, bhash, tail, stock_keep)
        self.by_req[rid] = ent
        self.order.append(ent)
        while len(self.order) > self.keep:
            old = self.order.popleft()
            if self.by_req.get(old[0]) is old:
                del self.by_req[old[0]]
            self._drop(mgr, old)

    @staticmethod
    def _drop(mgr, ent):
        _, blk, bhash, _, stock_keep = ent
        if os.environ.get("K3_TAIL_DEBUG"):
            print(f"[tail] drop rid={_} gid={mgr.kv_cache_group_id} block={blk.block_id} tail={ent[3]} stock_keep={stock_keep} "
                  f"same={blk.block_hash == bhash} ref={blk.ref_cnt} extra_keys={len(mgr.block_pool.cached_block_hashes_by_block.get(blk.block_id, ()))} "
                  f"prim_tokens={blk.block_hash_num_tokens}", flush=True)
        if not stock_keep and blk.block_hash == bhash:          # still our registration (the block was not recycled meanwhile)
            pool = mgr.block_pool
            pool._maybe_evict_cached_block(blk)
            if blk.ref_cnt == 0 and blk.pool in (None, pool):
                # a free block without a hash is reused FIRST (stock free_blocks prepends them); without this the dead slot would sit in the
                # LRU queue and make the allocator cycle through the useful older snapshots sooner
                pool.free_block_queue.remove(blk)
                pool.free_block_queue.prepend_n([blk])

    def forget(self, rid):
        self.by_req.pop(rid, None)    # the snapshot stays registered (that is the point) and stays in `order` for the global bound


def _install_scheduler_chunk_hooks() -> None:
    """Install K3_GRID_STOPS and B46 context-adaptive thermal chunk guard (K3_PREFILL_ADAPTIVE_CTX)."""
    grid_stops = os.environ.get("K3_GRID_STOPS", "1") != "0"
    adaptive_ctx = int(os.environ.get("K3_PREFILL_ADAPTIVE_CTX", "0") or "0")
    adaptive_chunk = int(os.environ.get("K3_PREFILL_ADAPTIVE_CHUNK", "4096") or "4096")
    if not grid_stops and adaptive_ctx <= 0:
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler, "_k3_split_hooked", False):
        return
    orig_split = Scheduler._mamba_block_aligned_split

    def split(self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        if adaptive_ctx > 0 and start >= adaptive_ctx and num_new_tokens > adaptive_chunk:
            num_new_tokens = adaptive_chunk
        n = orig_split(self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        if not grid_stops or n <= 0:
            return n
        grid = self.cache_config.prefix_cache_retention_interval
        if not grid:
            return n
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        nxt = (start // grid + 1) * grid                         # first grid position strictly after the chunk start
        if start < prefill_end and nxt < start + n and nxt < prefill_end:
            return nxt - start
        return n

    Scheduler._mamba_block_aligned_split = split
    Scheduler._k3_split_hooked = True
    if adaptive_ctx > 0:
        log.info(
            "[k3-sched] context-adaptive thermal prefill chunk guard installed: ctx >= %d -> cap chunk to %d (grid_stops=%s)",
            adaptive_ctx, adaptive_chunk, grid_stops,
        )


def install() -> bool:
    """Idempotent. Returns True when the patch is active."""
    global _installed
    if _installed:
        return True
    _install_scheduler_chunk_hooks()
    if os.environ.get("K3_TAIL_SNAPSHOT", "1") == "0":
        log.info("K3_TAIL_SNAPSHOT=0: decode-phase tail snapshots disabled")
        _installed = True
        return False
    keep = int(os.environ.get("K3_TAIL_KEEP", "4"))
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    orig_cache = MambaManager.cache_blocks
    orig_init = MambaManager.__init__
    orig_free = MambaManager.pop_blocks_for_free

    def m_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._k3_tails = _Tails(keep)

    def m_cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        if (retention_interval is None or self.mamba_cache_mode != "align" or not self.enable_caching
                or num_tokens <= request.num_prompt_tokens):
            return orig_cache(self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        align = self.cache_hit_alignment_tokens
        tail = num_tokens // align * align                       # last completed hash boundary
        if tail <= request.num_prompt_tokens or tail % self.block_size:
            return orig_cache(self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        orig_cache(self, request, num_tokens, retention_interval, replay_boundaries=(*replay_boundaries, tail))
        idx = tail // self.block_size - 1
        blocks = self.req_to_blocks.get(request.request_id)
        if blocks is None or idx >= len(blocks):
            return None
        blk = blocks[idx]
        if blk.is_null or blk.block_hash is None or blk.block_hash_num_tokens != tail:
            return None
        cur = self._k3_tails.by_req.get(request.request_id)
        if cur is not None and cur[1] is blk:
            return None                                           # already registered in an earlier call
        stock = self.reachable_block_mask(idx, idx + 1, align, self.kv_cache_spec, self.use_eagle, retention_interval=retention_interval,
                                          reachable_boundaries=replay_boundaries, dcp_world_size=self.dcp_world_size)
        self._k3_tails.put(self, request.request_id, blk, blk.block_hash, tail, stock is None or bool(stock[0]))
        return None

    def m_free(self, request_id):
        t = getattr(self, "_k3_tails", None)
        if t is not None:
            t.forget(request_id)
        return orig_free(self, request_id)

    orig_fa_cache = FullAttentionManager.cache_blocks
    orig_fa_init = FullAttentionManager.__init__

    def fa_init(self, kv_cache_spec, *a, **kw):
        orig_fa_init(self, kv_cache_spec, *a, **kw)
        self._k3_tail = isinstance(kv_cache_spec, MLAAttentionSpec)

    def fa_cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        orig_fa_cache(self, request, num_tokens, retention_interval, replay_boundaries=replay_boundaries)
        hb = self.block_pool.hash_block_size
        if (retention_interval is None or not getattr(self, "_k3_tail", False) or self.block_size == hb or not self.enable_caching
                or num_tokens <= request.num_prompt_tokens):
            return
        tail = num_tokens // hb * hb
        if tail <= request.num_prompt_tokens or tail % self.block_size == 0:
            return                                                # on a block boundary the full-block hash already covers it
        blocks = self.req_to_blocks.get(request.request_id)
        idx = tail // self.block_size
        if blocks is None or idx >= len(blocks) or blocks[idx].is_null:
            return
        # cache_partial_block replaces the previous partial entry of the same block, so the tail rolls by itself
        self.block_pool.cache_partial_block(request=request, block=blocks[idx], num_tokens=tail, kv_cache_group_id=self.kv_cache_group_id,
                                            block_size=self.block_size)

    MambaManager.__init__ = m_init
    MambaManager.cache_blocks = m_cache_blocks
    MambaManager.pop_blocks_for_free = m_free
    FullAttentionManager.__init__ = fa_init
    FullAttentionManager.cache_blocks = fa_cache_blocks
    _installed = True
    log.info("decode-phase tail snapshots enabled (KDA: rolling per request, max %d kept; MLA: partial entry on the tail block)", keep)
    return True
