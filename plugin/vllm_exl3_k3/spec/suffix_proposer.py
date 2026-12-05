# SPDX-License-Identifier: AGPL-3.0-or-later
"""B45: Zero-sync GPU Session-Ring + Repo-Corpus Suffix Proposer (opt-in K3_SPEC_SUFFIX=1).

Upgrades in B45:
  * Media-pad hygiene: token 163605 (`<|media_pad|>`, configurable via K3_MEDIA_PAD_TOKEN_ID) is
    treated identically to sentinel `-1` during ring ingestion, static corpus indexing, query
    hashing, backward verification, and draft emission — preventing multimodal placeholder runs
    from ever polluting the Session-Ring hash table or causing bogus copy-match overrides.

Wraps vLLM V2's `NgramGPUSpeculator.propose` with a bounded-probe O(1) GPU 4-way hash index over:
  1. Persistent cross-turn Session Ring (`RING_CAP = 262_144` int32 tokens = 1 MiB, `HT_BUCKETS = 131_072` x 4 ways = 6 MiB);
  2. Optional pre-tokenized Repo Corpus (`K3_SPEC_CORPUS=/path/to/corpus.npy` or `.int32`, int32 token array, immutable GPU index).

In-prompt matches from stock `NgramGPUSpeculator` always win ties; the session ring / repo corpus only override
when they find a STRICTLY LONGER suffix match (e.g., cross-turn code reuse or repo symbols not yet in the active prompt).
Zero host syncs; 100% distribution-exact under standard rejection sampling.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_SPEC_SUFFIX"
ENV_HYBRID = "K3_SPEC_SUFFIX_HYBRID"
ENV_HYBRID_MIN_N = "K3_SPEC_SUFFIX_HYBRID_MIN_N"
ENV_CORPUS = "K3_SPEC_CORPUS"
ENV_MIN_N = "K3_SPEC_SUFFIX_MIN_N"
ENV_MEDIA_PAD = "K3_MEDIA_PAD_TOKEN_ID"
DEFAULT_SUFFIX_MIN_N = 6
DEFAULT_HYBRID_MIN_N = 4
MEDIA_PAD_TOKEN_ID = int(os.environ.get(ENV_MEDIA_PAD, "163605"))

RING_CAP = 262_144           # power of 2 (1 MiB int32)
HT_BUCKETS = 131_072         # power of 2; 4 ways per bucket -> 524,288 slots (6 MiB)
HT_WAYS = 4
INGEST_CAP_PER_STEP = 2048   # bound per-step GPU ingest work on huge new prompts
MAX_VERIFY_MATCH = 16

_MIX_U64 = np.uint64(0x9E3779B97F4A7C15)
_installed = False
_orig_init = None
_orig_propose = None


def hybrid_enabled() -> bool:
    v = os.environ.get(ENV_HYBRID, "0").strip().lower()
    if v in ("", "0", "off", "false"):
        return False
    if v in ("1", "on", "true"):
        return True
    raise RuntimeError(f"{ENV_HYBRID}={os.environ.get(ENV_HYBRID)!r}: allowed values are 0, 1")


def enabled() -> bool:
    if hybrid_enabled():
        return True
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off", "false"):
        return False
    if v in ("1", "on", "true"):
        return True
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 0, 1")


def corpus_path() -> str | None:
    p = os.environ.get(ENV_CORPUS, "").strip()
    return p or None


def suffix_min_n(default_min: int = DEFAULT_SUFFIX_MIN_N, max_n: int = 8) -> int:
    """Minimum n-gram match length for cross-turn Session Ring / Repo Corpus matches.
    Default is 6 (or 4 when K3_SPEC_SUFFIX_HYBRID=1, configurable via K3_SPEC_SUFFIX_HYBRID_MIN_N).
    """
    raw = os.environ.get(ENV_MIN_N, "").strip()
    if raw:
        val = int(raw)
    elif hybrid_enabled():
        raw_h = os.environ.get(ENV_HYBRID_MIN_N, "").strip()
        val = int(raw_h) if raw_h else DEFAULT_HYBRID_MIN_N
    else:
        val = max(default_min, DEFAULT_SUFFIX_MIN_N)
    if val < 2 or val > max_n:
        raise RuntimeError(f"{ENV_MIN_N}={raw!r}: must be in [2, {max_n}]")
    return val


def sanitize_tokens_np(tokens: np.ndarray, media_pad_id: int = MEDIA_PAD_TOKEN_ID) -> np.ndarray:
    """Replace multimodal placeholder token `<|media_pad|>` with sentinel -1."""
    arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
    if arr.size == 0 or media_pad_id < 0:
        return np.ascontiguousarray(arr)
    if np.any(arr == media_pad_id):
        arr = arr.copy()
        arr[arr == media_pad_id] = -1
    return np.ascontiguousarray(arr)


def load_corpus_tokens(path: str) -> np.ndarray:
    """Load pre-tokenized int32 token IDs from a .npy or raw little-endian .int32/.bin file."""
    p = Path(path)
    if not p.is_file():
        raise RuntimeError(f"{ENV_CORPUS}={path!r} does not exist")
    if p.suffix == ".npy":
        arr = np.load(str(p))
    else:
        arr = np.fromfile(str(p), dtype=np.int32)
    return sanitize_tokens_np(arr)


def build_static_hash_table(tokens: np.ndarray, min_n: int, max_n: int, n_buckets: int = HT_BUCKETS,
                            media_pad_id: int = MEDIA_PAD_TOKEN_ID) -> tuple[np.ndarray, np.ndarray]:
    """Build a 4-way set-associative hash table (keys uint64 [B, 4], pos int32 [B, 4]) for static corpus lookup.
    Stores the 4 rightmost end-positions (pos = index of first continuation token) per hash bucket.
    N-grams touching sentinel < 0 or `<|media_pad|>` (163605) are never indexed."""
    assert (n_buckets & (n_buckets - 1)) == 0
    toks = sanitize_tokens_np(tokens, media_pad_id=media_pad_id)
    L = len(toks)
    keys = np.zeros((n_buckets, HT_WAYS), dtype=np.uint64)
    pos = np.full((n_buckets, HT_WAYS), -1, dtype=np.int32)
    if L <= min_n:
        return keys, pos
    mask = np.uint64(n_buckets - 1)
    valid_tok = toks >= 0
    # Vectorized n-gram hashes for min_n .. max_n; insert in ascending position order so newest overwrites oldest way
    tok64 = np.where(valid_tok, toks, 0).astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        for n in range(min_n, min(max_n, L - 1) + 1):
            m = L - n
            h = np.zeros(m, dtype=np.uint64)
            v = valid_tok[n:L].copy()  # continuation token at end_pos must also be valid
            for j in range(n):
                h = (h ^ tok64[j:j + m]) * _MIX_U64
                v &= valid_tok[j:j + m]
            if not np.any(v):
                continue
            # Fold length n into key so different n-gram lengths never collide
            salt = np.uint64((n * 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF)
            h = (h ^ salt) * _MIX_U64
            bkt = ((h >> np.uint64(32)) ^ h) & mask
            end_pos = np.arange(n, L, dtype=np.int32)
            # Round-robin way by occurrence position (fast, deterministic, keeps recent occurrences)
            way = (end_pos % HT_WAYS).astype(np.int32)
            bkt_v = bkt[v]
            way_v = way[v]
            keys[bkt_v, way_v] = h[v]
            pos[bkt_v, way_v] = end_pos[v]
    return keys, pos


def lookup_static_cpu(tokens: np.ndarray, keys: np.ndarray, pos: np.ndarray, suffix, min_n: int, max_n: int,
                      k: int, media_pad_id: int = MEDIA_PAD_TOKEN_ID) -> tuple[list[int], int]:
    """Exact CPU twin of the GPU static corpus lookup (used by unit tests & DepthGate)."""
    suf = [-1 if int(t) == media_pad_id else int(t) for t in suffix]
    S = len(suf)
    L = len(tokens)
    if S < min_n or L <= min_n or k <= 0:
        return [], 0
    n_buckets = keys.shape[0]
    mask = n_buckets - 1
    best_p, best_m = -1, 0
    for n in range(min(max_n, S), min_n - 1, -1):
        if best_m >= n:
            break
        tail_n = suf[S - n:S]
        if any(t < 0 for t in tail_n):
            continue
        h = 0
        for t in tail_n:
            h = ((h ^ (t + 1)) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ (n * 0x517CC1B727220A95)) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        b = ((h >> 32) ^ h) & mask
        for w in range(HT_WAYS):
            c = int(pos[b, w])
            if c < n or c >= L or int(keys[b, w]) != h:
                continue
            m = 0
            cap = min(MAX_VERIFY_MATCH, c, S)
            while m < cap:
                ct = int(tokens[c - 1 - m])
                pt = suf[S - 1 - m]
                if ct < 0 or ct == media_pad_id or pt < 0 or ct != pt:
                    break
                m += 1
            if m >= min_n and (m > best_m or (m == best_m and c > best_p)):
                best_m, best_p = m, c
    if best_p < 0:
        return [], 0
    out: list[int] = []
    for x in tokens[best_p: min(best_p + k, L)]:
        xi = int(x)
        if xi < 0 or xi == media_pad_id:
            break
        out.append(xi)
    if not out:
        return [], 0
    return out, best_m


if triton is not None:

    @triton.jit
    def _ring_ingest_kernel(
        token_ids_ptr,       # *int32 [max_num_reqs, token_ids_stride]
        token_ids_stride,
        idx_mapping_ptr,     # *int64 [B]
        total_len_ptr,       # *int32 [max_num_reqs]
        last_len_ptr,        # *int32 [max_num_reqs]
        ring_toks_ptr,       # *int32 [RING_CAP]
        ring_write_ptr,      # *int64 [1]
        ring_keys_ptr,       # *uint64 [HT_BUCKETS * HT_WAYS]
        ring_pos_ptr,        # *int64 [HT_BUCKETS * HT_WAYS]
        num_reqs,
        MIN_N: tl.constexpr,
        MAX_N: tl.constexpr,
        RING_CAP_C: tl.constexpr,
        HT_MASK: tl.constexpr,
        INGEST_CAP: tl.constexpr,
        MEDIA_PAD_ID: tl.constexpr,
    ):
        # Single-program sequential ring append (tiny: <= 6 tokens/step in decode, <= INGEST_CAP on new prompt)
        mix = tl.cast(0x9E3779B97F4A7C15, tl.uint64)
        len_salt = tl.cast(0x517CC1B727220A95, tl.uint64)
        ring_mask = tl.cast(RING_CAP_C - 1, tl.int64)
        wpos = tl.load(ring_write_ptr)

        for b in range(num_reqs):
            ridx = tl.load(idx_mapping_ptr + b).to(tl.int64)
            seq_len = tl.load(total_len_ptr + ridx).to(tl.int64)
            prev_len = tl.load(last_len_ptr + ridx).to(tl.int64)
            if seq_len < prev_len:
                prev_len = tl.zeros((), tl.int64)
            delta = seq_len - prev_len
            if delta > 0:
                start_i = tl.maximum(prev_len, seq_len - INGEST_CAP)
                # Insert a sentinel (-1) when jumping across requests/gaps so n-grams never span unrelated prompts
                if start_i == 0 or start_i > prev_len:
                    tl.store(ring_toks_ptr + (wpos & ring_mask), tl.full((), -1, tl.int32))
                    wpos += 1
                row_off = ridx * token_ids_stride
                i = start_i
                while i < seq_len:
                    tok = tl.load(token_ids_ptr + row_off + i)
                    # Media-pad hygiene: treat <|media_pad|> (163605) identically to sentinel -1
                    tok = tl.where(tok == MEDIA_PAD_ID, tl.full((), -1, tl.int32), tok)
                    tl.store(ring_toks_ptr + (wpos & ring_mask), tok)
                    wpos += 1
                    # Index n-grams ending at (wpos - 1) so continuation token at c_pos is ALREADY written & valid!
                    c_pos = wpos - 1
                    if (tok >= 0) & (c_pos >= MIN_N):
                        for n in tl.static_range(MIN_N, MAX_N + 1):
                            if c_pos >= n:
                                h = tl.zeros((), tl.uint64)
                                valid = True
                                for j in tl.static_range(0, n):
                                    t_val = tl.load(ring_toks_ptr + ((c_pos - n + j) & ring_mask))
                                    valid = valid & (t_val >= 0)
                                    h = (h ^ (t_val.to(tl.uint64) + 1)) * mix
                                if valid:
                                    h = (h ^ (tl.cast(n, tl.uint64) * len_salt)) * mix
                                    bkt = (((h >> 32) ^ h) & tl.cast(HT_MASK, tl.uint64)).to(tl.int64)
                                    way = c_pos & 3
                                    slot = bkt * 4 + way
                                    tl.store(ring_keys_ptr + slot, h)
                                    tl.store(ring_pos_ptr + slot, c_pos)
                    i += 1
                tl.store(last_len_ptr + ridx, seq_len.to(tl.int32))
        tl.store(ring_write_ptr, wpos)

    @triton.jit
    def _suffix_override_kernel(
        token_ids_ptr,       # *int32 [max_num_reqs, token_ids_stride]
        token_ids_stride,
        idx_mapping_ptr,     # *int64 [B]
        total_len_ptr,       # *int32 [max_num_reqs]
        num_sampled_ptr,     # *int32 [B]
        scratch_ptr,         # *int64 [B, scratch_stride] (from stock _ngram_scan_kernel)
        scratch_stride,
        drafts_ptr,          # *int64 [B, K] (in/out)
        ring_toks_ptr,       # *int32 [RING_CAP]
        ring_write_ptr,      # *int64 [1]
        ring_keys_ptr,       # *uint64 [HT_BUCKETS * 4]
        ring_pos_ptr,        # *int64 [HT_BUCKETS * 4]
        corp_toks_ptr,       # *int32 [corp_len] (dummy 1-elem when no corpus)
        corp_keys_ptr,       # *uint64 [HT_BUCKETS * 4]
        corp_pos_ptr,        # *int32 [HT_BUCKETS * 4]
        corp_len,            # int64 (0 = disabled)
        L,                   # int64 max_model_len
        N_BLOCKS,
        MIN_N: tl.constexpr,
        MAX_N: tl.constexpr,
        K: tl.constexpr,
        N_BLOCKS_PO2: tl.constexpr,
        RING_CAP_C: tl.constexpr,
        HT_MASK: tl.constexpr,
        MAX_M_CHECK: tl.constexpr,
        MEDIA_PAD_ID: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        num_sampled = tl.load(num_sampled_ptr + b)
        if num_sampled <= 0:
            return
        ridx = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + ridx).to(tl.int64)
        if seq_len < MIN_N:
            return

        # Recover stock in-prompt best match length from scratch
        Lp1 = tl.cast(L, tl.int64) + 1
        nb_iota = tl.arange(0, N_BLOCKS_PO2).to(tl.int64)
        scores = tl.load(scratch_ptr + b * scratch_stride + nb_iota, mask=nb_iota < N_BLOCKS, other=0)
        best_score = tl.max(scores, axis=0)
        prompt_n = tl.where(best_score > 0, (best_score - 1) // Lp1, tl.zeros((), tl.int64))

        mix = tl.cast(0x9E3779B97F4A7C15, tl.uint64)
        len_salt = tl.cast(0x517CC1B727220A95, tl.uint64)
        ring_mask = tl.cast(RING_CAP_C - 1, tl.int64)
        row_off = ridx * token_ids_stride

        best_src = tl.zeros((), tl.int32)       # 0 = keep prompt, 1 = ring, 2 = corpus
        best_m = prompt_n
        best_pos = tl.zeros((), tl.int64)

        wpos = tl.load(ring_write_ptr)
        # Avoid matching wrapped positions or the very tail we just ingested
        ring_min_pos = tl.maximum(tl.zeros((), tl.int64), wpos - (RING_CAP_C - MAX_M_CHECK - K - 2))
        ring_c_min = tl.where(ring_min_pos > 0, ring_min_pos + MAX_M_CHECK, tl.full((), MIN_N, tl.int64))

        for n in tl.static_range(MIN_N, MAX_N + 1):
            if seq_len >= n:
                h = tl.zeros((), tl.uint64)
                q_valid = True
                for j in tl.static_range(0, n):
                    t_val = tl.load(token_ids_ptr + row_off + (seq_len - n + j))
                    q_valid = q_valid & (t_val >= 0) & (t_val != MEDIA_PAD_ID)
                    h = (h ^ (t_val.to(tl.uint64) + 1)) * mix
                if q_valid:
                    h = (h ^ (tl.cast(n, tl.uint64) * len_salt)) * mix
                    bkt = (((h >> 32) ^ h) & tl.cast(HT_MASK, tl.uint64)).to(tl.int64)

                    # Probe 4 ways in Session Ring
                    for way in tl.static_range(0, 4):
                        slot = bkt * 4 + way
                        kh = tl.load(ring_keys_ptr + slot)
                        c = tl.load(ring_pos_ptr + slot)
                        if (kh == h) & (c >= ring_c_min) & (c + K <= wpos):
                            # Verify backward match up to MAX_M_CHECK
                            m = tl.zeros((), tl.int64)
                            ok = True
                            for step in tl.static_range(0, MAX_M_CHECK):
                                if ok & (step < seq_len) & (step < c):
                                    rt = tl.load(ring_toks_ptr + ((c - 1 - step) & ring_mask))
                                    pt = tl.load(token_ids_ptr + row_off + (seq_len - 1 - step))
                                    if (rt >= 0) & (rt != MEDIA_PAD_ID) & (pt >= 0) & (pt != MEDIA_PAD_ID) & (rt == pt):
                                        m += 1
                                    else:
                                        ok = False
                            if (m >= MIN_N) & (m > best_m):
                                best_m = m
                                best_src = tl.full((), 1, tl.int32)
                                best_pos = c

                    # Probe 4 ways in static Repo Corpus (if loaded)
                    if corp_len > MIN_N:
                        for way in tl.static_range(0, 4):
                            slot = bkt * 4 + way
                            kh = tl.load(corp_keys_ptr + slot)
                            c = tl.load(corp_pos_ptr + slot).to(tl.int64)
                            if (kh == h) & (c >= MIN_N) & (c + K <= corp_len):
                                m = tl.zeros((), tl.int64)
                                ok = True
                                for step in tl.static_range(0, MAX_M_CHECK):
                                    if ok & (step < seq_len) & (step < c):
                                        ct = tl.load(corp_toks_ptr + (c - 1 - step))
                                        pt = tl.load(token_ids_ptr + row_off + (seq_len - 1 - step))
                                        if (ct >= 0) & (ct != MEDIA_PAD_ID) & (pt >= 0) & (pt != MEDIA_PAD_ID) & (ct == pt):
                                            m += 1
                                        else:
                                            ok = False
                                if (m >= MIN_N) & (m > best_m):
                                    best_m = m
                                    best_src = tl.full((), 2, tl.int32)
                                    best_pos = c

        if best_src == 1:
            alive = True
            for ki in tl.static_range(0, K):
                tok = tl.load(ring_toks_ptr + ((best_pos + ki) & ring_mask)).to(tl.int64)
                alive = alive & (tok >= 0) & (tok != MEDIA_PAD_ID)
                tl.store(drafts_ptr + b * K + ki, tl.where(alive, tok, tl.full((), -1, tl.int64)))
        elif best_src == 2:
            alive = True
            for ki in tl.static_range(0, K):
                tok = tl.load(corp_toks_ptr + best_pos + ki).to(tl.int64)
                alive = alive & (tok >= 0) & (tok != MEDIA_PAD_ID)
                tl.store(drafts_ptr + b * K + ki, tl.where(alive, tok, tl.full((), -1, tl.int64)))


class _SuffixGPUState:
    def __init__(self, device: torch.device, max_num_reqs: int, min_n: int, max_n: int):
        self.device = device
        self.last_len = torch.zeros((max_num_reqs,), dtype=torch.int32, device=device)
        self.ring_toks = torch.full((RING_CAP,), -1, dtype=torch.int32, device=device)
        self.ring_write = torch.zeros((1,), dtype=torch.int64, device=device)
        self.ring_keys = torch.zeros((HT_BUCKETS * HT_WAYS,), dtype=torch.uint64, device=device)
        self.ring_pos = torch.full((HT_BUCKETS * HT_WAYS,), -1, dtype=torch.int64, device=device)

        cpath = corpus_path()
        if cpath:
            ctoks = load_corpus_tokens(cpath)
            ckeys, cpos = build_static_hash_table(ctoks, min_n, max_n, HT_BUCKETS)
            self.corp_toks = torch.from_numpy(ctoks).to(device)
            self.corp_keys = torch.from_numpy(ckeys.reshape(-1)).to(device)
            self.corp_pos = torch.from_numpy(cpos.reshape(-1)).to(device)
            self.corp_len = int(len(ctoks))
            log.info("[k3-spec] loaded GPU repo corpus %s (%d tokens)", cpath, self.corp_len)
        else:
            self.corp_toks = torch.zeros((1,), dtype=torch.int32, device=device)
            self.corp_keys = torch.zeros((1,), dtype=torch.uint64, device=device)
            self.corp_pos = torch.full((1,), -1, dtype=torch.int32, device=device)
            self.corp_len = 0


def install() -> bool:
    """Wrap NgramGPUSpeculator to add zero-sync GPU session-ring + repo-corpus lookup when K3_SPEC_SUFFIX=1."""
    global _installed, _orig_init, _orig_propose
    if not enabled():
        return False
    if _installed:
        return True
    if triton is None:
        raise RuntimeError(f"{ENV}=1 requires Triton")
    from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

    _orig_init = NgramGPUSpeculator.__init__
    _orig_propose = NgramGPUSpeculator.propose

    def _wrapped_init(self, vllm_config, device, req_states):
        _orig_init(self, vllm_config, device, req_states)
        self._k3_suffix_min_n = suffix_min_n(self.min_n, self.max_n)
        self._k3_suffix = _SuffixGPUState(device, self.max_num_reqs, self._k3_suffix_min_n, self.max_n)

    @torch.inference_mode()
    def _wrapped_propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                         num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
                         dp_sync_state=None, dummy_run=False, skip_attn_for_dummy_run=False,
                         mm_inputs=None, is_profile=False, num_speculative_tokens=None):
        drafts = _orig_propose(
            self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
            num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds,
            dp_sync_state=dp_sync_state, dummy_run=dummy_run, skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs, is_profile=is_profile, num_speculative_tokens=num_speculative_tokens,
        )
        if dummy_run or is_profile:
            return drafts
        st: _SuffixGPUState | None = getattr(self, "_k3_suffix", None)
        if st is None:
            return drafts
        num_reqs = input_batch.num_reqs
        req_states = self.req_states
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping
        total_len = req_states.total_len.gpu

        s_min = getattr(self, "_k3_suffix_min_n", self.min_n)
        before0 = self.drafts[0].clone() if num_reqs >= 1 else None
        # 1. Lookup against persistent session ring + optional static repo corpus (overrides only strictly longer match)
        _suffix_override_kernel[(num_reqs,)](
            token_ids, token_ids.stride(0), idx_mapping, total_len, num_sampled,
            self.scratch, self.scratch.stride(0), self.drafts,
            st.ring_toks, st.ring_write, st.ring_keys, st.ring_pos,
            st.corp_toks, st.corp_keys, st.corp_pos, st.corp_len,
            self.max_model_len, self.n_blocks,
            MIN_N=s_min, MAX_N=self.max_n, K=self.num_speculative_steps,
            N_BLOCKS_PO2=max(1, triton.next_power_of_2(self.n_blocks)),
            RING_CAP_C=RING_CAP, HT_MASK=HT_BUCKETS - 1, MAX_M_CHECK=MAX_VERIFY_MATCH,
            MEDIA_PAD_ID=MEDIA_PAD_TOKEN_ID,
            num_warps=1, num_stages=1,
        )
        # 2. Ingest newly committed tokens into the session ring AFTER lookup so current tail doesn't self-match
        _ring_ingest_kernel[(1,)](
            token_ids, token_ids.stride(0), idx_mapping, total_len, st.last_len,
            st.ring_toks, st.ring_write, st.ring_keys, st.ring_pos,
            num_reqs,
            MIN_N=s_min, MAX_N=self.max_n,
            RING_CAP_C=RING_CAP, HT_MASK=HT_BUCKETS - 1, INGEST_CAP=INGEST_CAP_PER_STEP,
            MEDIA_PAD_ID=MEDIA_PAD_TOKEN_ID,
            num_warps=1, num_stages=1,
        )
        if before0 is not None:
            self._k3_suffix_hit_gpu = (before0 != self.drafts[0]).any()
        else:
            self._k3_suffix_hit_gpu = None
        self._k3_suffix_overrode_0 = False
        return drafts

    NgramGPUSpeculator.__init__ = _wrapped_init
    NgramGPUSpeculator.propose = _wrapped_propose
    _installed = True
    log.info("[k3-spec] GPU session-ring + repo-corpus suffix proposer installed (%s=1, ring=%d tok, media_pad=%d, corpus=%s)",
             ENV, RING_CAP, MEDIA_PAD_TOKEN_ID, corpus_path() or "none")
    return True
