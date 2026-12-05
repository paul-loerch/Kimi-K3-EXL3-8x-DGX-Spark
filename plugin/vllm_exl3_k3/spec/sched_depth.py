# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-step speculation depth in the engine core (K3_SPEC_DEPTH=copy|onmatch|dspark; default off).

B45 upgrades:
  1. Media-pad hygiene: token 163605 (`<|media_pad|>`, configurable via K3_MEDIA_PAD_TOKEN_ID) is
     sanitized to sentinel `-1` in `_SafeCopyIndex` (both per-request CopyIndex and Session-Ring)
     so multimodal placeholder spans never pollute hash buckets or trigger bogus copy hits.
  2. Calibrated confidence-head lossless dynamic `k* in {0..5}` (`K3_DSPARK_CONF_DYNK=1`):
     Selects `k* = argmax_{k in 0..k_max} (1 + sum_{j=1..k} prod_{i<j} c_i) / T_step(k, ctx)`
     from argmax-chain confidences `c_0..c_4` (computed strictly BEFORE stochastic sampling ->
     100% mathematically lossless!), with configurable 8k..1M `T_step(k, ctx)` curve and
     automatic override to `k=k_max` (5) whenever `CopyIndex` / `Session-Ring` matches!
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
import logging
import math
import os

import numpy as np

from .depth import DepthPolicy
from .propose import CopyIndex, _key_scalar, _keys_bulk
from . import suffix_proposer

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_SPEC_DEPTH"
ENV_CONF_DYNK = "K3_DSPARK_CONF_DYNK"
ENV_TSTEP_BASE = "K3_DSPARK_TSTEP_BASE_MS"
ENV_TSTEP_1M = "K3_DSPARK_TSTEP_1M_DELTA_MS"
ENV_CONF_CAL_A = "K3_DSPARK_CONF_CAL_A"
ENV_CONF_CAL_B = "K3_DSPARK_CONF_CAL_B"
ENV_CONF_KMIN = "K3_DSPARK_CONF_KMIN"
ENV_CONF_KMAX = "K3_DSPARK_CONF_KMAX"
ENV_DINKELBACH_RHO = "K3_DSPARK_DINKELBACH_RHO"
ENV_DINKELBACH_EMA = "K3_DSPARK_DINKELBACH_EMA"
ENV_CAUSAL_STOP = "K3_DSPARK_CAUSAL_STOP"
MEDIA_PAD_TOKEN_ID = suffix_proposer.MEDIA_PAD_TOKEN_ID

# Measured GB10 single-user step latency curve for k=0..5:
#   k=0: plain M=1 native fused KDA decode (no DSpark draft, no verify)
#   k=1..5: M=1+k target verify + CUDA-graphed DSpark-v3 step (zero-AR local INT8 Markov + 4-way Split-KV MLA)
DEFAULT_TSTEP_BASE_MS: tuple[float, ...] = (62.0, 71.0, 78.0, 85.0, 93.0, 101.0)
DEFAULT_TSTEP_1M_DELTA_MS: tuple[float, ...] = (15.0, 22.7, 38.8, 43.4, 56.0, 66.1)
DEFAULT_DINKELBACH_RHO: float = 0.025  # tok/ms (25 tok/s initial rolling average-reward slope)
DEFAULT_DINKELBACH_EMA: float = 0.94

_installed = False
_orig_update = None
_orig_update_from_output = None


def mode() -> str:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off"):
        return "off"
    if v in ("copy", "onmatch", "dspark"):
        return v
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 'copy', 'onmatch', 'dspark', or unset / 'off'")


def conf_dynk_enabled() -> bool:
    return os.environ.get(ENV_CONF_DYNK, "0").strip().lower() in ("1", "true", "on", "yes")


def causal_stop_enabled() -> bool:
    return os.environ.get(ENV_CAUSAL_STOP, "0").strip().lower() in ("1", "true", "on", "yes")


def dinkelbach_rho_init() -> float:
    raw = os.environ.get(ENV_DINKELBACH_RHO, "").strip()
    if not raw:
        return DEFAULT_DINKELBACH_RHO
    val = float(raw)
    if val <= 0.0:
        raise ValueError(f"{ENV_DINKELBACH_RHO}={raw!r}: must be > 0 (tok/ms)")
    return val


def dinkelbach_ema_decay() -> float:
    raw = os.environ.get(ENV_DINKELBACH_EMA, "").strip()
    val = float(raw) if raw else DEFAULT_DINKELBACH_EMA
    if not (0.0 <= val < 1.0):
        raise ValueError(f"{ENV_DINKELBACH_EMA}={raw!r}: must be in [0, 1)")
    return val


def causal_dinkelbach_should_continue(survival_j: float, delta_c_j: float, rho: float) -> bool:
    """Strictly causal per-position Dinkelbach stopping predicate (evaluated BEFORE drawing X_j).

    Continues to draw draft X_j iff marginal expected tokens S_j = prod_{i<=j} c_i strictly exceeds
    rho * delta_C_j (where rho is rolling achieved tok/ms and delta_C_j = T_step(j) - T_step(j-1)).
    """
    return float(survival_j) > float(rho) * float(delta_c_j)


def _parse_curve_env(env_name: str, default: tuple[float, ...], k_max: int) -> tuple[float, ...]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default[: k_max + 1]
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if len(vals) < k_max + 1 or any(v < 0.0 for v in vals):
        raise ValueError(f"{env_name}={raw!r}: need >= {k_max + 1} non-negative floats for k=0..{k_max}")
    return tuple(vals[: k_max + 1])


def t_step_curve(
    ctx_len: int,
    k_max: int = 5,
    base_ms: Sequence[float] | None = None,
    delta_1m_ms: Sequence[float] | None = None,
) -> list[float]:
    """Return [T_step(0, ctx), ..., T_step(k_max, ctx)] in ms across 8k..1M context."""
    b = tuple(base_ms) if base_ms is not None else _parse_curve_env(ENV_TSTEP_BASE, DEFAULT_TSTEP_BASE_MS, k_max)
    d = tuple(delta_1m_ms) if delta_1m_ms is not None else _parse_curve_env(ENV_TSTEP_1M, DEFAULT_TSTEP_1M_DELTA_MS, k_max)
    frac = min(max(float(ctx_len), 0.0) / 1_000_000.0, 1.05)
    return [max(1e-3, float(b[k]) + frac * float(d[k])) for k in range(k_max + 1)]


def calibrate_confidences(
    confs: Sequence[float],
    cal_a: float = 1.0,
    cal_b: float = 0.0,
) -> list[float]:
    """Clamp confidences to [0, 1] and apply optional Platt logit calibration sigmoid(a * logit(c) + b)."""
    out: list[float] = []
    ident = (cal_a == 1.0 and cal_b == 0.0)
    for c in confs:
        cf = min(max(float(c), 0.0), 1.0)
        if ident:
            out.append(cf)
        else:
            p = min(max(cf, 1e-6), 1.0 - 1e-6)
            z = cal_a * math.log(p / (1.0 - p)) + cal_b
            z = max(-30.0, min(30.0, z))
            out.append(1.0 / (1.0 + math.exp(-z)))
    return out


def choose_k_from_confidences(
    confs: Sequence[float],
    ctx_len: int,
    k_max: int = 5,
    k_min: int = 0,
    base_ms: Sequence[float] | None = None,
    delta_1m_ms: Sequence[float] | None = None,
    cal_a: float | None = None,
    cal_b: float | None = None,
    rho: float | None = None,
    causal_stop: bool = False,
) -> tuple[int, float, list[float]]:
    """Exact Dinkelbach average-reward optimal `k* in {k_min..k_max}`:

        k* = argmax_{k in k_min..k_max} (N_k - rho * C_k)
        where N_k = 1 + sum_{j=1..k} prod_{i<j} c_i,  C_k = T_step(k, ctx)

    For T > 0 losslessness:
      * Pre-block decoupled mode (`causal_stop=False`, default): `confs` MUST come from the
        pre-block deterministic argmax shadow chain (zero dependence on stochastic drafts X_0..X_4),
        so `k*` is fixed before drafting begins -> 100% mathematically lossless!
      * Strict causal per-position stopping (`causal_stop=True`): advances from j-1 to j ONLY while
        `S_j > rho * (C_j - C_{j-1})` (evaluated BEFORE drawing X_j, never retroactively shortening).

    Returns `(best_k, best_dinkelbach_score, survival_list)`.
    """
    k_max = max(0, min(int(k_max), 5))
    k_min = max(0, min(int(k_min), k_max))
    a = float(os.environ.get(ENV_CONF_CAL_A, "1.0")) if cal_a is None else float(cal_a)
    b = float(os.environ.get(ENV_CONF_CAL_B, "0.0")) if cal_b is None else float(cal_b)
    rho_val = dinkelbach_rho_init() if rho is None else float(rho)
    c_cal = calibrate_confidences(confs[:k_max], a, b)
    costs = t_step_curve(ctx_len, k_max=k_max, base_ms=base_ms, delta_1m_ms=delta_1m_ms)

    surv: list[float] = []
    s = 1.0
    exp_tok = 1.0

    if causal_stop:
        # Strict causal stopping BEFORE drawing X_j: stop at first j >= k_min where S_j <= rho * delta_C_j
        k_stop = k_min
        score_stop = 1.0 - rho_val * costs[0]
        stopped = False
        for j in range(1, k_max + 1):
            c_i = c_cal[j - 1] if (j - 1) < len(c_cal) else 0.0
            s *= c_i
            surv.append(s)
            exp_tok += s
            delta_c = costs[j] - costs[j - 1]
            if j <= k_min:
                k_stop = j
                score_stop = exp_tok - rho_val * costs[j]
            elif not stopped:
                if causal_dinkelbach_should_continue(s, delta_c, rho_val):
                    k_stop = j
                    score_stop = exp_tok - rho_val * costs[j]
                else:
                    stopped = True
        return k_stop, score_stop, surv

    best_k = k_min
    best_score = -float("inf")
    if k_min == 0:
        best_k = 0
        best_score = 1.0 - rho_val * costs[0]

    for k in range(1, k_max + 1):
        c_i = c_cal[k - 1] if (k - 1) < len(c_cal) else 0.0
        s *= c_i
        surv.append(s)
        exp_tok += s
        if k >= k_min:
            sc = exp_tok - rho_val * costs[k]
            if sc > best_score:
                best_score = sc
                best_k = k
    return best_k, best_score, surv


class _SafeCopyIndex(CopyIndex):
    """CopyIndex with media-pad `163605` -> `-1` sentinel hygiene.

    Prevents multimodal `<|media_pad|>` runs or request-boundary `-1` sentinels from being indexed
    into hash buckets or matched across sentinel boundaries.
    """

    def __init__(self, min_match: int = 3, max_match: int = 32, candidates: int = 8,
                 media_pad_id: int = MEDIA_PAD_TOKEN_ID):
        super().__init__(min_match=min_match, max_match=max_match, candidates=candidates)
        self.media_pad_id = int(media_pad_id)

    def _sanitize(self, toks) -> np.ndarray:
        arr = np.asarray(toks, dtype=np.int32).reshape(-1)
        if arr.size == 0 or self.media_pad_id < 0:
            return arr
        if np.any(arr == self.media_pad_id):
            arr = arr.copy()
            arr[arr == self.media_pad_id] = -1
        return arr

    def extend(self, toks) -> None:
        super().extend(self._sanitize(toks))

    def append(self, tok: int) -> None:
        t = int(tok)
        if t == self.media_pad_id:
            t = -1
        super().append(t)

    def _index_bulk(self) -> None:
        n, L = self.n, self._len
        if L <= n:
            self._indexed = L
            return
        toks = self._tok[:L]
        valid_tok = toks >= 0
        # Every token in [c-n : c] AND continuation toks[c] must be >= 0
        m = L - n
        valid = valid_tok[n:L].copy()
        for j in range(n):
            valid &= valid_tok[j:j + m]
        if not np.any(valid):
            self._bulk_keys = np.empty(0, dtype=np.uint64)
            self._bulk_pos = np.empty(0, dtype=np.int32)
            self._indexed = L
            return
        keys_all = _keys_bulk(toks[:L - 1], n)
        pos_all = np.arange(n, L, dtype=np.int32)
        keys = keys_all[valid]
        pos = pos_all[valid]
        order = np.argsort(keys, kind="stable")
        self._bulk_keys, self._bulk_pos = keys[order], pos[order]
        self._indexed = L

    def _index_incremental(self) -> None:
        n = self.n
        start = max(self._indexed, n)
        t = self._tok
        for c in range(start, self._len):
            if t[c] < 0:
                continue
            ok = True
            for j in range(c - n, c):
                if t[j] < 0:
                    ok = False
                    break
            if ok:
                self._recent.setdefault(_key_scalar(t[c - n: c]), []).append(c)
        self._indexed = max(self._indexed, self._len)

    def _match_len(self, c: int) -> int:
        L, t = self._len, self._tok
        m, cap = 0, min(self.max_match, c)
        while m < cap:
            a = int(t[c - 1 - m])
            b = int(t[L - 1 - m])
            if a < 0 or b < 0 or a != b:
                break
            m += 1
        return m

    def lookup(self) -> tuple[int, int]:
        L, n = self._len, self.n
        if L <= n:
            return -1, 0
        tail = self._tok[L - n: L]
        if np.any(tail < 0):
            return -1, 0
        best_c, best_m = -1, 0
        for c in self._candidates(_key_scalar(tail)):
            if c >= L or self._tok[c] < 0:
                continue
            m = self._match_len(c)
            if m >= n and (m > best_m or (m == best_m and c > best_c)):
                best_c, best_m = c, m
        return best_c, best_m

    def propose(self, k: int) -> tuple[list[int], int]:
        if k <= 0:
            return [], 0
        c, m = self.lookup()
        if c < 0:
            return [], 0
        out: list[int] = []
        for x in self._tok[c: min(c + k, self._len)]:
            xi = int(x)
            if xi < 0:
                break
            out.append(xi)
        if not out:
            return [], 0
        return out, m


class _Req:
    __slots__ = ("idx", "last_len", "pending", "next_spec_mlen", "shadow_watches", "shadow_last_pos")

    def __init__(self, min_match: int, max_match: int):
        self.idx = _SafeCopyIndex(min_match=min_match, max_match=max_match)
        self.last_len = 0
        # Standalone fallback FIFO when DepthGate.decide() is called directly without update_from_output.
        self.pending: deque[tuple[int, int]] = deque()
        # Match length that caused the most recent k_out > 0 decision (consumed by the next verifying step).
        self.next_spec_mlen = 0
        # Open full-depth shadow watches anchored at exact committed positions: (pos, mlen, draft_tuple).
        self.shadow_watches: list[tuple[int, int, tuple[int, ...]]] = []
        self.shadow_last_pos = -1


def _sanitize_tail(tokens, max_len: int, media_pad_id: int = MEDIA_PAD_TOKEN_ID) -> list[int]:
    n = len(tokens)
    lo = max(0, n - max_len)
    return [-1 if int(tokens[i]) == media_pad_id else int(tokens[i]) for i in range(lo, n)]


class DepthGate:
    """One per scheduler. decide() returns the number of draft tokens the next step may verify (0 or stock_k)."""

    def __init__(
        self,
        k_max: int,
        min_match: int = 3,
        max_match: int = 32,
        adaptive: bool = True,
        shadow: bool = True,
        use_output_hook: bool = False,
    ):
        self.k_max = k_max
        self.min_match, self.max_match = min_match, max_match
        self.adaptive = adaptive
        self.shadow = shadow and adaptive
        self._use_output_hook = use_output_hook
        self.policy = DepthPolicy(k_max=min(max(k_max, 1), 5), adaptive=adaptive)
        self.reqs: dict[str, _Req] = {}
        # B42: optional cross-turn session index + static repo corpus mirrored on EngineCore when K3_SPEC_SUFFIX=1
        self._suffix_on = suffix_proposer.enabled()
        self._suffix_min_n = suffix_proposer.suffix_min_n(min_match, min(max_match, 8)) if self._suffix_on else min_match
        self._session_idx = _SafeCopyIndex(min_match=min_match, max_match=max_match) if self._suffix_on else None
        self._corpus_toks = self._corpus_keys = self._corpus_pos = None
        if self._suffix_on and suffix_proposer.corpus_path():
            ctoks = suffix_proposer.load_corpus_tokens(suffix_proposer.corpus_path())
            ckeys, cpos = suffix_proposer.build_static_hash_table(ctoks, self._suffix_min_n, min(max_match, 8))
            self._corpus_toks, self._corpus_keys, self._corpus_pos = ctoks, ckeys, cpos
        # Maps id(scheduler_output) -> {rid: (k_verifying, mlen)} for exact 1-to-1 attribution in update_from_output.
        self.verifying: dict[int, dict[str, tuple[int, int]]] = {}
        self.stats = {"steps": 0, "spec": 0, "plain": 0, "live_obs": 0, "shadow_obs": 0, "shadow_hits": 0, "suffix_hits": 0}

    def _sync(self, rid: str, tokens) -> _Req:
        st = self.reqs.get(rid)
        n = len(tokens)
        if st is None or n < len(st.idx):
            st = self.reqs[rid] = _Req(self.min_match, self.max_match)
        have = len(st.idx)
        if n > have:
            new_toks = tokens[have:n]
            st.idx.extend(new_toks)
            if self._session_idx is not None:
                # Keep session CopyIndex bounded to RING_CAP tokens
                if len(self._session_idx) + len(new_toks) > suffix_proposer.RING_CAP:
                    keep = self._session_idx.tokens[-(suffix_proposer.RING_CAP // 2):].copy()
                    self._session_idx = _SafeCopyIndex(min_match=self.min_match, max_match=self.max_match)
                    self._session_idx.extend(keep)
                if have == 0 and len(self._session_idx) > 0:
                    self._session_idx.append(-1)
                self._session_idx.extend(new_toks)
        return st

    def _suffix_lookup(self, tokens, k_want: int) -> tuple[list[int], int]:
        """Query session ring + static corpus for a suffix match matching the GPU proposer."""
        best_cand: list[int] = []
        best_m = 0
        smin = self._suffix_min_n
        if len(tokens) < smin:
            return best_cand, best_m
        tail = _sanitize_tail(tokens, self.max_match)
        if any(t < 0 for t in tail[-self.min_match:]):
            return best_cand, best_m
        if self._session_idx is not None and len(self._session_idx) > len(tail) + k_want:
            k_hash = _key_scalar(tail[-self.min_match:])
            L_s = len(self._session_idx)
            t_s = self._session_idx.tokens
            for c in self._session_idx._candidates(k_hash):
                if c >= L_s - len(tail) or c + k_want > L_s or int(t_s[c]) < 0:
                    continue
                m, cap = 0, min(len(tail), c)
                while m < cap and int(t_s[c - 1 - m]) >= 0 and tail[-1 - m] >= 0 and int(t_s[c - 1 - m]) == tail[-1 - m]:
                    m += 1
                if m >= smin and m > best_m:
                    cand: list[int] = []
                    for x in t_s[c: min(c + k_want, L_s)]:
                        xi = int(x)
                        if xi < 0:
                            break
                        cand.append(xi)
                    if cand:
                        best_m = m
                        best_cand = cand
        if self._corpus_toks is not None:
            cand_c, mc = suffix_proposer.lookup_static_cpu(
                self._corpus_toks, self._corpus_keys, self._corpus_pos,
                tail, smin, min(self.max_match, 8), k_want,
            )
            if mc >= smin and mc > best_m and cand_c:
                best_m, best_cand = mc, cand_c
        return best_cand, best_m

    def _resolve_shadows(self, st: _Req, tokens, n: int, *, finish_censor: bool = False) -> None:
        if not st.shadow_watches:
            return
        keep: list[tuple[int, int, tuple[int, ...]]] = []
        for pos, mlen, draft in st.shadow_watches:
            avail = n - pos
            if avail <= 0:
                if not finish_censor:
                    keep.append((pos, mlen, draft))
                continue
            k_full = len(draft)
            check = min(avail, k_full)
            acc = 0
            mismatched = False
            while acc < check:
                if int(tokens[pos + acc]) != draft[acc]:
                    mismatched = True
                    break
                acc += 1
            if mismatched or check >= k_full:
                self.policy.update(mlen, k_full, acc)
                self.stats["shadow_obs"] += 1
                self.stats["shadow_hits"] += acc
            elif finish_censor and check > 0:
                # EOS: retain observed successes on the prefix and censor the unobserved tail.
                self.policy.update(mlen, check, acc)
                self.stats["shadow_obs"] += 1
                self.stats["shadow_hits"] += acc
            else:
                keep.append((pos, mlen, draft))
        st.shadow_watches = keep

    def take_verifying_mlen(self, rid: str) -> int:
        st = self.reqs.get(rid)
        if st is None:
            return 0
        m = st.next_spec_mlen
        st.next_spec_mlen = 0
        return m

    def observe_verified(self, match_len: int, k_verified: int, accepted: int) -> None:
        """Exact 1-to-1 live update called from Scheduler.update_from_output."""
        if not self.adaptive or k_verified <= 0 or match_len <= 0:
            return
        k_use = min(k_verified, self.k_max)
        acc_use = min(max(int(accepted), 0), k_use)
        self.policy.update(match_len, k_use, acc_use)
        self.stats["live_obs"] += 1

    def observe_committed(self, rid: str, tokens, *, finished: bool = False) -> None:
        """Advance committed history and resolve any completed shadow watches (including EOS censoring)."""
        if not self.shadow:
            return
        st = self.reqs.get(rid)
        if st is None:
            return
        n = len(tokens)
        if n < len(st.idx):
            st = self.reqs[rid] = _Req(self.min_match, self.max_match)
        elif n > len(st.idx):
            st.idx.extend(tokens[len(st.idx):n])
        self._resolve_shadows(st, tokens, n, finish_censor=finished)
        if finished:
            st.shadow_watches.clear()

    def decide(self, stock_k: int, decoding: dict, placeholders: dict[str, int] | None = None) -> int:
        """decoding: request id -> committed token ids (prompt + output) of every request this step samples for."""
        self.stats["steps"] += 1
        if len(self.reqs) > max(4, 2 * len(decoding)):
            for rid in [r for r in self.reqs if r not in decoding]:
                del self.reqs[rid]
        if stock_k <= 0 or not decoding:
            return stock_k

        want = 0
        per_req: list[tuple[_Req, int, int, int, list[int]]] = []
        for rid, tokens in decoding.items():
            st = self._sync(rid, tokens)
            n = len(st.idx)
            if n > st.last_len:
                delta = n - st.last_len
                if self.shadow:
                    self._resolve_shadows(st, tokens, n)
                if not self._use_output_hook and st.pending:
                    ph = placeholders.get(rid) if placeholders is not None else None
                    if ph == 0 and len(st.pending) > 1:
                        st.pending.clear()
                    else:
                        k_done, mlen_done = st.pending.popleft()
                        if delta > k_done + 1:
                            st.pending.clear()
                        elif k_done > 0:
                            self.policy.update(mlen_done, k_done, min(max(delta - 1, 0), k_done))
                            self.stats["live_obs"] += 1
                st.last_len = n
            c, mlen = st.idx.lookup()
            avail = (n - c) if c >= 0 else 0
            suf_cand: list[int] = []
            if self._suffix_on:
                suf_cand, suf_m = self._suffix_lookup(tokens, min(stock_k, self.k_max))
                if suf_m > mlen and suf_cand:
                    mlen = suf_m
                    avail = len(suf_cand)
                    self.stats["suffix_hits"] += 1
                else:
                    suf_cand = []
            k = self.policy.choose(mlen, n, avail, fixed_k=min(stock_k, self.k_max))
            want = max(want, k)
            per_req.append((st, n, c, mlen, suf_cand))

        k_out = stock_k if want > 0 else 0
        for st, n, c, mlen, suf_cand in per_req:
            if not self._use_output_hook:
                if len(st.pending) >= 4:
                    st.pending.popleft()
                st.pending.append((k_out, mlen))
            if k_out > 0:
                st.next_spec_mlen = mlen
            elif self.shadow and (c >= 0 or suf_cand) and mlen > 0 and n > st.shadow_last_pos:
                cand = suf_cand if suf_cand else st.idx.propose(min(stock_k, self.k_max))[0]
                if cand:
                    st.shadow_watches.append((n, mlen, tuple(cand)))
                    if len(st.shadow_watches) > self.k_max + 2:
                        st.shadow_watches = st.shadow_watches[-(self.k_max + 2):]
                    st.shadow_last_pos = n

        self.stats["spec" if k_out else "plain"] += 1
        return k_out


class DSparkDepthGate:
    """Physics-optimal single-user adaptive k in {0..k_max} for hybrid Session-Ring + DSpark-Block5.

    * Strong copy / Session-Ring match (mlen >= copy_min_n): ALWAYS overrides to `k_max` (e.g. k=5).
    * Confidence-head dynamic k* (`K3_DSPARK_CONF_DYNK=1`): chooses
        k* = argmax_{k in 0..k_max} (1 + sum_{j=1..k} prod_{i<j} c_i) / T_step(k, ctx)
      using calibrated argmax-chain confidences `c_0..c_4` (computed BEFORE stochastic sampling ->
      100% mathematically lossless!) and configurable 8k..1M `T_step(k, ctx)`.
    * Fallback (or when `K3_DSPARK_CONF_DYNK=0`): tracks per-request censored-survival EMA S[0..k_max-1]
      strictly from committed verified counts and optimizes (1 + sum(S[:k])) / T_step(k, ctx).
    """

    _BASE_MS = {k: DEFAULT_TSTEP_BASE_MS[k] for k in range(6)}
    _MLA_1M_MS = {k: DEFAULT_TSTEP_1M_DELTA_MS[k] for k in range(6)}
    _PRIOR_S = (0.77, 0.51, 0.34, 0.16, 0.08)

    def __init__(
        self,
        k_max: int,
        min_match: int = 3,
        max_match: int = 32,
        *,
        conf_dynk: bool | None = None,
        base_ms: Sequence[float] | None = None,
        delta_1m_ms: Sequence[float] | None = None,
    ):
        self.k_max = min(max(int(k_max), 1), 5)
        self.min_match = min_match
        self.max_match = max_match
        _default_copy_min = str(suffix_proposer.suffix_min_n(min_match, min(max_match, 8))) if suffix_proposer.hybrid_enabled() else "6"
        self.copy_min_n = int(os.environ.get("K3_DSPARK_COPY_MIN_N", _default_copy_min))
        self.ema_decay = float(os.environ.get("K3_DSPARK_EMA_DECAY", "0.78"))
        self.novel_k_min = int(os.environ.get("K3_DSPARK_NOVEL_KMIN", "1"))
        self.novel_k_max = min(int(os.environ.get("K3_DSPARK_NOVEL_KMAX", "4")), self.k_max)

        self.conf_dynk = conf_dynk_enabled() if conf_dynk is None else bool(conf_dynk)
        self.causal_stop = causal_stop_enabled()
        self.conf_k_min = max(0, min(int(os.environ.get(ENV_CONF_KMIN, "0")), self.k_max))
        self.conf_k_max = max(self.conf_k_min, min(int(os.environ.get(ENV_CONF_KMAX, str(self.k_max))), self.k_max))
        self.cal_a = float(os.environ.get(ENV_CONF_CAL_A, "1.0"))
        self.cal_b = float(os.environ.get(ENV_CONF_CAL_B, "0.0"))
        self.base_ms = tuple(base_ms) if base_ms is not None else _parse_curve_env(ENV_TSTEP_BASE, DEFAULT_TSTEP_BASE_MS, self.k_max)
        self.delta_1m_ms = tuple(delta_1m_ms) if delta_1m_ms is not None else _parse_curve_env(ENV_TSTEP_1M, DEFAULT_TSTEP_1M_DELTA_MS, self.k_max)

        # Rolling Dinkelbach average-reward slope rho = ema_toks / ema_ms (tok/ms)
        self.rho_ema_decay = dinkelbach_ema_decay()
        init_rho = dinkelbach_rho_init()
        self._ema_ms = float(self.base_ms[min(3, self.k_max)])
        self._ema_toks = init_rho * self._ema_ms

        self._suffix_on = suffix_proposer.enabled()
        self._suffix_min_n = suffix_proposer.suffix_min_n(min_match, min(max_match, 8)) if self._suffix_on else min_match
        self._session_idx = _SafeCopyIndex(min_match=min_match, max_match=max_match) if self._suffix_on else None
        self._corpus_toks = self._corpus_keys = self._corpus_pos = None
        if self._suffix_on and suffix_proposer.corpus_path():
            ctoks = suffix_proposer.load_corpus_tokens(suffix_proposer.corpus_path())
            ckeys, cpos = suffix_proposer.build_static_hash_table(ctoks, self._suffix_min_n, min(max_match, 8))
            self._corpus_toks, self._corpus_keys, self._corpus_pos = ctoks, ckeys, cpos
        self.reqs: dict[str, _Req] = {}
        self.surv: dict[str, list[float]] = {}
        self.last_conf: dict[str, list[float]] = {}
        self.verifying: dict[int, dict[str, tuple[int, int]]] = {}
        self.stats = {
            "steps": 0,
            "copy_kmax": 0,
            "conf_dynk_steps": 0,
            "novel_k": {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
            "live_obs": 0,
        }

    def _sync(self, rid: str, tokens) -> _Req:
        st = self.reqs.get(rid)
        n = len(tokens)
        reset = (st is not None and n < len(st.idx))
        if st is None or reset:
            st = self.reqs[rid] = _Req(self.min_match, self.max_match)
            if reset or (rid not in self.surv):
                self.surv[rid] = list(self._PRIOR_S[:self.k_max])
            if reset:
                self.last_conf.pop(rid, None)
        have = len(st.idx)
        if n > have:
            new_toks = tokens[have:n]
            st.idx.extend(new_toks)
            if self._session_idx is not None:
                if len(self._session_idx) + len(new_toks) > suffix_proposer.RING_CAP:
                    keep = self._session_idx.tokens[-(suffix_proposer.RING_CAP // 2):].copy()
                    self._session_idx = _SafeCopyIndex(min_match=self.min_match, max_match=self.max_match)
                    self._session_idx.extend(keep)
                if have == 0 and len(self._session_idx) > 0:
                    self._session_idx.append(-1)
                self._session_idx.extend(new_toks)
        return st

    def _suffix_match_len(self, tokens, k_want: int) -> int:
        best_m = 0
        smin = self._suffix_min_n
        if len(tokens) < smin:
            return 0
        tail = _sanitize_tail(tokens, self.max_match)
        if any(t < 0 for t in tail[-self.min_match:]):
            return 0
        if self._session_idx is not None and len(self._session_idx) > len(tail) + k_want:
            k_hash = _key_scalar(tail[-self.min_match:])
            L_s = len(self._session_idx)
            t_s = self._session_idx.tokens
            for c in self._session_idx._candidates(k_hash):
                if c >= L_s - len(tail) or c + k_want > L_s or int(t_s[c]) < 0:
                    continue
                m, cap = 0, min(len(tail), c)
                while m < cap and int(t_s[c - 1 - m]) >= 0 and tail[-1 - m] >= 0 and int(t_s[c - 1 - m]) == tail[-1 - m]:
                    m += 1
                if m >= smin and m > best_m:
                    best_m = m
        if self._corpus_toks is not None:
            _, mc = suffix_proposer.lookup_static_cpu(
                self._corpus_toks, self._corpus_keys, self._corpus_pos,
                tail, smin, min(self.max_match, 8), k_want,
            )
            if mc >= smin and mc > best_m:
                best_m = mc
        return best_m

    def take_verifying_mlen(self, rid: str) -> int:
        st = self.reqs.get(rid)
        if st is None:
            return 0
        m = st.next_spec_mlen
        st.next_spec_mlen = 0
        return m

    def observe_confidences(self, rid: str, confs: Sequence[float]) -> None:
        """Record latest argmax-chain confidences c_0..c_{k_max-1} for request `rid`."""
        if not confs:
            return
        self.last_conf[rid] = [float(c) for c in confs[:self.k_max]]

    @property
    def rho(self) -> float:
        """Current Dinkelbach rolling average throughput rho = ema_toks / ema_ms (tok/ms)."""
        return self._ema_toks / max(self._ema_ms, 1e-3)

    def update_rho(self, k_verified: int, accepted: int, ctx_len: int = 0, step_ms_override: float | None = None) -> float:
        """Update rolling Dinkelbach average-reward slope rho from realized (1 + accepted) / step_ms."""
        k_use = min(max(int(k_verified), 0), self.k_max)
        acc = min(max(int(accepted), 0), k_use)
        toks = float(1 + acc)
        ms = float(step_ms_override) if (step_ms_override is not None and step_ms_override > 0.0) else self._step_ms(k_use, ctx_len)
        d = self.rho_ema_decay
        self._ema_toks = d * self._ema_toks + (1.0 - d) * toks
        self._ema_ms = d * self._ema_ms + (1.0 - d) * ms
        return self.rho

    def observe_verified_req(self, rid: str, mlen: int, k_verified: int, accepted: int) -> None:
        st = self.reqs.get(rid)
        ctx_len = len(st.idx) if st is not None else 0
        self.update_rho(k_verified, accepted, ctx_len=ctx_len)
        if k_verified <= 0 or mlen >= self.copy_min_n:
            return  # Don't pollute novel survival EMA with 100%-accept copy runs!
        s = self.surv.get(rid)
        if s is None:
            s = self.surv[rid] = list(self._PRIOR_S[:self.k_max])
        d = self.ema_decay
        k_use = min(k_verified, self.k_max)
        acc = min(max(int(accepted), 0), k_use)
        for j in range(k_use):
            obs = 1.0 if j < acc else 0.0
            s[j] = d * s[j] + (1.0 - d) * obs
        if acc < k_use:
            for j in range(k_use, self.k_max):
                s[j] = d * s[j]
        else:
            for j in range(k_use, self.k_max):
                prev_s = s[j - 1] if j > 0 else 1.0
                target_j = max(self._PRIOR_S[j], 0.72 * prev_s)
                s[j] = 0.85 * s[j] + 0.15 * target_j
        self.stats["live_obs"] += 1

    def observe_committed(self, rid: str, tokens, finished: bool = False) -> None:
        self._sync(rid, tokens)
        if finished:
            self.reqs.pop(rid, None)
            self.surv.pop(rid, None)
            self.last_conf.pop(rid, None)

    def _step_ms(self, k: int, ctx_len: int) -> float:
        frac = min(max(float(ctx_len), 0.0) / 1_000_000.0, 1.05)
        return max(1e-3, float(self.base_ms[k]) + frac * float(self.delta_1m_ms[k]))

    def _pull_inprocess_conf(self, rid: str) -> list[float] | None:
        confs = self.last_conf.pop(rid, None)
        if confs is not None:
            return confs
        try:
            from . import dspark_ring_v3
            return dspark_ring_v3.pop_latest_confidences(rid)
        except Exception:
            return None

    def decide(self, stock_k: int, decoding: dict[str, object], placeholders: dict[str, int] | None = None) -> int:
        self.stats["steps"] += 1
        if stock_k <= 0 or len(decoding) != 1:
            return stock_k
        rid, tokens = next(iter(decoding.items()))
        st = self._sync(rid, tokens)
        n = len(st.idx)
        c, mlen = st.idx.lookup()
        avail = (n - c) if c >= 0 else 0
        if self._suffix_on:
            suf_m = self._suffix_match_len(tokens, min(stock_k, self.k_max))
            if suf_m > mlen:
                mlen = suf_m
                avail = max(avail, min(stock_k, self.k_max))
        st.next_spec_mlen = mlen

        k_cap = min(stock_k, self.k_max)
        # Override to k=k_max (5) whenever CopyIndex / Session-Ring matches!
        if mlen >= self.copy_min_n and avail >= 2:
            self.last_conf.pop(rid, None)
            self.stats["copy_kmax"] += 1
            return k_cap

        if self.conf_dynk:
            confs = self._pull_inprocess_conf(rid)
            if confs is not None:
                k_hi = min(self.conf_k_max, k_cap)
                k_lo = min(self.conf_k_min, k_hi)
                best_k, _, _ = choose_k_from_confidences(
                    confs,
                    ctx_len=n,
                    k_max=k_hi,
                    k_min=k_lo,
                    base_ms=self.base_ms,
                    delta_1m_ms=self.delta_1m_ms,
                    cal_a=self.cal_a,
                    cal_b=self.cal_b,
                    rho=self.rho,
                    causal_stop=self.causal_stop,
                )
                self.stats["conf_dynk_steps"] += 1
                self.stats["novel_k"][best_k] = self.stats["novel_k"].get(best_k, 0) + 1
                return best_k

        s = self.surv.get(rid) or list(self._PRIOR_S[:self.k_max])
        rho_cur = self.rho
        best_k = min(3, k_cap)
        best_score = -float("inf")
        k_hi = min(self.novel_k_max, k_cap)
        k_lo = min(2 if (n >= 500_000 and not self.conf_dynk) else self.novel_k_min, k_hi)
        for k in range(k_lo, k_hi + 1):
            exp_toks = 1.0 + (sum(s[:k]) if k > 0 else 0.0)
            sc = exp_toks - rho_cur * self._step_ms(k, n)
            if sc > best_score:
                best_score = sc
                best_k = k
        self.stats["novel_k"][best_k] = self.stats["novel_k"].get(best_k, 0) + 1
        return best_k


def install(min_match: int = 3, max_match: int = 32) -> bool:
    global _installed, _orig_update, _orig_update_from_output
    m = mode()
    if m == "off":
        return False
    if _installed:
        return True
    from vllm.v1.core.sched.scheduler import Scheduler
    _orig_update = Scheduler._update_after_schedule
    _orig_update_from_output = Scheduler.update_from_output
    adaptive = (m == "copy")

    def _get_gate(self):
        gate = getattr(self, "_k3_depth_gate", None)
        if gate is None:
            if m == "dspark":
                gate = self._k3_depth_gate = DSparkDepthGate(
                    self.num_spec_tokens,
                    min_match,
                    max_match,
                )
            else:
                gate = self._k3_depth_gate = DepthGate(
                    self.num_spec_tokens,
                    min_match,
                    max_match,
                    adaptive=adaptive,
                    shadow=adaptive,
                    use_output_hook=True,
                )
        return gate

    def _update_after_schedule(self, scheduler_output):
        stock = scheduler_output.num_spec_tokens_to_schedule
        if getattr(self, "num_spec_tokens", 0) > 0:
            gate = _get_gate(self)
            spec_toks = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
            ver: dict[str, tuple[int, int]] = {}
            for rid, drafts in spec_toks.items():
                k_ver = len(drafts) if drafts else 0
                if k_ver > 0:
                    mlen_ver = gate.take_verifying_mlen(rid)
                    if m == "dspark" or mlen_ver > 0:
                        ver[rid] = (k_ver, mlen_ver)
            if ver:
                if len(gate.verifying) >= 16:
                    gate.verifying.pop(next(iter(gate.verifying)))
                gate.verifying[id(scheduler_output)] = ver
            if stock > 0:
                decoding = {}
                placeholders = {}
                for rid, n in scheduler_output.num_scheduled_tokens.items():
                    req = self.requests.get(rid)
                    if req is not None and req.num_computed_tokens + n >= req.num_tokens + req.num_output_placeholders:
                        decoding[rid] = req._all_token_ids
                        placeholders[rid] = int(getattr(req, "num_output_placeholders", 0))
                scheduler_output.num_spec_tokens_to_schedule = gate.decide(stock, decoding, placeholders=placeholders)
        return _orig_update(self, scheduler_output)

    def _update_from_output(self, scheduler_output, model_runner_output):
        gate = getattr(self, "_k3_depth_gate", None)
        pre_reqs: dict[str, object] = {}
        stale_rids: set[str] = set()
        if gate is not None:
            for rid in scheduler_output.num_scheduled_tokens:
                req = self.requests.get(rid)
                if req is None or req.is_finished() or getattr(req, "num_stale_output_tokens", 0) > 0:
                    stale_rids.add(rid)
                else:
                    pre_reqs[rid] = req
        res = _orig_update_from_output(self, scheduler_output, model_runner_output)
        if gate is not None:
            ver_map = gate.verifying.pop(id(scheduler_output), None)
            sampled = getattr(model_runner_output, "sampled_token_ids", None)
            id_to_idx = getattr(model_runner_output, "req_id_to_index", None) or {}
            num_sampled = int(getattr(self, "num_sampled_tokens_per_step", 1))
            out_confs = getattr(model_runner_output, "_k3_dspark_conf", None)
            for rid, req in pre_reqs.items():
                if rid in stale_rids:
                    continue
                if ver_map and rid in ver_map:
                    k_ver, mlen_ver = ver_map[rid]
                    idx = id_to_idx.get(rid)
                    if idx is not None and sampled:
                        gen = sampled[idx]
                        if gen:
                            if m == "dspark":
                                gate.observe_verified_req(rid, mlen_ver, k_ver, len(gen) - num_sampled)
                            else:
                                gate.observe_verified(mlen_ver, k_ver, len(gen) - num_sampled)
                elif m == "dspark":
                    idx = id_to_idx.get(rid)
                    if idx is not None and sampled and sampled[idx]:
                        # k=0 plain decode step: update rolling Dinkelbach rho with 1 token in T_step(0, ctx)
                        gate.update_rho(0, 0, ctx_len=len(req._all_token_ids))
                if m == "dspark" and out_confs and rid in out_confs:
                    gate.observe_confidences(rid, out_confs[rid])
                finished = req.is_finished()
                gate.observe_committed(rid, req._all_token_ids, finished=finished)
                if finished:
                    gate.reqs.pop(rid, None)
        return res

    Scheduler._update_after_schedule = _update_after_schedule
    Scheduler.update_from_output = _update_from_output
    _installed = True
    log.info("[k3-spec] depth gate installed (%s=%s, conf_dynk=%s, media_pad=%d)",
             ENV, m, conf_dynk_enabled() if m == "dspark" else False, MEDIA_PAD_TOKEN_ID)
    return True
