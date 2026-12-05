# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session copy / n-gram proposer (B22 patch P1): draft tokens without a drafter model and without GPU memory."""
from __future__ import annotations

import numpy as np

_MIX = np.uint64(0x9E3779B97F4A7C15)
_MASK = (1 << 64) - 1


def _key_scalar(toks) -> int:
    h = 0
    for t in toks:
        h = ((h ^ (int(t) + 1)) * 0x9E3779B97F4A7C15) & _MASK
    return h


def _keys_bulk(arr: np.ndarray, n: int) -> np.ndarray:
    m = len(arr) - n + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = (h ^ (arr[j:j + m].astype(np.uint64) + np.uint64(1))) * _MIX
    return h


class CopyIndex:
    def __init__(self, min_match: int = 3, max_match: int = 32, candidates: int = 8):
        if not (1 <= min_match <= max_match):
            raise ValueError(f"need 1 <= min_match <= max_match, got {min_match}, {max_match}")
        self.n = int(min_match)
        self.max_match = int(max_match)
        self.cand = int(candidates)
        self._tok = np.empty(1024, dtype=np.int32)
        self._len = 0
        self._bulk_keys = np.empty(0, dtype=np.uint64)
        self._bulk_pos = np.empty(0, dtype=np.int32)
        self._recent: dict[int, list[int]] = {}
        self._indexed = 0

    def __len__(self) -> int:
        return self._len

    @property
    def tokens(self) -> np.ndarray:
        return self._tok[: self._len]

    def nbytes(self) -> int:
        return int(self._tok.nbytes + self._bulk_keys.nbytes + self._bulk_pos.nbytes) + 120 * len(self._recent)

    def _reserve(self, extra: int) -> None:
        need = self._len + extra
        if need > len(self._tok):
            new = np.empty(max(need, 2 * len(self._tok)), dtype=np.int32)
            new[: self._len] = self._tok[: self._len]
            self._tok = new

    def extend(self, toks) -> None:
        toks = np.asarray(toks, dtype=np.int32).reshape(-1)
        if toks.size == 0:
            return
        self._reserve(toks.size)
        self._tok[self._len: self._len + toks.size] = toks
        self._len += toks.size
        if self._indexed == 0 and not self._recent and self._len - self.n > 256:
            self._index_bulk()
        else:
            self._index_incremental()

    def append(self, tok: int) -> None:
        self._reserve(1)
        self._tok[self._len] = tok
        self._len += 1
        self._index_incremental()

    def truncate(self, length: int) -> None:
        if length >= self._len:
            return
        if length < 0:
            raise ValueError(length)
        self._len = length
        first_bad = max(length, self.n)
        if self._indexed > first_bad:
            for key in list(self._recent):
                kept = [c for c in self._recent[key] if c < first_bad]
                if kept:
                    self._recent[key] = kept
                else:
                    del self._recent[key]
            if len(self._bulk_pos) and int(self._bulk_pos.max(initial=0)) >= first_bad:
                keep = self._bulk_pos < first_bad
                self._bulk_keys, self._bulk_pos = self._bulk_keys[keep], self._bulk_pos[keep]
            self._indexed = first_bad

    def _index_bulk(self) -> None:
        n, L = self.n, self._len
        keys = _keys_bulk(self._tok[: L - 1], n)
        pos = np.arange(n, L, dtype=np.int32)
        order = np.argsort(keys, kind="stable")
        self._bulk_keys, self._bulk_pos = keys[order], pos[order]
        self._indexed = L

    def _index_incremental(self) -> None:
        n = self.n
        start = max(self._indexed, n)
        for c in range(start, self._len):
            self._recent.setdefault(_key_scalar(self._tok[c - n: c]), []).append(c)
        self._indexed = max(self._indexed, self._len)

    def _candidates(self, key: int) -> list[int]:
        out = list(self._recent.get(key, ())[-self.cand:])
        if len(out) < self.cand and len(self._bulk_keys):
            k = np.uint64(key)
            lo = int(np.searchsorted(self._bulk_keys, k, side="left"))
            hi = int(np.searchsorted(self._bulk_keys, k, side="right"))
            if hi > lo:
                take = self.cand - len(out)
                out = [int(c) for c in self._bulk_pos[max(lo, hi - take): hi]] + out
        return out

    def _match_len(self, c: int) -> int:
        L, t = self._len, self._tok
        m, cap = 0, min(self.max_match, c)
        while m < cap and t[c - 1 - m] == t[L - 1 - m]:
            m += 1
        return m

    def lookup(self) -> tuple[int, int]:
        L, n = self._len, self.n
        if L <= n:
            return -1, 0
        best_c, best_m = -1, 0
        for c in self._candidates(_key_scalar(self._tok[L - n: L])):
            if c >= L:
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
        return [int(x) for x in self._tok[c: min(c + k, self._len)]], m


def propose_bruteforce(tokens, k: int, min_match: int, max_match: int) -> tuple[list[int], int]:
    toks = [int(t) for t in tokens]
    L = len(toks)
    best_c, best_m = -1, 0
    for c in range(min_match, L):
        m = 0
        while m < min(max_match, c) and toks[c - 1 - m] == toks[L - 1 - m]:
            m += 1
        if m >= min_match and (m > best_m or (m == best_m and c > best_c)):
            best_c, best_m = c, m
    if best_c < 0 or k <= 0:
        return [], 0
    return toks[best_c: best_c + k], best_m
