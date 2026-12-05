# SPDX-License-Identifier: AGPL-3.0-or-later
"""Depth policy (B22 patch P5 + shadow-update recovery + 1M g40-anchored step costs).

With prefix survival s_j = P(the first j drafts are all accepted) and step cost C_k (ms for k drafts, i.e.
M = k + 1 rows), choose k maximising R_k = (1 + s_1 + ... + s_k) / C_k, and take k = 0 (plain decode) when
no k beats 1 / C_0.

Upgrade over initial B22 policy (REPLAY-rc0.md:243 closed-bucket latch fix):
  `shadow_update(match_len, proposed, committed)` lets the scheduler train a CLOSED bucket (k = 0) at ZERO
  GPU cost by comparing the candidate continuation that WOULD have been drafted against the actual newly
  committed tokens. Because the update reads committed tokens only, exactness (accept.py) is unaffected.
"""
from __future__ import annotations

from typing import Sequence

# ms per step, M = 1 + k rows (k = 0..5).
# Anchored to measured g40 8k plain decode (62.0 ms, fuse2 + pinned EXLLAMAV3_TUNE_CACHE, 2026-11-24) and
# k3-mla REPORT.md measured M=1/2/4 MLA scaling to 1M context (125k local tokens/rank).
# Replace with on-node measured verify-step timings once GPU step G4 runs.
_COST = {
    8_000: (62.0, 80.8, 91.6, 102.0, 112.5, 123.0),
    128_000: (64.7, 85.0, 99.5, 109.8, 123.1, 134.9),
    480_000: (72.0, 98.2, 125.2, 135.5, 156.1, 173.9),
    1_000_000: (79.5, 112.8, 151.6, 166.1, 195.8, 222.5),
}


def cost_table(context_tokens: int) -> tuple[float, ...]:
    """Linear interpolation over context between the modelled points (clamped at both ends)."""
    pts = sorted(_COST)
    if context_tokens <= pts[0]:
        return _COST[pts[0]]
    if context_tokens >= pts[-1]:
        return _COST[pts[-1]]
    for lo, hi in zip(pts, pts[1:]):
        if lo <= context_tokens <= hi:
            w = (context_tokens - lo) / (hi - lo)
            return tuple(a + (b - a) * w for a, b in zip(_COST[lo], _COST[hi]))
    raise AssertionError


def bucket_of(match_len: int) -> int:
    return 0 if match_len < 4 else 1 if match_len < 8 else 2 if match_len < 16 else 3


class DepthPolicy:
    def __init__(self, k_max: int = 3, prior_accept: float = 0.7, decay: float = 0.98, prior_weight: float = 8.0, adaptive: bool = True):
        if not 1 <= k_max <= 5:
            raise ValueError(f"k_max must be 1..5, got {k_max}")
        self.k_max, self.decay, self.adaptive = k_max, decay, adaptive
        self._reach = [[prior_weight] * k_max for _ in range(4)]
        self._acc = [[prior_weight * prior_accept] * k_max for _ in range(4)]

    def survival(self, bucket: int) -> list[float]:
        """s_1..s_kmax: product of the conditional acceptance estimates."""
        s, out = 1.0, []
        for j in range(self.k_max):
            s *= self._acc[bucket][j] / self._reach[bucket][j]
            out.append(s)
        return out

    def choose(self, match_len: int, context_tokens: int, available: int | None = None, fixed_k: int | None = None) -> int:
        """k in 0..k_max. `available` caps the drafts the proposer can supply (known from positions, not content).
        When `fixed_k` is set (binary engine gate verifying either 0 or fixed_k), compare R_{fixed_k} directly against
        1 / C_0 so an intermediate k (e.g. k=1 profitable at p=0.45) never triggers a wider unprofitable fixed_k=3 step."""
        cap = self.k_max if available is None else min(self.k_max, max(0, available))
        if match_len <= 0 or cap == 0:
            return 0
        if fixed_k is not None:
            fk = min(max(1, int(fixed_k)), self.k_max)
            if not self.adaptive:
                return fk
            cost = cost_table(context_tokens)
            s = self.survival(bucket_of(match_len))
            tok = 1.0 + sum(s[: min(fk, cap)])
            return fk if (tok / cost[fk]) > (1.0 / cost[0]) else 0
        if not self.adaptive:
            return cap
        cost = cost_table(context_tokens)
        s = self.survival(bucket_of(match_len))
        best_k, best_r, tok = 0, 1.0 / cost[0], 1.0
        for k in range(1, cap + 1):
            tok += s[k - 1]
            r = tok / cost[k]
            if r > best_r:
                best_k, best_r = k, r
        return best_k

    def update(self, match_len: int, k: int, accepted: int) -> None:
        """Outcome of a step that verified k drafts and accepted the first `accepted`."""
        if k <= 0:
            return
        if not 0 <= accepted <= k:
            raise ValueError((k, accepted))
        b = bucket_of(match_len)
        for j in range(min(k, self.k_max)):
            if j > accepted:
                break
            self._reach[b][j] = self._reach[b][j] * self.decay + 1.0
            self._acc[b][j] = self._acc[b][j] * self.decay + (1.0 if j < accepted else 0.0)

    def shadow_update(self, match_len: int, proposed: Sequence[int], committed: Sequence[int]) -> int:
        """Zero-cost shadow observation for a closed bucket (k = 0): compare the candidate draft tokens
        that WOULD have been proposed against the actual newly committed token(s), updating positions up to
        min(len(proposed), len(committed), k_max). Returns the number of shadow-accepted prefix tokens."""
        k_obs = min(len(proposed), len(committed), self.k_max)
        if k_obs <= 0 or match_len <= 0:
            return 0
        acc = 0
        while acc < k_obs and int(proposed[acc]) == int(committed[acc]):
            acc += 1
        self.update(match_len, k_obs, acc)
        return acc
