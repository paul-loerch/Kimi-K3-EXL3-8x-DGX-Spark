# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the engine should report as cached prompt tokens (usage.prompt_tokens_details.cached_tokens) for the turns of a growing session.
Derived from the stock scheduler code and verified against it by tests/sim_cache/check_tail.py. Used by the Tuesday gates to flag a cache that
behaves differently from the design (a wrong number is a finding: wrong hash chain, replay broken, snapshot lost, or an engine change)."""
from __future__ import annotations

from .core import BLOCK


def tail_boundary(total_tokens: int, hb: int = BLOCK) -> int:
    """End-of-response snapshot position with sched_patch: the engine has processed total-1 tokens (the final sampled token is never fed)."""
    return max(0, (total_tokens - 1) // hb * hb)


def replay_boundary(prompt_tokens: int, hb: int = BLOCK) -> int:
    """Prompt snapshot position every request leaves (stock): a resend recomputes the last token, so floor((n - 1) / hb) * hb."""
    return max(0, (prompt_tokens - 1) // hb * hb)


def expected_hit(prompt_len: int, lcp: int, prev_prompt_len: int, prev_total: int, *, tail_patch: bool = True, grid: int = 0,
                 extra_boundaries: tuple = (), hb: int = BLOCK) -> int:
    """Largest snapshot position <= min(lcp, prompt_len - 1) that exists for BOTH cache kinds.

    lcp: tokens this prompt shares with the previous request's prompt + response (the ledger makes it prev_total for an append);
    prev_prompt_len / prev_total: sizes of the previous request's prompt and prompt + response."""
    limit = min(lcp, prompt_len - 1)
    cands = [replay_boundary(prev_prompt_len, hb)]
    if tail_patch:
        cands.append(tail_boundary(prev_total, hb))
    if grid:
        cands.extend(range(grid, limit + 1, grid))
    cands.extend(extra_boundaries)
    ok = [c for c in cands if c <= limit]
    return max(ok) if ok else 0


def snapshot_cost_blocks(context_tokens: int, grid: int, kda_groups: int = 3, tails_kept: int = 4, recent_replay: int = 8) -> int:
    """Block ids (of the shared pool, 20.25 MiB each per rank) held by evictable KDA snapshots at a given context length."""
    grid_n = (context_tokens // grid) if grid else 0
    return kda_groups * (grid_n + tails_kept + recent_replay)
