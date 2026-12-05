# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact verification of DETERMINISTIC draft tokens (B22): the reference the engine's rejection sampler is tested against."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Sequence


def greedy_accept(draft: Sequence[int], target_argmax: Sequence[int]) -> tuple[int, list[int]]:
    k = len(draft)
    if len(target_argmax) != k + 1:
        raise ValueError(f"{k} drafts need {k + 1} target rows, got {len(target_argmax)}")
    n = 0
    while n < k and int(target_argmax[n]) == int(draft[n]):
        n += 1
    return n, [int(t) for t in draft[:n]] + [int(target_argmax[n])]


def exact_step_law(prefix: tuple, draft: Sequence[int], cond: Callable[[tuple], dict]) -> dict[tuple, Fraction]:
    law: dict[tuple, Fraction] = {}
    reach = Fraction(1)
    cur = tuple(prefix)
    out: tuple = ()
    for d in draft:
        p = cond(cur)
        pd = p.get(d, Fraction(0))
        if pd < 1:
            for y, py in p.items():
                if y != d and py > 0:
                    key = out + (y,)
                    law[key] = law.get(key, Fraction(0)) + reach * (1 - pd) * (py / (1 - pd))
        reach *= pd
        if reach == 0:
            return law
        cur, out = cur + (d,), out + (d,)
    for y, py in cond(cur).items():
        if py > 0:
            key = out + (y,)
            law[key] = law.get(key, Fraction(0)) + reach * py
    return law


def verify_block(probs, draft, *, greedy: bool, uniforms=None, generator=None):
    import torch
    k = int(draft.shape[0])
    assert probs.shape[0] == k + 1, (probs.shape, k)
    if greedy:
        n, out = greedy_accept(draft.tolist(), probs.argmax(dim=-1).tolist())
        return n, torch.tensor(out, dtype=torch.long)
    if uniforms is None:
        uniforms = torch.rand(k, generator=generator, dtype=torch.float64)
    n = 0
    while n < k and float(uniforms[n]) < float(probs[n, draft[n]]):
        n += 1
    row = probs[n].to(torch.float64).clone()
    if n < k:
        row[draft[n]] = 0.0
    tok = torch.multinomial(row / row.sum(), 1, generator=generator)
    return n, torch.cat([draft[:n].to(torch.long), tok])
