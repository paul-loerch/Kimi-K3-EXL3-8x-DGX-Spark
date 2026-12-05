# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline replay of the copy proposer on a recorded token trace (with optional zero-cost shadow updates)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .depth import DepthPolicy, cost_table
from .propose import CopyIndex


@dataclass
class ReplayStats:
    steps: int = 0
    spec_steps: int = 0
    tokens: int = 0
    drafted: int = 0
    accepted: int = 0
    shadow_obs: int = 0
    ms: float = 0.0
    plain_ms: float = 0.0
    by_k: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.spec_steps / self.steps if self.steps else 0.0

    @property
    def acceptance(self) -> float:
        return self.accepted / self.drafted if self.drafted else 0.0

    @property
    def tokens_per_step(self) -> float:
        return self.tokens / self.steps if self.steps else 0.0

    @property
    def speedup(self) -> float:
        return self.plain_ms / self.ms if self.ms else 1.0

    def as_dict(self) -> dict:
        return dict(steps=self.steps, spec_steps=self.spec_steps, tokens=self.tokens, drafted=self.drafted, accepted=self.accepted,
                    shadow_obs=self.shadow_obs, coverage=round(self.coverage, 4), acceptance=round(self.acceptance, 4),
                    tokens_per_step=round(self.tokens_per_step, 4), model_speedup=round(self.speedup, 4),
                    by_k={k: list(v) for k, v in sorted(self.by_k.items())})


def replay(token_ids, prompt_len: int, *, k_max: int = 3, min_match: int = 3, max_match: int = 32, adaptive: bool = True,
           shadow: bool = True, policy: DepthPolicy | None = None) -> ReplayStats:
    toks = [int(t) for t in token_ids]
    if not 0 < prompt_len <= len(toks):
        raise ValueError(f"prompt_len {prompt_len} outside 1..{len(toks)}")
    idx = CopyIndex(min_match=min_match, max_match=max_match)
    idx.extend(toks[:prompt_len])
    pol = policy or DepthPolicy(k_max=k_max, adaptive=adaptive)
    st = ReplayStats()
    pos, end = prompt_len, len(toks)
    shadow_watches: list[tuple[int, int, tuple[int, ...]]] = []
    while pos < end:
        if shadow_watches:
            keep = []
            for wpos, wmlen, wdraft in shadow_watches:
                check = min(pos - wpos, len(wdraft))
                acc, mism = 0, False
                while acc < check:
                    if toks[wpos + acc] != wdraft[acc]:
                        mism = True
                        break
                    acc += 1
                if mism or check >= len(wdraft):
                    pol.update(wmlen, len(wdraft), acc)
                    st.shadow_obs += 1
                else:
                    keep.append((wpos, wmlen, wdraft))
            shadow_watches = keep
        cost = cost_table(pos)
        c, mlen = idx.lookup()
        avail = (len(idx) - c) if c >= 0 else 0
        k = min(pol.choose(mlen, pos, avail), max(0, end - pos - 1))
        draft = idx.propose(k)[0] if k > 0 else []
        k = len(draft)
        n = 0
        while n < k and draft[n] == toks[pos + n]:
            n += 1
        emitted = toks[pos: pos + n + 1]
        if k == 0 and shadow and adaptive and c >= 0 and mlen > 0:
            cand = idx.propose(min(k_max, end - pos))[0]
            if cand:
                shadow_watches.append((pos, mlen, tuple(cand)))
        idx.extend(emitted)
        pos += len(emitted)
        st.steps += 1
        st.tokens += len(emitted)
        st.ms += cost[k]
        st.plain_ms += cost[0] * len(emitted)
        if k:
            st.spec_steps += 1
            st.drafted += k
            st.accepted += n
            pol.update(mlen, k, n)
            e = st.by_k.setdefault(k, [0, 0])
            e[0] += 1
            e[1] += n
    return st


def main(argv=None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="copy-proposer replay over recorded traces")
    ap.add_argument("trace")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--min-match", type=int, default=3)
    ap.add_argument("--fixed", action="store_true")
    ap.add_argument("--no-shadow", action="store_true")
    a = ap.parse_args(argv)
    with open(a.trace) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ids = list(rec["prompt_ids"]) + list(rec["output_ids"])
            st = replay(ids, len(rec["prompt_ids"]), k_max=a.k, min_match=a.min_match,
                        adaptive=not a.fixed, shadow=not a.no_shadow)
            print(json.dumps(dict(id=rec.get("id"), context=len(rec["prompt_ids"]), **st.as_dict())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
