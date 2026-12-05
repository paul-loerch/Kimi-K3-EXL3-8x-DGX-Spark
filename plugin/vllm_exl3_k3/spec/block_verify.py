# SPDX-License-Identifier: AGPL-3.0-or-later
"""B46: Opt-in Exact Block Verification (Sun et al., arXiv:2403.10444 Algorithm 2).

Opt-in: `K3_SPEC_BLOCK_VERIFY=1` (default `0` = stock Leviathan token-wise rejection sampling).

Why:
  Standard Leviathan et al. token-by-token rejection sampling rejects independently at each step i
  whenever u_i > p_i(x_i) / q_i(x_i), discarding prefix probability surplus accumulated earlier in
  the block. Sun et al. (2024) Algorithm 2 tracks the clamped cumulative block ratio
  `rho_i = min(1, prod_{j<=i} p_j(x_j) / q_j(x_j))` and computes exact look-ahead acceptance
  thresholds `h_i = Z_{i+1} / (Z_{i+1} + 1 - rho_i)` (where `Z_{i+1} = sum_v max(rho_i p_{i+1}(v) - q_{i+1}(v), 0)`),
  taking the largest accepted prefix `tau` and sampling the bonus token from the exact residual
  `max(rho_{tau-1} p_tau - q_tau, 0) / Z_tau`. This strictly increases expected accepted length at
  T > 0 while remaining 100% mathematically lossless (TVD = 0 against exact autoregressive sampling).

Implementation:
  vLLM's native Triton `rejection_sample(..., use_block_verification=True)` in
  `vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils` already implements Sun et al. Algorithm 2
  in a fused GPU kernel (including exact `-1` masked-draft handling for `K3_SPEC_MASKED_VERIFY=1`).
  When `K3_SPEC_BLOCK_VERIFY=1`, this hook activates `self.use_block_verification = True` inside
  `RejectionSampler.__init__` without requiring engine CLI changes.
"""
from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence

import torch

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_SPEC_BLOCK_VERIFY"
_installed = False
_orig_rs_init = None


def enabled() -> bool:
    v = os.environ.get(ENV, "0").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 0, 1")


def block_verify_chain_reference(
    target_probs: torch.Tensor,  # [K + 1, V] fp64/fp32 (target_probs[i] = p(. | x_<i))
    draft_probs: torch.Tensor,   # [K, V] fp64/fp32 (draft_probs[i] = q(. | x_<i))
    draft_tokens: Sequence[int], # [K] token ids (invalid / masked entries < 0 stop chain)
    generator: torch.Generator | None = None,
) -> tuple[int, int]:
    """Exact pure-PyTorch reference of Sun et al. (arXiv:2403.10444) Algorithm 2.

    Matches `vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils` (`use_block_verification=True`)
    equation-for-equation. Returns `(num_accepted_drafts, bonus_token_id)` whose emitted sequence
    `draft_tokens[:num_accepted_drafts] + [bonus_token_id]` is 100% lossless (TVD = 0).
    """
    p = target_probs.to(dtype=torch.float64)
    q = draft_probs.to(dtype=torch.float64)
    k_eff = 0
    for tok in draft_tokens:
        if int(tok) < 0:
            break
        k_eff += 1

    if k_eff == 0:
        bonus = int(torch.multinomial(p[0], 1, generator=generator).item())
        return 0, bonus

    # 1. Clamped cumulative joint ratio rho[i] = min(1, rho[i-1] * p_i(x_i) / q_i(x_i))
    rho = [0.0] * k_eff
    log_p = 0.0
    for i in range(k_eff):
        xi = int(draft_tokens[i])
        pi = float(p[i, xi].item())
        qi = float(q[i, xi].item())
        if pi <= 0.0 or qi <= 0.0:
            log_p = -float("inf")
        else:
            log_p = min(log_p + math.log(pi) - math.log(qi), 0.0)
        rho[i] = 0.0 if math.isinf(log_p) else math.exp(log_p)

    # 2. Look-ahead residual mass Z[i] = sum_v max(rho[i-1] * p_i(v) - q_i(v), 0) for i = 1..k_eff-1
    res_vecs: list[torch.Tensor] = [torch.clamp(p[0] - q[0], min=0.0)]
    z_mass: list[float] = [float(res_vecs[0].sum().item())]
    for i in range(1, k_eff):
        rv = torch.clamp(rho[i - 1] * p[i] - q[i], min=0.0)
        res_vecs.append(rv)
        z_mass.append(float(rv.sum().item()))

    # 3. Forward scan accepting the LARGEST i+1 passing u_i <= h_i
    tau = 0
    u_vals = torch.rand((k_eff,), dtype=torch.float64, generator=generator, device=p.device)
    for i in range(k_eff):
        if i < k_eff - 1:
            z_next = z_mass[i + 1]
            denom = z_next + 1.0 - rho[i]
            h = (z_next / denom) if denom > 0.0 else 1.0
        else:
            h = rho[i]
        if float(u_vals[i].item()) <= h:
            tau = i + 1

    # 4. Bonus / recovery token at position tau
    if tau == k_eff:
        bonus = int(torch.multinomial(p[k_eff], 1, generator=generator).item())
    else:
        rv = res_vecs[tau]
        z = float(rv.sum().item())
        if z > 1e-15:
            bonus = int(torch.multinomial(rv / z, 1, generator=generator).item())
        else:
            bonus = int(torch.multinomial(p[tau], 1, generator=generator).item())
    return tau, bonus


def install() -> bool:
    """Enable vLLM's native Triton Sun et al. Algorithm 2 block verification when K3_SPEC_BLOCK_VERIFY=1."""
    global _installed, _orig_rs_init
    if not enabled():
        return False
    if _installed:
        return True
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as rs_mod

    _orig_rs_init = rs_mod.RejectionSampler.__init__

    def _wrapped_rs_init(self, sampler, spec_config, device, *, watermark_key=None):
        _orig_rs_init(self, sampler, spec_config, device, watermark_key=watermark_key)
        method = getattr(spec_config, "rejection_sample_method", None)
        if method in ("standard", "block", None):
            self.use_block_verification = True
            log.info("[k3-spec] RejectionSampler: enabled exact Sun et al. Algorithm 2 block verification (%s=1)", ENV)

    rs_mod.RejectionSampler.__init__ = _wrapped_rs_init
    _installed = True
    log.info("[k3-spec] installed exact block verification hook (%s=1)", ENV)
    return True
