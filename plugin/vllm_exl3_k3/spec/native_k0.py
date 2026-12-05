# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in native fused KDA decode on k=0 steps under RecoverSSM (K3_SPEC_NATIVE_K0=1; default OFF).

Why this exists (measured 2026-11-24 on 8x GB10 at 1M):
  vLLM 0.32's `is_fused_kda_decode_supported` disables `ops.fused_kda_decode` whenever `num_spec != 0`,
  and `KimiK3KDAMetadataBuilder.build` routes `num_decode_draft_tokens_cpu >= 0` (including k=0 plain
  decode steps under DepthGate!) onto the unfused Triton speculative KDA path across all 68 KDA layers,
  costing +3.9..4.5 ms/step (-6..7%) on every plain decode token and shifting k=0 logits by 0.025..0.048.

Why RecoverSSM makes k=0 native fused KDA mathematically exact:
  After every k>0 verify step, `RecoverSSMState.commit_step` immediately folds the accepted tokens back
  into slot 0 (`conv_state[slot_0]` and `recurrent_state[slot_0]`), updates `_mamba_state_idx_gpu`, and
  resets `num_accepted_tokens_gpu = 1`. Therefore, whenever a batch has NO draft tokens
  (`not (num_decode_draft_tokens_cpu > 0).any()`), every decode row already holds its exact committed
  state in slot 0 and can legally run `ops.fused_kda_decode` in the M=1 CUDA graph — bit-identical to
  non-speculative serving (`g40`), while k>0 verify steps stay on stock RecoverSSM.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.k3.spec")
ENV = "K3_SPEC_NATIVE_K0"
_installed = False
_orig_is_supported = None
_orig_kda_build = None
_orig_fused_kda_decode = None


def enabled() -> bool:
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "on", "yes")


def install() -> bool:
    global _installed, _orig_is_supported, _orig_kda_build, _orig_fused_kda_decode
    if not enabled():
        return False
    if _installed:
        return True

    from vllm import _custom_ops as ops
    from vllm.models.kimi_k3.nvidia import kda, kda_metadata

    _orig_is_supported = kda.is_fused_kda_decode_supported
    _orig_kda_build = kda_metadata.KimiK3KDAMetadataBuilder.build
    _orig_fused_kda_decode = ops.fused_kda_decode

    def _fused_kda_decode_wrapper(*args, **kwargs):
        # Under RecoverSSM (num_spec > 0), conv_state has width (conv_width - 1 + num_spec) = 6,
        # with the committed 3-token history compacted into [..., :3] by _compact_conv_state_kernel.
        # Slice a zero-copy view [..., :3] for ops.fused_kda_decode on k=0 steps.
        if "conv_state" in kwargs and kwargs["conv_state"] is not None and kwargs["conv_state"].shape[-1] > 3:
            kwargs = dict(kwargs)
            kwargs["conv_state"] = kwargs["conv_state"][..., :3]
        return _orig_fused_kda_decode(*args, **kwargs)

    def _is_supported_wrapper(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
    ) -> bool:
        return _orig_is_supported(
            num_heads,
            head_dim,
            conv_width,
            0,  # allow native ops.fused_kda_decode allocation/loading for k=0 batches
            input_dtype,
            conv_state_dtype,
            recurrent_state_dtype,
        )

    def _kda_build_wrapper(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        fast_build: bool = False,
    ):
        if (
            getattr(self, "use_recoverssm", False)
            and num_decode_draft_tokens_cpu is not None
            and not bool((num_decode_draft_tokens_cpu > 0).any().item())
        ):
            # Pure non-draft batch (k=0 plain decode, M=1 CUDA graph capture, or prefill):
            # RecoverSSM already committed the previous step into slot 0 -> run exact native KDA path.
            return _orig_kda_build(
                self,
                common_prefix_len,
                common_attn_metadata,
                num_accepted_tokens=None,
                num_decode_draft_tokens_cpu=None,
                fast_build=fast_build,
            )
        return _orig_kda_build(
            self,
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
        )

    ops.fused_kda_decode = _fused_kda_decode_wrapper
    kda.ops.fused_kda_decode = _fused_kda_decode_wrapper
    kda.is_fused_kda_decode_supported = _is_supported_wrapper
    kda_metadata.KimiK3KDAMetadataBuilder.build = _kda_build_wrapper
    _installed = True
    log.info(
        "[k3-spec] native fused KDA decode enabled for k=0 steps under RecoverSSM (%s=1, zero-copy conv_state[:3])",
        ENV,
    )
    return True
