# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in exact speculative decoding support (K3_SPEC; default OFF = release behaviour, nothing imported/rebound).

    K3_SPEC unset / 0 / off       nothing changes (register_all() only calls mode() and returns)
    K3_SPEC=ngram                 unblock verify steps for proposals without a drafter model (engine `--speculative-config`
                                  method ngram on the V2 runner); needs K3_MLA_DECODE=k3
    K3_SPEC_K=1..5                draft tokens per step the plugin prepares for (default 3; must equal num_speculative_tokens)
    K3_SPEC_DEPTH=copy|onmatch    engine-core depth gate (sched_depth.py): verify width 0 outside copy runs;
                                  'copy' = adaptive online DepthPolicy with zero-cost shadow bucket updates;
                                  'onmatch' = stateless match-length gate (verify whenever match_len >= min_match)
    K3_SPEC_FORCE_REJECT=j|cycle  TEST hook (force_reject.py): a wrong draft at position j of every step; never in serving
    K3_SPEC_CHECK=1               eager extent self-check of every DCP verify call outside graph capture (bring-up only)

KDA state rollback: supports BOTH native RecoverSSM (`--use-replayssm --mamba-backend triton`, 25.9 MiB/rank at k=3,
fp32 recurrent state, no extra KV blocks) AND stock multi-slot blocks (+18 KV block ids for 2 speculating seqs).
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_SPEC"
ENV_K = "K3_SPEC_K"
ENV_CHECK = "K3_SPEC_CHECK"
MAX_K = 5
_installed = False
_orig_builder_init = None
_validated = False


def mode() -> str:
    v = os.environ.get(ENV, "").strip().lower()
    if v in ("", "0", "off"):
        return "off"
    if v == "ngram":
        return "ngram"
    if v == "dspark":
        return "dspark"
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 'ngram' or unset / 'off'")


def spec_k() -> int:
    raw = os.environ.get(ENV_K, "3").strip()
    try:
        k = int(raw)
    except ValueError:
        raise RuntimeError(f"{ENV_K}={raw!r}: an integer 1..{MAX_K} is required") from None
    if not 1 <= k <= MAX_K:
        raise RuntimeError(f"{ENV_K}={k}: allowed range is 1..{MAX_K} (the MoE decode path takes 16 rows, the MLA kernel is tested to 4 rows per launch)")
    return k


def check_enabled() -> bool:
    return os.environ.get(ENV_CHECK, "").strip() == "1"


def capture_sizes(k: int, max_num_seqs: int = 8, moe_rows: int = 16) -> list[int]:
    q = 1 + k
    return [b * q for b in range(1, max_num_seqs + 1) if b * q <= moe_rows]


def validate_engine_config(vllm_config) -> list[str]:
    """Problems that would make a speculative boot wrong or slow; empty list = consistent. Pure attribute reads (CPU-tested with fakes)."""
    problems = []
    sc = getattr(vllm_config, "speculative_config", None)
    k = spec_k()
    if sc is None:
        problems.append(f"{ENV}={mode()} but the engine has no --speculative-config")
        return problems
    if getattr(sc, "method", None) not in ("ngram", "ngram_gpu"):
        problems.append(f"speculative method {getattr(sc, 'method', None)!r}: this build prepares for 'ngram' only")
    if getattr(sc, "num_speculative_tokens", None) != k:
        problems.append(f"num_speculative_tokens={getattr(sc, 'num_speculative_tokens', None)} != {ENV_K}={k}")
    if getattr(sc, "rejection_sample_method", "standard") not in ("standard", "block", None):
        problems.append(f"rejection_sample_method={sc.rejection_sample_method!r} is not distribution-exact; only 'standard' or 'block' may serve")
    if not getattr(vllm_config, "use_v2_model_runner", True):
        problems.append("the V1 model runner would run: K3 state rollback (MambaHybridModelState / RecoverSSM) is a V2-runner path")
    cc = getattr(vllm_config, "cache_config", None)
    if cc is not None and getattr(cc, "use_replayssm", False):
        mc = getattr(vllm_config, "mamba_config", None)
        mb = getattr(mc, "backend", None)
        mb_str = str(getattr(mb, "value", mb)).lower() if mb is not None else ""
        if mb is not None and mb_str != "triton":
            problems.append(f"--use-replayssm with KDA RecoverSSM requires --mamba-backend triton (got {mb!r})")
    sizes = list(getattr(getattr(vllm_config, "compilation_config", None), "cudagraph_capture_sizes", None) or [])
    max_seqs = getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 8)
    want = capture_sizes(k, max_seqs)
    from . import sched_depth
    sched = getattr(sc, "num_speculative_tokens_per_batch_size", None)
    if sched_depth.mode() in ("copy", "onmatch", "dspark"):
        if not sched:
            problems.append(f"{sched_depth.ENV}={sched_depth.mode()} needs num_speculative_tokens_per_batch_size (graphs for width 1 and {1 + k}), "
                            f"e.g. [[1,1,{k}],[2,{max_seqs},0]]")
        elif {int(e[2]) for e in sched} - {0, k}:
            problems.append(f"num_speculative_tokens_per_batch_size={sched}: only the widths 0 and {k} are prepared for")
        want = sorted(set(range(1, max_seqs + 1)) | set(want))
    elif sched and any(int(e[2]) == 0 for e in sched):
        want = sorted(set(range(1, max_seqs + 1)) | set(want))
    if sizes and not set(want).issubset(set(sizes)):
        problems.append(f"cudagraph_capture_sizes={sizes}: this configuration needs {want}")
    return problems


def _builder_init(self, kv_cache_spec, layer_names, vllm_config, device):
    from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadataBuilder
    from vllm.v1.attention.backends.mla import triton_mla
    MLACommonMetadataBuilder.__init__(self, kv_cache_spec, layer_names, vllm_config, device, supports_dcp_with_varlen=True)
    self.supports_draft_decode_metadata_update = self.dcp_world_size == 1
    rows_per_seq = 1 if self.dcp_world_size > 1 else self.reorder_batch_threshold
    triton_mla._reserve_attn_logits_workspace(vllm_config, vllm_config.scheduler_config.max_num_seqs * rows_per_seq,
                                              self.num_heads * self.dcp_world_size, self.mla_dims.kv_lora_rank)
    global _validated
    if not _validated:
        _validated = True
        for problem in validate_engine_config(vllm_config):
            log.error("[k3-spec] configuration problem: %s", problem)
        cc = getattr(vllm_config, "cache_config", None)
        kda_mode = "RecoverSSM (triton, fp32 state)" if (cc is not None and getattr(cc, "use_kda_recoverssm", False)) else "multi-slot KV blocks"
        log.info("[k3-spec] KDA speculative state mode: %s", kda_mode)
    log.info("[k3-spec] MLA builder: reorder_batch_threshold=%s dcp=%s (verify blocks are decodes; workspace rows %d)",
             self.reorder_batch_threshold, self.dcp_world_size, vllm_config.scheduler_config.max_num_seqs * rows_per_seq)


def install() -> bool:
    global _installed, _orig_builder_init
    if mode() == "off":
        return False
    if _installed:
        return True
    spec_k()
    from .. import mla_decode
    if mla_decode.mode() not in ("k3", "sm121"):
        raise RuntimeError(f"{ENV}={mode()} needs {mla_decode.ENV}=k3: the stock TRITON_MLA decode cannot verify a multi-token block under DCP")
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAMetadataBuilder
    _orig_builder_init = TritonMLAMetadataBuilder.__init__
    TritonMLAMetadataBuilder.__init__ = _builder_init
    mla_decode.enable_spec(check=check_enabled())
    from . import block_verify, force_reject, masked_verify, native_k0, sched_depth, suffix_proposer, tree_verify
    force_reject.install(spec_k())
    sched_depth.install()
    native_k0.install()
    suffix_proposer.install()
    masked_verify.install()                         # K3_SPEC_MASKED_VERIFY=1|chain|causal|auto|fixed:<c> (default off)
    block_verify.install()                          # K3_SPEC_BLOCK_VERIFY=1 (Sun et al. Alg. 2, default off)
    if tree_verify.enabled():
        raise RuntimeError(
            "K3_SPEC_TREE=1 is not yet wired into live MLA tree KV-slot commit; "
            "use K3_KDA_VERIFY_SM121=1 + K3_SPEC_BLOCK_VERIFY=1 + K3_SPEC_SUFFIX_HYBRID=1 for live serving "
            "(KDA tree verify & spec.tree_verify offline verifier are ready for Stage-2 MLA tree integration)"
        )
    if mode() == "dspark":
        if os.environ.get("K3_DSPARK_V3", "1").strip().lower() not in ("0", "false", "off"):
            from . import dspark_ring_v3
            dspark_ring_v3.install()
        else:
            from . import dspark_ring
            dspark_ring.install()
    _installed = True
    log.info("[k3-spec] speculative verify support installed (%s=%s, k=%d, depth=%s, native_k0=%s, suffix=%s, block_verify=%s): MLA builder DCP verify-as-decode, split verify launches",
             ENV, mode(), spec_k(), sched_depth.mode(), native_k0.enabled(), suffix_proposer.enabled(), block_verify.enabled())
    return True
