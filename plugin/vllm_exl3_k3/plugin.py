# SPDX-License-Identifier: AGPL-3.0-or-later
"""Entry point body: registers the quantization config, the model loader and the model classes in the current process."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("vllm.k3")
_done = False


def register_all() -> None:
    global _done
    if _done:
        return
    _done = True
    from . import fingerprint
    problems = fingerprint.check()
    if problems and os.environ.get("K3_ALLOW_OTHER_IMAGE") != "1":
        raise RuntimeError("vllm_exl3_k3 was written and tested against one exact vLLM build; this process differs:\n  " + "\n  ".join(problems)
                           + "\nSet K3_ALLOW_OTHER_IMAGE=1 to run anyway (at your own risk).")
    from vllm import ModelRegistry
    from . import config, loader  # noqa: F401  (import registers "exl3" and "k3pack")
    ModelRegistry.register_model("KimiLinearForCausalLM", "vllm_exl3_k3.model:Exl3KimiLinearForCausalLM")
    ModelRegistry.register_model("KimiK3ForConditionalGeneration", "vllm_exl3_k3.model:Exl3KimiK3ForConditionalGeneration")
    try:
        from . import sched_patch
        sched_patch.install()                       # engine-core side: reusable KDA/MLA state at the end of every response (K3_TAIL_SNAPSHOT=0 disables)
    except Exception:                               # noqa: BLE001
        log.exception("sched_patch (end-of-response snapshots) not installed")
    try:
        from . import reasoning_alias
        reasoning_alias.install()                   # API-server side: assistant reasoning_content accepted as reasoning (K3_REASONING_ALIAS=0 disables)
    except Exception:                               # noqa: BLE001
        log.exception("reasoning_alias (reasoning_content -> reasoning) not installed")
    from . import mla_decode
    mla_decode.install()                            # K3_MLA_DECODE=k3: K3 MLA decode kernel (default off: stock TRITON_MLA); bad value -> refuse
    from . import mla_prefill
    mla_prefill.install()                           # K3_MLA_PREFILL=k3: native unpadded QK192/V128 Triton prefill (default off); bad value -> refuse
    from . import collprof
    collprof.install()                              # K3_COLL_PROF=<dir>: dumps of the two-shot runtime's counters (default off)
    from . import mem1m
    mem1m.install()                                 # K3_MEM1M=1: lean DCP context slabs for long cached contexts (default off); bad value -> refuse
    from . import mem1m_pipe
    mem1m_pipe.install()                            # K3_MEM1M_PIPE=1: 2-stream double-buffered 1M slab pipelining (+22.8 MiB, bit-exact, default off)
    from . import spec
    if spec.mode() != "off":                        # K3_SPEC=ngram: exact speculative verify support (default off); bad value -> refuse
        spec.install()
    from . import vision_cap
    vision_cap.install()                            # K3_VISION_IN_PATCH_LIMIT (default 8192 -> <=~2048 vis tok/img; 0/off disables)
    from . import attn_res
    if attn_res.enabled():                          # K3_ATTN_RES_SM121=1: native SM_121 0-spill AttnRes (default off; bad value -> refuse)
        attn_res.install()
    from . import kda_verify_sm121
    if kda_verify_sm121.enabled():                  # K3_KDA_VERIFY_SM121=1: native SM_121 fused conv1d + parent-aware KDA verify/commit (default off)
        kda_verify_sm121.install()
    if os.environ.get("K3_LEDGER") == "1":
        from vllm.renderers.registry import RENDERER_REGISTRY
        RENDERER_REGISTRY.register("kimi_k3", "vllm_exl3_k3.ledger.hook", "LedgerKimiK3Renderer")
        log.info("session ledger renderer registered (K3_LEDGER=1)")
    log.info("vllm_exl3_k3 %s registered (quantization=exl3, load-format=k3pack)", fingerprint.PLUGIN_VERSION)
