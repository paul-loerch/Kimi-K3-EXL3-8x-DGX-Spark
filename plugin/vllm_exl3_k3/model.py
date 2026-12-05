# SPDX-License-Identifier: AGPL-3.0-or-later
"""Registered model classes: vLLM's K3 classes with the MoE block replaced by the EXL3 / S1 one."""
from __future__ import annotations

import logging
import os

from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.nvidia import kda as stock_kda
from vllm.models.kimi_k3.nvidia import model as stock

from . import mem2
from .moe import Exl3KimiMoE
from .warmup import pretune_model

log = logging.getLogger("vllm.k3")


class Exl3KDAMergedColumnParallelLinear(stock_kda._KimiGDNMergedColumnParallelLinear):
    """The stock subclass zeroes the padding rows of `self.weight` right after construction. A plugin-owned module has no `weight` (its quant method creates the EXL3 / BF16
    segment parameters itself and never reads the padding rows), so the same steps are done only when a `weight` parameter exists (an unquantized instance behaves exactly as stock)."""

    def __init__(self, input_size, output_sizes, replicated_shard_id, tp_size, padding_size=0, **kwargs):
        self.replicated_shard_id = replicated_shard_id
        self.padding_size = padding_size
        output_sizes = list(output_sizes)
        output_sizes[replicated_shard_id] *= tp_size
        MergedColumnParallelLinear.__init__(self, input_size, output_sizes, **kwargs)
        w = self._parameters.get("weight")
        if padding_size and w is not None:
            set_weight_attrs(w, {"weight_loader_numel": w[:-padding_size].numel()})
            w.data[-padding_size:].zero_()


def install() -> None:
    """KimiDecoderLayer instantiates `KimiMoE` by its module-global name, and KimiK3DeltaAttention its merged projection by `_KimiGDNMergedColumnParallelLinear`: rebinding the
    globals before the layers are built swaps both."""
    if getattr(stock, "_k3_exl3_installed", False):
        return
    stock.KimiMoE = Exl3KimiMoE
    stock_kda._KimiGDNMergedColumnParallelLinear = Exl3KDAMergedColumnParallelLinear
    if mem2.EMB8:                                   # 8-bit token embedding (mem2.py); off = the stock class stays bound
        stock.VocabParallelEmbedding = mem2.emb8_class(stock.VocabParallelEmbedding)
    mem2.log_state()
    stock._k3_exl3_installed = True
    log.info("[k3] KimiMoE rebound to Exl3KimiMoE; KDA merged projection rebound to Exl3KDAMergedColumnParallelLinear")


def _is_exl3(vllm_config) -> bool:
    from .config import Exl3K3Config
    return isinstance(vllm_config.quant_config, Exl3K3Config)


class Exl3KimiLinearForCausalLM(stock.KimiLinearForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = ""):
        if _is_exl3(vllm_config):
            install()
        super().__init__(vllm_config=vllm_config, prefix=prefix)


# The MLA latent norms (q_a_layernorm, kv_a_layernorm) of the reference model are KimiRMSNorm(rank) without an eps argument, i.e. the class default 1e-6;
# every other norm uses config.rms_norm_eps (1e-5). The stock vLLM K3 MLA builds both latent norms AND the fused q/kv norm call with config.rms_norm_eps.
# The converter's student and its parity references use 1e-6 (converter A/B: 1e-5 vs 1e-6 = KL 0.0057 mean, above the step-6 gate of 0.005).
# K3_MLA_LATENT_EPS=stock keeps vLLM's value (diagnosis only).
MLA_LATENT_EPS = os.environ.get("K3_MLA_LATENT_EPS", "1e-6")


def fix_mla_latent_eps(model) -> int:
    if MLA_LATENT_EPS == "stock":
        return 0
    eps = float(MLA_LATENT_EPS)
    n = 0
    for name, m in model.named_modules():
        if hasattr(m, "q_a_layernorm") and hasattr(m, "kv_a_layernorm") and hasattr(m, "rms_norm_eps"):
            m.rms_norm_eps = eps                                   # read by fused_q_kv_rmsnorm in _apply_q_lora_attention
            for norm in (m.q_a_layernorm, m.kv_a_layernorm):
                if norm is not None:
                    norm.variance_epsilon = eps
            n += 1
    log.info("[k3] MLA latent-norm eps set to %g on %d MLA layers (reference KimiRMSNorm default; vLLM stock uses rms_norm_eps)", eps, n)
    return n


class Exl3KimiK3ForConditionalGeneration(stock.KimiK3ForConditionalGeneration):
    def __init__(self, vllm_config, prefix: str = ""):
        self._k3_exl3 = _is_exl3(vllm_config)
        if self._k3_exl3:
            install()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self._k3_exl3:
            fix_mla_latent_eps(self)
            if mem2.active():
                mem2.check_model(self, vllm_config)

    def _maybe_ignore_quant_config(self, quant_config):
        from .config import Exl3K3Config
        if isinstance(quant_config, Exl3K3Config):
            return None
        return super()._maybe_ignore_quant_config(quant_config)

    def load_weights(self, weights):
        if self._k3_exl3:
            raise RuntimeError("EXL3 K3 weights are loaded by the k3pack loader; start vLLM with --load-format k3pack")
        return super().load_weights(weights)

    def process_weights_after_loading(self) -> None:
        """Model-level hook of vLLM's post-load driver (runs after every layer's own finalize)."""
        if self._k3_exl3 and mem2.BALLAST_GIB:
            mem2.install_ballast(self)
        if self._k3_exl3 and mem2.MALLOC_TRIM:
            mem2.malloc_trim()
        if self._k3_exl3 and os.environ.get("K3_PRETUNE", "1") == "1":
            pretune_model(self)
        if self._k3_exl3 and os.environ.get("K3_DUMP_LAYERS"):
            from . import debug
            debug.attach(self)
        if self._k3_exl3:
            from . import fast
            from . import fuse
            if any(fuse.active().values()):
                if fuse.BF16IN:
                    fuse.bf16_in_ready()                               # refuse at load, not at the first step
                log.info("[k3 fuse] exact step fusions on: %s%s", {k: v for k, v in fuse.active().items() if v},
                         "; K3_FUSE_CHECK=1: every eager fused call is compared with the release path" if fuse.CHECK else "")
            from . import fuse2
            if any(fuse2.active().values()):
                n_mla = fuse2.install_mask(self) if fuse2.MASK else 0
                log.info("[k3 fuse2] exact step fusions on: %s; MLA layers with the shared empty-shard mask: %d%s",
                         {k: v for k, v in fuse2.active().items() if v}, n_mla,
                         "; K3_FUSE_CHECK=1 covers them" if fuse.CHECK else "")
            if any(fast.active().values()):
                n = fast.install_kda_prelude(self)
                log.info("[k3 fast] step cuts on: %s; f_b_proj rebound on %d KDA layers", {k: v for k, v in fast.active().items() if v}, n)
