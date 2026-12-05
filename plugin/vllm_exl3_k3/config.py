# SPDX-License-Identifier: AGPL-3.0-or-later
"""Quantization config "exl3" for the k3pack-1 format: decides, per vLLM layer, which layers are plugin-owned EXL3 modules."""
from __future__ import annotations

import logging
import re
from typing import Any

import torch

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from . import layout as L

log = logging.getLogger("vllm.k3")

_LAYER_RE = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)$")
_STOCK_MOE_CLASSES = ("RoutedExperts", "FusedMoE", "FusedMoEFactory", "SharedFusedMoE")


def current_dims() -> L.Dims:
    from vllm.config import get_current_vllm_config
    cfg = get_current_vllm_config().model_config.hf_text_config
    return L.Dims.from_config(cfg if isinstance(cfg, dict) else cfg.to_dict())


def tp_size() -> int:
    from vllm.distributed import get_tensor_model_parallel_world_size
    return get_tensor_model_parallel_world_size()


@register_quantization_config("exl3")
class Exl3K3Config(QuantizationConfig):
    """exl3 / k3pack-1: pre-sliced EXL3 weights for TP=8, mul1 codebook, per-unit K map in the config."""

    def __init__(self, kmap: L.KMap, tp: int, raw: dict[str, Any]):
        super().__init__()
        self.kmap = kmap
        self.pack_tp = tp
        self.raw = raw
        self._dims: L.Dims | None = None
        self._rules: dict[int, dict[str, L.ModuleRule]] = {}

    # -- QuantizationConfig API ---------------------------------------------------------------------------
    def get_name(self) -> str:
        return "exl3"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3K3Config":
        if config.get("pack") not in L.FORMATS:
            raise ValueError(f"quantization_config.pack = {config.get('pack')!r}; this plugin reads {' / '.join(L.FORMATS)} only (tools/k3_pack.py)")
        if str(config.get("codebook", "mul1")).lower() != "mul1":
            raise ValueError("only the mul1 codebook is supported")
        km = L.KMap.from_json(config.get("kmap"))
        if config.get("pack") != L.pack_format(km):
            raise ValueError(f"quantization_config.pack = {config.get('pack')!r} but the K map {'has' if km.expert_groups else 'has no'} expert groups "
                             f"(expected {L.pack_format(km)!r}): the config was edited by hand or cut by a different packer")
        if km.expert_groups:                                      # B33: the mixed-width expert path is opt-in (K3_GMAP=1), off by default
            from . import gmap
            gmap.refuse_if_off(f"quantization_config.pack = {config.get('pack')!r}")
            bad = gmap.check_kmap(km)
            if bad:
                raise ValueError("the K map's expert width groups cannot be served:\n  " + "\n  ".join(bad[:12]))
        return cls(km, int(config.get("tp_size", 8)), dict(config))

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None) -> str | None:
        if str((hf_quant_cfg or {}).get("quant_method", "")).lower() == "exl3" and (hf_quant_cfg or {}).get("pack") in L.FORMATS:
            return "exl3"
        return None

    # -- rules --------------------------------------------------------------------------------------------
    @property
    def dims(self) -> L.Dims:
        if self._dims is None:
            self._dims = current_dims()
        return self._dims

    def _tp(self) -> int:
        tp = tp_size()
        if tp != self.pack_tp:
            raise ValueError(f"this pack is cut for tensor_parallel_size={self.pack_tp}, vLLM runs with {tp}")
        return tp

    def rule_for(self, prefix: str) -> L.ModuleRule | None:
        m = _LAYER_RE.match(prefix)
        if not m:
            return None
        i, rest = int(m.group(1)), m.group(2)
        rules = self._rules.get(i)
        if rules is None:
            rules = {r.path: r for r in L.layer_rules(self.dims, i, self._tp())}
            self._rules[i] = rules
        return rules.get(rest)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        from .linear import Exl3K3LinearMethod
        if isinstance(layer, ParallelLMHead):
            if prefix != L.HEAD:
                raise ValueError(f"unexpected ParallelLMHead prefix {prefix!r} (expected {L.HEAD!r}); only the K3 wrapper model is supported")
            return Exl3K3LinearMethod(self, L.head_rule(self.dims, self._tp()), prefix, self._tp())
        if isinstance(layer, LinearBase):
            rule = self.rule_for(prefix)
            if rule is not None:
                return Exl3K3LinearMethod(self, rule, prefix, self._tp())
            return UnquantizedLinearMethod()
        if type(layer).__name__ in _STOCK_MOE_CLASSES:
            raise RuntimeError(f"stock MoE layer {type(layer).__name__} was built at {prefix}: the vllm_exl3_k3 model override did not rebind KimiMoE")
        return None
