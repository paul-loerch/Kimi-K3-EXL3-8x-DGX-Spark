# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cap Kimi-K3 vision input patches at runtime without modifying pack-dn4/preprocessor_config.json.

pack-dn4/preprocessor_config.json ships with in_patch_limit=65536 (up to ~16,817 visual tokens per image),
which exceeds max_num_batched_tokens=4096 and risks activation spikes on 1M-context serves.

When K3_VISION_IN_PATCH_LIMIT is set (default 8192 -> <= ~2,048 visual tokens/img for typical images,
max 2,390 at extreme aspect ratios; set 0 / off to disable), wraps KimiK25FusedVisionProcessor.__init__
to cap self.media_proc_cfg["in_patch_limit"] and self.media_proc_cfg["in_patch_limit_each_frame"].
Because KimiK3DummyInputsBuilder reads image_processor.media_proc_cfg["in_patch_limit"] directly,
both vLLM's profiling dummy inputs and real inference requests observe the exact same cap.
"""
from __future__ import annotations

import logging
import os
from typing import Any

log = logging.getLogger("vllm.k3.vision")

ENV_VAR = "K3_VISION_IN_PATCH_LIMIT"
DEFAULT_IN_PATCH_LIMIT = 8192
_OFF_VALUES = frozenset({"0", "off", "false", "none", "disable", "disabled"})

_installed = False
_orig_init = None


def configured_limit() -> int | None:
    """Return active positive integer patch limit, or None if disabled."""
    raw = os.environ.get(ENV_VAR)
    if raw is None or raw.strip() == "":
        return DEFAULT_IN_PATCH_LIMIT
    s = raw.strip().lower()
    if s in _OFF_VALUES:
        return None
    try:
        val = int(s)
    except ValueError as e:
        raise ValueError(f"{ENV_VAR}={raw!r} must be a positive integer or 0/off") from e
    if val <= 0:
        return None
    return val


def _apply_cap(media_proc_cfg: dict[str, Any], limit: int) -> tuple[int | None, int | None]:
    old_img = media_proc_cfg.get("in_patch_limit")
    if old_img is not None and int(old_img) > limit:
        media_proc_cfg["in_patch_limit"] = limit
    old_frame = media_proc_cfg.get("in_patch_limit_each_frame")
    if old_frame is not None and int(old_frame) > limit:
        media_proc_cfg["in_patch_limit_each_frame"] = limit
    return old_img, old_frame


def install() -> bool:
    """Wrap KimiK25FusedVisionProcessor.__init__ to enforce K3_VISION_IN_PATCH_LIMIT."""
    global _installed, _orig_init
    # Validate env early even if vision processor is not yet instantiated.
    limit_at_install = configured_limit()
    if _installed:
        return True

    from vllm.transformers_utils.processors.kimi_k25_vision_fused import (
        KimiK25FusedVisionProcessor,
    )

    orig_init = KimiK25FusedVisionProcessor.__init__
    _orig_init = orig_init

    def _capped_init(self, media_proc_cfg: dict[str, Any], *args: Any, **kwargs: Any) -> None:
        orig_init(self, media_proc_cfg, *args, **kwargs)
        limit = configured_limit()
        if limit is not None and isinstance(getattr(self, "media_proc_cfg", None), dict):
            old_img, old_frame = _apply_cap(self.media_proc_cfg, limit)
            log.info(
                "[k3-vision] capped KimiK25FusedVisionProcessor: in_patch_limit %s -> %s, "
                "in_patch_limit_each_frame %s -> %s (%s=%s)",
                old_img,
                self.media_proc_cfg.get("in_patch_limit"),
                old_frame,
                self.media_proc_cfg.get("in_patch_limit_each_frame"),
                ENV_VAR,
                os.environ.get(ENV_VAR, f"default:{DEFAULT_IN_PATCH_LIMIT}"),
            )

    KimiK25FusedVisionProcessor.__init__ = _capped_init  # type: ignore[method-assign]
    _installed = True
    log.info(
        "[k3-vision] vision_cap hook installed (%s=%s -> active limit=%s)",
        ENV_VAR,
        os.environ.get(ENV_VAR, "<unset>"),
        limit_at_install,
    )
    return True
