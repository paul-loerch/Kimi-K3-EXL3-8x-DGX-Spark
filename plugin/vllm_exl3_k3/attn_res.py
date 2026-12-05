# SPDX-License-Identifier: AGPL-3.0-or-later
"""SM_121 (GB10) Multi-CTA AttnRes kernel loader and hook (`K3_ATTN_RES_SM121=1`).

Replaces vLLM's 1-CTA-per-token Triton `_attn_res_kernel` on GB10 (SM_121) for
decode/spec batch sizes M = 1..16 (H = 7168, num_blocks = 0..8, bf16), falling
back transparently to vLLM's stock `attn_res` for prefill (M > 16) or any
non-matching shape/dtype.

Extension loading priority:
  1. Pre-compiled AOT `_attn_res_sm121_ext.so` in the package directory (zero JIT,
     works with read-only `:ro` plugin mounts).
  2. Cached sm_121 build in `$K3_ATTN_RES_CACHE_DIR` or `$VLLM_CACHE_ROOT/k3_attn_res_sm121`
     keyed by source SHA256.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import shutil
import sys

import torch

log = logging.getLogger("vllm.k3.attn_res")

ENV_VAR = "K3_ATTN_RES_SM121"
EXT_NAME = "_attn_res_sm121_ext"
MAX_M = 16

_EXT = None
_TRIED = False
_INSTALLED = False
_ORIG_ATTN_RES = None
_SCRATCH_BY_DEVICE: dict[int, torch.Tensor] = {}
_SLOT_COUNTER = 0


def enabled() -> bool:
    raw = os.environ.get(ENV_VAR, "0").strip().lower()
    if raw in ("0", "off", "false", ""):
        return False
    if raw in ("1", "on", "true"):
        return True
    raise ValueError(f"{ENV_VAR}={raw!r} must be 0 or 1")


def _cu_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_res_sm121.cu")


def _source_sha12() -> str:
    with open(_cu_path(), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def _load_so(so_path: str):
    spec = importlib.util.spec_from_file_location(EXT_NAME, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load extension spec from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[EXT_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def build_extension(build_dir: str, out_so_path: str | None = None, verbose: bool = False):
    """Compile attn_res_sm121.cu for sm_121 into `build_dir` and optionally copy .so to `out_so_path`."""
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.1")
    mod = load(
        name=EXT_NAME,
        sources=[_cu_path()],
        build_directory=build_dir,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode", "arch=compute_121,code=sm_121",
        ],
        extra_cflags=["-O3"],
        verbose=verbose,
    )
    if out_so_path is not None:
        built_so = mod.__file__
        assert built_so and os.path.exists(built_so), f"compiled .so missing: {built_so}"
        tmp = out_so_path + f".tmp.{os.getpid()}"
        shutil.copy2(built_so, tmp)
        os.replace(tmp, out_so_path)
    return mod


def get_extension():
    """Load pre-compiled AOT `_attn_res_sm121_ext.so` or compile/cache it for sm_121."""
    global _EXT, _TRIED
    if _EXT is not None:
        return _EXT
    if _TRIED:
        return None
    _TRIED = True

    # 1. Pre-compiled AOT .so alongside this module (zero JIT on :ro mounts)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(pkg_dir, f"{EXT_NAME}.so"),
    ):
        if os.path.exists(cand):
            try:
                _EXT = _load_so(cand)
                log.info("[k3-attn-res] loaded AOT sm_121 extension from %s", cand)
                return _EXT
            except Exception as e:                                           # noqa: BLE001
                log.warning("[k3-attn-res] failed to load AOT %s (%s); trying cache build", cand, e)

    try:
        from . import _attn_res_sm121_ext as ext  # type: ignore[attr-defined]
        _EXT = ext
        log.info("[k3-attn-res] loaded package AOT sm_121 extension")
        return _EXT
    except Exception:
        pass

    # 2. Writable cache directory fallback (keyed by source sha256 + torch/cuda version)
    cache_root = os.environ.get("K3_ATTN_RES_CACHE_DIR") or os.path.join(
        os.environ.get("VLLM_CACHE_ROOT", "/tmp"),
        "k3_attn_res_sm121",
    )
    tag = f"{_source_sha12()}_pt{torch.__version__.replace('+', '_')}"
    build_dir = os.path.join(cache_root, tag)
    cached_so = os.path.join(build_dir, f"{EXT_NAME}.so")
    if os.path.exists(cached_so):
        try:
            _EXT = _load_so(cached_so)
            log.info("[k3-attn-res] loaded cached sm_121 extension from %s", cached_so)
            return _EXT
        except Exception as e:                                               # noqa: BLE001
            log.warning("[k3-attn-res] cached .so load failed (%s); rebuilding", e)

    try:
        _EXT = build_extension(build_dir, out_so_path=cached_so)
        log.info("[k3-attn-res] compiled and cached sm_121 extension at %s", cached_so)
        return _EXT
    except Exception as e:                                                   # noqa: BLE001
        log.warning("[k3-attn-res] sm_121 extension unavailable (%s); falling back to stock Triton", e)
        return None


def _choose_c_split(M: int) -> int:
    """Choose optimal CTA split across H=7168 for GB10 (48 SMs); override with K3_ATTN_RES_CSPLIT."""
    ov = os.environ.get("K3_ATTN_RES_CSPLIT")
    if ov:
        return int(ov)
    return 1


def _get_scratch(device: torch.device, ext) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _SCRATCH_BY_DEVICE.get(idx)
    if buf is None:
        ring = int(ext.ring_slots())
        slot_bytes = int(ext.slot_struct_bytes())
        total_bytes = ring * MAX_M * slot_bytes
        buf = torch.zeros(total_bytes, dtype=torch.uint8, device=device)
        _SCRATCH_BY_DEVICE[idx] = buf
    return buf


def attn_res_sm121(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    *,
    c_split: int | None = None,
) -> torch.Tensor:
    """Drop-in replacement for vllm.models.kimi_k3.nvidia.ops.attn_res on SM_121."""
    global _SLOT_COUNTER
    ext = _EXT or get_extension()
    num_tokens, hidden_size = prefix.shape

    if (
        ext is not None
        and prefix.is_cuda
        and prefix.dtype == torch.bfloat16
        and hidden_size == 7168
        and 1 <= num_tokens <= MAX_M
        and 0 <= num_blocks <= 8
        and num_blocks <= blocks.shape[1]
        and -1 <= block_write_idx < blocks.shape[1]
        and prefix.stride(-1) == 1
        and (prefix.stride(0) & 7) == 0
        and (prefix.data_ptr() & 15) == 0
        and blocks.stride(-1) == 1
        and (blocks.stride(0) & 7) == 0
        and (blocks.stride(1) & 7) == 0
        and (blocks.data_ptr() & 15) == 0
        and (delta is None or (delta.dtype == torch.bfloat16 and delta.stride(-1) == 1 and (delta.stride(0) & 7) == 0 and (delta.data_ptr() & 15) == 0))
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.stride(-1) == 1
        and (norm_weight.data_ptr() & 15) == 0
        and qk_weight.dtype == torch.bfloat16
        and qk_weight.stride(-1) == 1
        and (qk_weight.data_ptr() & 15) == 0
        and (output_norm_weight is None or (output_norm_weight.dtype == torch.bfloat16 and output_norm_weight.stride(-1) == 1 and (output_norm_weight.data_ptr() & 15) == 0))
    ):
        output = prefix.new_empty(prefix.shape)
        scratch = _get_scratch(prefix.device, ext)
        ring = int(ext.ring_slots())
        slot_id = _SLOT_COUNTER
        _SLOT_COUNTER = (slot_id + 1) % ring
        cs = c_split if c_split is not None else _choose_c_split(num_tokens)
        ext.launch_attn_res_sm121(
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            output,
            scratch,
            int(num_blocks),
            int(block_write_idx),
            float(eps),
            float(output_norm_eps),
            0,  # pre_fused_qk=0 -> exact fp32(norm_w) * fp32(qk_w)
            slot_id,
            int(cs),
            MAX_M,
        )
        return output

    assert _ORIG_ATTN_RES is not None
    return _ORIG_ATTN_RES(
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        num_blocks,
        block_write_idx,
        eps,
        output_norm_eps,
    )


def install() -> bool:
    """Hook vllm.models.kimi_k3.nvidia.ops.attn_res (and model.attn_res) when K3_ATTN_RES_SM121=1."""
    global _INSTALLED, _ORIG_ATTN_RES
    if not enabled():
        return False
    if _INSTALLED:
        return True

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) != (12, 1):
            log.warning(
                "[k3-attn-res] %s=1 requested on sm_%d%d (kernel targets sm_121); keeping stock attn_res",
                ENV_VAR, major, minor,
            )
            return False

    ext = get_extension()
    if ext is None:
        log.warning("[k3-attn-res] %s=1 requested but extension failed to load; keeping stock attn_res", ENV_VAR)
        return False

    import importlib

    k3_ops = importlib.import_module("vllm.models.kimi_k3.nvidia.ops")
    k3_attn_res_mod = importlib.import_module("vllm.models.kimi_k3.nvidia.ops.attn_res")

    _ORIG_ATTN_RES = k3_attn_res_mod.attn_res
    k3_attn_res_mod.attn_res = attn_res_sm121
    k3_ops.attn_res = attn_res_sm121

    # model.py imports `from vllm.models.kimi_k3.nvidia.ops import attn_res` at module scope;
    # rebind it whether already imported or imported now.
    k3_model = importlib.import_module("vllm.models.kimi_k3.nvidia.model")
    k3_model.attn_res = attn_res_sm121

    _INSTALLED = True
    log.info(
        "[k3-attn-res] installed SM_121 multi-CTA AttnRes hook (M=1..%d, ring=%d, slot=%dB)",
        MAX_M, int(ext.ring_slots()), int(ext.slot_struct_bytes()),
    )
    return True


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build AOT _attn_res_sm121_ext.so for sm_121")
    ap.add_argument("--build", action="store_true", help="Compile AOT .so")
    ap.add_argument("--build-dir", default="/tmp/build_attn_res_sm121")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{EXT_NAME}.so"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.build:
        build_extension(args.build_dir, out_so_path=args.out, verbose=args.verbose)
        print(f"BUILT OK: {args.out} ({os.path.getsize(args.out)} bytes)")
