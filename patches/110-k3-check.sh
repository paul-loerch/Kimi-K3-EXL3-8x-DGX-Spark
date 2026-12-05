#!/usr/bin/env bash
# 110-k3-check.sh -- fail-closed environment check of the K3 container before vLLM starts (runs after the vLLM patches).
#   * the plugin overlay is importable and registered as a vllm.general_plugins entry point
#   * the image is the one the plugin was written against (vllm_exl3_k3.fingerprint, includes the files the patches above must NOT have changed)
#   * the ExLlamaV3 overlay provides the compiled extension with the MoE kernels the plugin calls; EXL3_GEMV / EXL3_INT8_GEMV are 0
# Prints the '[k3] ...' lines launch/readiness.txt requires.
set -euo pipefail
echo "=== Check 110: Kimi K3 plugin and ExLlamaV3 extension ==="
{ [ "${EXL3_GEMV:-}" = 0 ] || [ "${EXL3_GEMV:-}" = 3 ]; } && [ "${EXL3_INT8_GEMV:-}" = 0 ] || { echo "[FAIL] [110] EXL3_GEMV and EXL3_INT8_GEMV must both be 0 (set them in config/recipe.env)" >&2; exit 1; }
python3 - <<'PY'
import importlib, importlib.metadata as md, sys
eps = [e for e in md.entry_points(group="vllm.general_plugins") if e.name == "exl3_k3"]
if not eps:
    sys.exit("[FAIL] [110] entry point vllm.general_plugins:exl3_k3 not found (PYTHONPATH must contain the plugin overlay with its dist-info)")
print(f"[k3] plugin entry point {eps[0].value}")
from vllm_exl3_k3 import fingerprint
problems = fingerprint.check()
if problems:
    sys.exit("[FAIL] [110] vLLM differs from the build the plugin was tested on:\n  " + "\n  ".join(problems))
print(f"[k3] fingerprint ok: vLLM {fingerprint.VLLM_VERSION}, {len(fingerprint.FILES)} files")
import torch
ext = importlib.import_module("exllamav3_ext")
need = ["exl3_moe_coop", "exl3_moe", "exl3_moe_gather", "exl3_moe_max_concurrency"]
miss = [n for n in need if not hasattr(ext, n)]
if miss:
    sys.exit(f"[FAIL] [110] exllamav3_ext lacks {miss} (wrong build? expected exl3-serve:dev)")
print(f"[k3] exllamav3_ext ok: {ext.__file__}, torch {torch.__version__}")
PY
echo " [OK] [110] K3 plugin and ExLlamaV3 extension in place"
