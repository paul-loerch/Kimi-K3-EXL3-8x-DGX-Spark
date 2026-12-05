#!/usr/bin/env bash
# 102-fp8kv-stage1-smem.sh -- TRITON_MLA stage-1 num_stages = 1 for an fp8 KV cache on <= ~100 KB shared-memory devices. Always applied; inert with a bf16 cache.
# Why and what: files/p102_fp8kv_stage1.py.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
VLLM_ROOT="${VLLM_ROOT:-/usr/local/lib/python3.12/dist-packages/vllm}"
echo "=== Patch 102: fp8-KV stage-1 shared-memory fix ==="
for f in p102_fp8kv_stage1.py xpatch.py; do
  [ -f "$D/$f" ] || { echo "[FAIL] [102] $D/$f not found" >&2; exit 1; }
done
python3 "$D/xpatch.py" apply "$D/p102_fp8kv_stage1.py" "$VLLM_ROOT"
echo " [OK] [102] fp8-KV stage-1 uses num_stages = 1 where the device has < 110000 B of shared memory per block"
