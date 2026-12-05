#!/usr/bin/env bash
# optional/043-shared-capture-stream.sh -- reuse one CUDA capture stream per device across graph_capture(device) calls.
# Applied only when listed in K3_OPTIONAL_PATCHES; inert unless VLLM_GB10_SHARED_CAPTURE_STREAM=1. Needs patch 018 first.
# Ported directly from DeepSeek-V4.1 patch 043 lever (b) (distributed/parallel_state.py only).
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/files/xpatch.py"
VLLM_ROOT="${VLLM_ROOT:-/usr/local/lib/python3.12/dist-packages/vllm}"
echo "=== Optional patch 043: shared capture stream (opt-in VLLM_GB10_SHARED_CAPTURE_STREAM=${VLLM_GB10_SHARED_CAPTURE_STREAM:-unset}) ==="
for f in "$D/p043_shared_stream.py" "$X"; do
  [ -f "$f" ] || { echo "[FAIL] [043] $f not found" >&2; exit 1; }
done
python3 "$X" apply "$D/p043_shared_stream.py" "$VLLM_ROOT"
echo " [OK] [043] shared capture stream hook installed"
