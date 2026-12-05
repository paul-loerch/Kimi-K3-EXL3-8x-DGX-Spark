#!/usr/bin/env bash
# 101-dcp-lse-fp32.sh -- DCP log-sum-exp in fp32 (TRITON_MLA forward_mqa). Always applied; inert without DCP. Why and what: files/p101_dcp_lse_fp32.py.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
VLLM_ROOT="${VLLM_ROOT:-/usr/local/lib/python3.12/dist-packages/vllm}"
echo "=== Patch 101: DCP LSE in fp32 ==="
for f in p101_dcp_lse_fp32.py xpatch.py; do
  [ -f "$D/$f" ] || { echo "[FAIL] [101] $D/$f not found" >&2; exit 1; }
done
python3 "$D/xpatch.py" apply "$D/p101_dcp_lse_fp32.py" "$VLLM_ROOT"
grep -q "dtype=torch.float32, device=q.device)" "$VLLM_ROOT/v1/attention/backends/mla/triton_mla.py" || { echo "[FAIL] [101] edit not in place" >&2; exit 1; }
echo " [OK] [101] DCP LSE allocated in fp32"
