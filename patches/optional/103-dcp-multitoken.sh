#!/usr/bin/env bash
# optional/103-dcp-multitoken.sh -- causal multi-token decode (speculative verify) under DCP in TRITON_MLA. Applied only when listed in K3_OPTIONAL_PATCHES
# (speculation phase; the release path does not speculate). Needs patch 101 applied first. Why and what: files/p103_dcp_multitoken.py.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/files/xpatch.py"
VLLM_ROOT="${VLLM_ROOT:-/usr/local/lib/python3.12/dist-packages/vllm}"
echo "=== Optional patch 103: DCP + causal multi-token decode ==="
[ -f "$D/p103_dcp_multitoken.py" ] && [ -f "$X" ] || { echo "[FAIL] [103] files missing" >&2; exit 1; }
python3 "$X" apply "$D/p103_dcp_multitoken.py" "$VLLM_ROOT"
echo " [OK] [103] TRITON_MLA verify blocks use per-row DCP-local extents"
