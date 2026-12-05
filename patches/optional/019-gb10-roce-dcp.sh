#!/usr/bin/env bash
# optional/019-gb10-roce-dcp.sh -- DCP all-gather / reduce-scatter through the TP group's GB10 RoCE runtime instead of NCCL (B24 item a).
# Applied only when listed in K3_OPTIONAL_PATCHES; inert unless VLLM_GB10_ROCE_DCP=1 (and VLLM_GB10_ROCE=1). Needs patch 018 applied first.
# Why and what: files/gb10_roce_dcp.py, files/p019_gb10_roce_dcp.py.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
X="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/files/xpatch.py"
VLLM_ROOT="${VLLM_ROOT:-/usr/local/lib/python3.12/dist-packages/vllm}"
echo "=== Optional patch 019: DCP collectives on the GB10 RoCE runtime (opt-in VLLM_GB10_ROCE_DCP=1; now: ${VLLM_GB10_ROCE_DCP:-unset}) ==="
for f in "$D/gb10_roce_dcp.py" "$D/p019_gb10_roce_dcp.py" "$X"; do
  [ -f "$f" ] || { echo "[FAIL] [019] $f not found" >&2; exit 1; }
done
[ -f "$VLLM_ROOT/_gb10_roce.py" ] || { echo "[FAIL] [019] vllm/_gb10_roce.py missing: patch 018 must be applied first" >&2; exit 1; }
python3 -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$D/gb10_roce_dcp.py"
install -m 0644 "$D/gb10_roce_dcp.py" "$VLLM_ROOT/_gb10_roce_dcp.py"
python3 "$X" apply "$D/p019_gb10_roce_dcp.py" "$VLLM_ROOT"
echo " [OK] [019] DCP all-gather / reduce-scatter hooks installed"
