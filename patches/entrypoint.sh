#!/usr/bin/env bash
# patches/entrypoint.sh -- container entrypoint (M_BOOT_ENTRYPOINT=recipe), K3 recipe.
# Applies every numbered patch (NNN-*.sh) in order, then the optional ones named in K3_OPTIONAL_PATCHES (space separated numbers, from optional/), each idempotent
# and fail-closed, then execs `vllm serve` with the recipe's arguments. Mounted read-only at /opt/recipe-patches.
set -euo pipefail
say() { printf '[recipe-entrypoint] %s\n' "$*" >&2; }
for p in /opt/recipe-patches/[0-9][0-9][0-9]-*.sh; do
  [ -e "$p" ] || continue
  say "applying $(basename "$p")"
  bash "$p" || { say "FATAL: $(basename "$p") failed"; exit 1; }
done
for n in ${K3_OPTIONAL_PATCHES:-}; do
  p=$(ls /opt/recipe-patches/optional/"$n"-*.sh 2>/dev/null | head -1 || true)
  [ -n "$p" ] || { say "FATAL: optional patch $n not found"; exit 1; }
  say "applying optional $(basename "$p")"
  bash "$p" || { say "FATAL: optional $(basename "$p") failed"; exit 1; }
done
say "all patches applied — starting vLLM"
exec vllm serve "$@"
