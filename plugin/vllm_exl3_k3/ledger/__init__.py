# SPDX-License-Identifier: AGPL-3.0-or-later
"""Session ledger for the Kimi K3 1M-token growing session: token-faithful history (preserved thinking, byte-exact tool calls), append-only
persistence, version pinning, checkpoint identity and cache-hit expectations. Pure Python (stdlib only) except `hook`, which is the vLLM glue.
See docs/session-ledger.md."""
