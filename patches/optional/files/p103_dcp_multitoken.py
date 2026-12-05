# SPDX-License-Identifier: AGPL-3.0-or-later
"""Patch 103 (OPTIONAL, speculation phase) -- causal multi-token decode under DCP in TRITON_MLA (engine problem 1 of the B4 report; applied by xpatch.py after patch 101).

forward_mqa flattens a verify block of `query_len` tokens of one sequence into `query_len` independent decode rows, each with its own KV extent (row t attends the
prefix plus block tokens 0..t). With DCP the metadata's `seq_lens` is already this rank's LOCAL length (get_dcp_local_seq_lens of the global one), so the per-row
extents cannot be derived by adding offsets to it (stock: `assert dcp_world_size == 1`). The global lengths are in `attn_metadata.decode.dcp_tot_seq_lens`
(the common builder stores them for the other backends); the per-row global extent g_t = S - (query_len - 1 - t) is turned into the rank-local extent with the same
closed form the builder uses, so row t counts exactly the cached positions < g_t that this rank owns (position p lives on rank (p // I) % D, I = cp_kv_cache_interleave_size).
Rows whose local extent is 0 (only possible below D tokens of context) produce a NaN output and -inf LSE, which the combine weighs with exp(-inf) = 0 * NaN: do not run
speculation below D = 8 tokens of context (the engine never does: a verify block follows a prompt).

Needs: speculation only (num_speculative_tokens > 0), DCP > 1. Not exercised by the release path (no speculation). Untested on hardware: gate G-D.
Edit: v1/attention/backends/mla/triton_mla.py as left by patch 101.
"""
ID = "103"
TAG = "dcp-multitoken"
M = f"# [patch-{ID} {TAG}]"

TRITON_MLA_AFTER_101_SHA = "1eee8a872e0179d9bdef7492a439efc40d69c561bdb899226ceafa990b0b428e"

OLD = (
    "                # Per-row extents are offsets off the global sequence length;\n"
    "                # under DCP seq_lens is this rank's local slice instead.\n"
    "                assert self.dcp_world_size == 1, (\n"
    "                    \"causal multi-token decode is not supported with DCP\"\n"
    "                )\n"
    "                # Row t attends the prefix plus block tokens 0..t. Clamp holds\n"
    "                # padding rows at extent 0; the kernel skips them either way\n"
    "                # (split_kv_end == split_kv_start).\n"
    "                offsets = torch.arange(\n"
    "                    1 - query_len, 1, device=seq_lens.device, dtype=seq_lens.dtype\n"
    "                )\n"
    "                seq_lens = (seq_lens.unsqueeze(1) + offsets).flatten().clamp(min=0)\n"
)
NEW = (
    f"                {M} per-row GLOBAL extents, then this rank's share of each (see files/p103_dcp_multitoken.py)\n"
    "                offsets = torch.arange(\n"
    "                    1 - query_len, 1, device=seq_lens.device, dtype=seq_lens.dtype\n"
    "                )\n"
    "                if self.dcp_world_size == 1:\n"
    "                    seq_lens = (seq_lens.unsqueeze(1) + offsets).flatten().clamp(min=0)\n"
    "                else:\n"
    "                    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens\n"
    "\n"
    "                    g = attn_metadata.decode.dcp_tot_seq_lens\n"
    "                    assert g is not None and g.shape[0] == num_decodes, \"DCP verify needs the global sequence lengths\"\n"
    "                    rows = (g.to(offsets.dtype).unsqueeze(1) + offsets).flatten().clamp(min=0)\n"
    "                    seq_lens = get_dcp_local_seq_lens(\n"
    "                        rows,\n"
    "                        self.dcp_world_size,\n"
    "                        self.dcp_rank,\n"
    "                        self._vllm_config.parallel_config.cp_kv_cache_interleave_size,\n"
    "                    )\n"
)

EDITS = [("v1/attention/backends/mla/triton_mla.py", TRITON_MLA_AFTER_101_SHA, OLD, NEW)]
