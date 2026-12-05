# SPDX-License-Identifier: AGPL-3.0-or-later
"""Patch 102 -- TRITON_MLA stage-1 with an fp8 KV cache on devices with ~99 KB of shared memory (sm_120/121, Ada): num_stages = 1 (engine problem 2 of the B4 report).

The grouped stage-1 kernel (`_fwd_grouped_kernel_stage1`) with 2 pipeline stages needs 102,400 B of dynamic shared memory for K3's MLA shape (latent 576 = 512 + 64) when the
cache is fp8; sm_121 offers 101,376 B (`shared_memory_per_block_optin`) -> triton `OutOfResources`. With num_stages = 1 it runs: 437 us per layer at 128k (BF16: 691 us),
DCP1, M = 1 (B4 M4). fp8 KV is OPTIONAL and quality-gated (lossy; the owner decides): this patch changes nothing for a bf16 cache (the condition needs a 1-byte KV
element) or on devices with more shared memory.

Edit: v1/attention/ops/triton_decode_attention.py, _decode_grouped_att_m_fwd.
"""
ID = "102"
TAG = "fp8kv-stage1"
M = f"# [patch-{ID} {TAG}]"

SHA = "6095f9bfe69e7c4f472e27f0757a4ae9c7358b50275908b0715fad9727297dde"

OLD = (
    "    elif not is_hip_ and BLOCK_DMODEL >= 1024:\n"
    "        # Avoid shared memory overflow on NVIDIA when BLOCK_DMODEL is large\n"
    "        # like non-MLA D_QK=576, BLOCK_DMODEL=1024, BLOCK_H=16\n"
    "        # exceeds 101376 bytes limit\n"
    "        num_stages = 1\n"
)
NEW = OLD + (
    f"    {M} fp8 KV on a device with <= ~100 KB of shared memory per block: 2 stages need 102,400 B\n"
    "    elif (\n"
    "        not is_hip_\n"
    "        and k_buffer.element_size() == 1\n"
    "        and torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin < 110_000\n"
    "    ):\n"
    "        num_stages = 1\n"
)

EDITS = [("v1/attention/ops/triton_decode_attention.py", SHA, OLD, NEW)]
