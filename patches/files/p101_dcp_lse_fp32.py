# SPDX-License-Identifier: AGPL-3.0-or-later
"""Patch 101 -- DCP log-sum-exp in fp32 (engine problem 4 of the B4 report; applied by xpatch.py).

TritonMLAImpl.forward_mqa allocates the LSE it returns in the QUERY dtype (bf16). The DCP combine (MLADCPManager: LSE all-gather, correct_attn_out, output
reduce-scatter) weighs the eight ranks' partial outputs by exp(lse - max lse): a bf16 LSE (3 significant digits) costs 6.2e-3 relative error of the combined
attention output at 8 shards, an fp32 LSE 2.4e-3 (single-rank noise 2.0e-3; B4 M4, parity against an fp32 reference). The stage-2 kernel already computes the LSE
in fp32 and stores it through the pointer's dtype, the all-gather and the combine kernel are dtype-agnostic (they allocate with lses.dtype), so the whole fix is
the allocation. Cost: B x heads x 4 bytes per layer and step, and a 2x larger (still tiny) LSE all-gather.

Edit: v1/attention/backends/mla/triton_mla.py (forward_mqa). Inert without DCP in the sense that nothing reads the LSE; harmless for DCP = 1.
"""
ID = "101"
TAG = "dcp-lse-fp32"
M = f"# [patch-{ID} {TAG}]"

TRITON_MLA_SHA = "97fe4c6ffafa45411820572e8774f93284f8b4cd2fe08e0d33d6f95024509c90"

OLD = "        lse = torch.zeros(B, q_num_heads, dtype=q.dtype, device=q.device)\n"
NEW = (f"        {M} the DCP combine weighs ranks by exp(lse): keep it in fp32 (bf16: 6.2e-3 vs 2.4e-3 relative error at 8 shards)\n"
       "        lse = torch.zeros(B, q_num_heads, dtype=torch.float32, device=q.device)\n")

EDITS = [("v1/attention/backends/mla/triton_mla.py", TRITON_MLA_SHA, OLD, NEW)]
