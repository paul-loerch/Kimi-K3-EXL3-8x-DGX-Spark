# SPDX-License-Identifier: Apache-2.0
"""DCP collectives on the GB10 RoCE runtime (optional patch 019; opt-in VLLM_GB10_ROCE_DCP=1; needs patch 018 + VLLM_GB10_ROCE=1).

WHY (PROFILE-rc0.md, 2026-11-19): the 72 context-parallel collectives of a decode step (per MLA layer: query all-gather, LSE all-gather,
output reduce-scatter) run on NCCL at 54-59 us each = 4.0 ms, 3.3x the RoCE all-gather next to them. vLLM builds the "dcp" group as its
own GroupCoordinator / CudaCommunicator; patches 012 and 018 create their runtimes for the "tp" group only, and nothing reroutes
reduce_scatter.

WHAT: with PCP = 1 the DCP group is the TP group (same ranks, same order: parallel_state.py builds both from the same rank table). The
DCP communicator therefore gets a VIEW of the TP group's runtime instead of a second set of queue pairs, pinned regions and proxy threads:
  all_gather      -> RoCEnante all-gather (the same call AG#4 uses), any dim of a contiguous tensor
  reduce_scatter  -> VLLM_GB10_ROCE_DCP_RS=ar (default): the runtime's all-reduce of the whole tensor (two-shot when eligible), then this
                     rank's chunk along `dim`.  =nccl: left on NCCL.
One runtime keeps one launch order: the DCP calls are captured on the same stream of the same CUDA graph as the TP calls, which is what
the runtime requires (one epoch, one doorbell).

NUMERICS: all-gather = copies (bit-identical to NCCL). reduce-scatter = fp32 sum in rank order 0..W-1, one rounding to the input dtype;
NCCL's ring sums in bf16 with a rounding per hop, so the results differ in the last bf16 bit on some elements (the RoCE sum is the more
accurate one). Each rank keeps only its own chunk, so no cross-rank identity is involved. Gate: the parity tool, as for patch 101.

FAIL-CLOSED: a "dcp" group that is not the TP group (different size or rank), or VLLM_GB10_ROCE_DCP=1 without an active TP runtime,
raises at construction; eligibility depends only on dtype / shape / size, which all ranks share.
"""

from __future__ import annotations

import contextlib
import os

import torch
import torch.distributed as dist

_ENV = "VLLM_GB10_ROCE_DCP"
_ENV_RS = "VLLM_GB10_ROCE_DCP_RS"
_ACTIVE_DCP: "GB10RoceDcp | None" = None


class GB10RoceDcp:
    """The TP group's GB10Roce runtime as seen by the DCP communicator."""

    def __init__(self, base, rs_mode: str):
        self.base = base
        self.rank = base.rank
        self.world_size = base.world_size
        self.rs_mode = rs_mode
        self.twoshot = None                      # the plugin's counter dump reads the TP runtime (vllm._gb10_roce._ACTIVE)
        self.calls = {"ag": 0, "rs": 0}          # eager / capture-time calls (a graph replay does not count)

    # -- all-reduce: the DCP group has none on the Kimi-K3 decode path (cp_lse_ag_out_ar is the PCP case); leave it alone
    def should_ar(self, x: torch.Tensor) -> bool:
        return False

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("[patch-019] the DCP view does not take all-reduces")

    # -- all-gather
    def should_ag(self, x: torch.Tensor, dim: int) -> bool:
        return self.base.should_ag(x, dim)

    def all_gather(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        self.calls["ag"] += 1
        return self.base.all_gather(x, dim)

    # -- reduce-scatter = 1-phase two-shot RS (rs1) or all-reduce + own chunk (ar)
    def should_rs(self, x: torch.Tensor, dim: int) -> bool:
        if self.rs_mode not in ("ar", "rs1") or x.dim() == 0 or not x.is_contiguous():
            return False
        if dim < 0:
            dim += x.dim()
        # The stock method scatters along `input_.movedim(0, dim)`'s first axis, which is axis `dim` of the input only for dim 0 and 1
        # (K3: the heads, dim 1 of [B, 96, 512]); anything else stays on the stock path.
        if dim not in (0, 1) or x.shape[dim] % self.world_size:
            return False
        if self.rs_mode == "rs1" and hasattr(self.base, "should_rs") and self.base.should_rs(x):
            return True
        return self.base.should_ar(x)

    def reduce_scatter(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        if dim < 0:
            dim += x.dim()
        self.calls["rs"] += 1
        chunk = x.shape[dim] // self.world_size
        if self.rs_mode == "rs1" and hasattr(self.base, "should_rs") and self.base.should_rs(x):
            lead = 1
            for s in x.shape[:dim]:
                lead *= s
            if dim == 0 or lead == 1:
                # Chunk r along `dim` is already contiguous chunk r in flat memory: zero-copy 1-phase RS
                out_shape = list(x.shape)
                out_shape[dim] = chunk
                return self.base.reduce_scatter_flat(x).view(out_shape)
            # Multi-row dim > 0 (e.g., [M, 96, 512] dim=1): bring scatter axis to dim 0 so rank r's chunk is flat-contiguous
            xt = x.movedim(dim, 0).contiguous()
            rs_flat = self.base.reduce_scatter_flat(xt)
            return rs_flat.view(chunk, *xt.shape[1:]).movedim(0, dim).contiguous()
        full = self.base.all_reduce(x)
        return full.narrow(dim, self.rank * chunk, chunk).contiguous()

    # -- the runtime's capture state and health belong to the TP group's object (entered / checked there)
    def capture(self):
        return contextlib.nullcontext()

    def check_health(self) -> None:
        self.base.check_health()


def reduce_scatter_reference(per_rank: list, dim: int) -> list:
    """What reduce_scatter returns on each rank, from the ranks' inputs (CPU reference for the tests): fp32 sum in rank order, one rounding,
    rank r keeps chunk r along `dim`."""
    acc = per_rank[0].float()
    for t in per_rank[1:]:
        acc = acc + t.float()
    full = acc.to(per_rank[0].dtype)
    w = len(per_rank)
    chunk = full.shape[dim] // w
    return [full.narrow(dim, r * chunk, chunk).contiguous() for r in range(w)]


def maybe_attach(existing, cpu_group, device: torch.device, unique_name: str | None):
    """Called by CudaCommunicator.__init__ right after patch 018's maybe_create. Returns `existing` for every group but an eligible "dcp" one."""
    global _ACTIVE_DCP
    if existing is not None:
        return existing
    if os.environ.get(_ENV, "0") != "1":
        return None
    if not unique_name or unique_name.split(":")[0] != "dcp":
        return None
    if cpu_group is None or dist.get_world_size(cpu_group) < 2:
        return None
    rs_mode = os.environ.get(_ENV_RS, "ar")
    if rs_mode not in ("ar", "rs1", "nccl"):
        raise ValueError(f"[patch-019] {_ENV_RS}={rs_mode!r}: allowed values are 'ar', 'rs1' and 'nccl'")
    import vllm._gb10_roce as roce

    base = roce._ACTIVE
    if base is None:
        raise RuntimeError(f"[patch-019] {_ENV}=1 needs the TP group's RoCE runtime (VLLM_GB10_ROCE=1, TP > 1); none is active")
    ws, rank = dist.get_world_size(cpu_group), dist.get_rank(cpu_group)
    if ws != base.world_size or rank != base.rank or torch.device(device) != torch.device(base.device):
        raise RuntimeError(f"[patch-019] the DCP group (world {ws}, rank {rank}, {device}) is not the TP group (world {base.world_size}, "
                           f"rank {base.rank}, {base.device}); {_ENV}=1 supports DCP = TP with PCP = 1 only")
    view = GB10RoceDcp(base, rs_mode)
    _ACTIVE_DCP = view
    rs_desc = {"ar": "all-reduce + own chunk", "rs1": "1-phase reduce-scatter (two-shot)", "nccl": "NCCL"}[rs_mode]
    roce.logger.info("[patch-019] DCP collectives on the TP group's RoCE runtime (group %s, world %d; all-gather shard <= %d B; "
                     "reduce-scatter: %s)", unique_name, ws, base.ag_max, rs_desc)
    return view
