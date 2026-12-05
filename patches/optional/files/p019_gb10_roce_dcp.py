# SPDX-License-Identifier: Apache-2.0
"""Optional patch 019 -- DCP all-gather / reduce-scatter through the GB10 RoCE runtime (applied by xpatch.py after patch 018; why and what:
files/gb10_roce_dcp.py, installed as vllm/_gb10_roce_dcp.py by the wrapper). Inert unless VLLM_GB10_ROCE_DCP=1.

Edits (one file, patch 018's result):
  distributed/device_communicators/cuda_communicator.py
     __init__        self._gb10_roce = maybe_attach(self._gb10_roce, ...)   ("dcp" group: a view of the TP runtime; every other group: unchanged)
     reduce_scatter  eligible tensors -> the view's reduce_scatter (all-reduce + own chunk); patch 018's all_gather hook serves the all-gathers
"""
ID = "019"
TAG = "gb10-roce-dcp"
M = f"# [patch-{ID} {TAG}]"

COMM_P018_SHA = "4c8688519c281bd88e6971027284ca15cce10538dc9a31bf6e0b0be555867cce"

INIT_OLD = "        self._gb10_roce = _gb10_roce_create(self.cpu_group, self.device, self.unique_name)\n"
INIT_NEW = INIT_OLD + (
    f"        {M} opt-in: VLLM_GB10_ROCE_DCP=1 -> the dcp group uses the tp group's RoCE runtime\n"
    "        from vllm._gb10_roce_dcp import maybe_attach as _gb10_roce_dcp_attach\n"
    "        self._gb10_roce = _gb10_roce_dcp_attach(self._gb10_roce, self.cpu_group, self.device, self.unique_name)\n"
)
RS_OLD = "    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):\n"
RS_NEW = RS_OLD + (
    f"        {M}\n"
    "        _gb10_roce = getattr(self, '_gb10_roce', None)\n"
    "        _gb10_rs = getattr(_gb10_roce, 'should_rs', None)\n"
    "        if _gb10_rs is not None and _gb10_rs(input_, dim):\n"
    "            return _gb10_roce.reduce_scatter(input_, dim)\n"
)

EDITS = [
    ("distributed/device_communicators/cuda_communicator.py", COMM_P018_SHA, INIT_OLD, INIT_NEW),
    ("distributed/device_communicators/cuda_communicator.py", COMM_P018_SHA, RS_OLD, RS_NEW),
]
