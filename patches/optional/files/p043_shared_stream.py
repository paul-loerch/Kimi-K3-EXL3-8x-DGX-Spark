# SPDX-License-Identifier: Apache-2.0
"""Optional patch 043 -- reuse one capture stream per device in vllm.distributed.parallel_state.graph_capture(device).

Opt-in: VLLM_GB10_SHARED_CAPTURE_STREAM=1 (inert when unset/0).
Pinned to distributed/parallel_state.py as patch 018 leaves it.
"""
ID = "043"
TAG = "shared-capture-stream"
M = f"# [patch-{ID} {TAG}]"

PS_SHA = "a048d45869b27c3869fa1231211596f234b6eab69e2fcaf069d4f99dcbb16b72"
_PS = "distributed/parallel_state.py"

OLD_DEF = (
    "@contextmanager\n"
    "def graph_capture(device: torch.device):\n"
)
NEW_DEF = (
    f"{M} VLLM_GB10_SHARED_CAPTURE_STREAM=1: one capture stream per device across graph_capture(device) calls\n"
    "import os as _p043_os  # noqa: E402\n"
    "\n"
    "_P043_SHARED_STREAM = _p043_os.environ.get(\"VLLM_GB10_SHARED_CAPTURE_STREAM\", \"0\").strip().lower() in (\"1\", \"true\", \"yes\", \"on\")\n"
    "_P043_STREAMS: dict = {}\n"
    "\n"
    "\n"
    "def _p043_capture_stream(device):\n"
    "    dev = torch.device(device)\n"
    "    key = (dev.type, dev.index if dev.index is not None else torch.cuda.current_device())\n"
    "    stream = _P043_STREAMS.get(key)\n"
    "    if stream is None:\n"
    "        stream = _P043_STREAMS[key] = torch.cuda.Stream(device=device)\n"
    "    return stream\n"
    "\n"
    "\n"
) + OLD_DEF

OLD_CTX = "    context = GraphCaptureContext(torch.cuda.Stream(device=device))\n"
NEW_CTX = (
    f"    {M} VLLM_GB10_SHARED_CAPTURE_STREAM=1: reuse cached capture stream of this device\n"
    "    context = GraphCaptureContext(\n"
    "        _p043_capture_stream(device) if _P043_SHARED_STREAM else torch.cuda.Stream(device=device)\n"
    "    )\n"
)

EDITS = [
    (_PS, PS_SHA, OLD_DEF, NEW_DEF),
    (_PS, PS_SHA, OLD_CTX, NEW_CTX),
]
