# SPDX-License-Identifier: AGPL-3.0-or-later
"""vllm_exl3_k3 -- EXL3 serving of Kimi K3 in vLLM (TP=8, pre-sliced k3pack-1 weights).

Importing this package must stay free of vLLM / CUDA imports: layout.py, packfmt.py and the pack tool use it on machines without them.
`register()` is the entry point of the vllm.general_plugins group (called once in every vLLM process); it imports the vLLM-bound modules lazily.
"""
__version__ = "0.1.0"


def register() -> None:
    from .plugin import register_all
    register_all()
