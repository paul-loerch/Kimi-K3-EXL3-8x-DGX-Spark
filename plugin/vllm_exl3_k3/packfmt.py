# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small file-format helpers shared by the pack tool, the validator and the loader (safetensors headers, dtypes, atomic writes).

No vLLM import. torch is imported lazily so that header-only operations (listing, validation of shapes) also work without it.
"""
from __future__ import annotations

import json
import os
import struct
import zlib

ST_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "U16": 2, "U32": 4, "BOOL": 1}
LAYOUT_TO_ST = {"i16": "I16", "f16": "F16", "bf16": "BF16", "f32": "F32", "i32": "I32"}
ST_TO_LAYOUT = {v: k for k, v in LAYOUT_TO_ST.items()}


def read_header(path: str) -> dict:
    """Safetensors header of `path`: {name: {"dtype": "F16", "shape": [...], "data_offsets": [a, b]}} (+ "__metadata__").
    Reads only the first bytes of the file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 2**20:
            raise ValueError(f"{path}: implausible safetensors header size {n}")
        return json.loads(f.read(n))


def tensor_nbytes(info: dict) -> int:
    n = ST_DTYPE_BYTES[info["dtype"]]
    for s in info["shape"]:
        n *= s
    return n


def torch_dtype(layout_dtype: str):
    import torch
    return {"i16": torch.int16, "f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32, "i32": torch.int32}[layout_dtype]


def layout_dtype_of(t) -> str:
    import torch
    return {torch.int16: "i16", torch.float16: "f16", torch.bfloat16: "bf16", torch.float32: "f32", torch.int32: "i32"}[t.dtype]


def atomic_save(tensors: dict, path: str, metadata: dict | None = None) -> int:
    """safetensors.torch.save_file to path.tmp, fsync, rename. Returns the file size."""
    from safetensors.torch import save_file
    tmp = f"{path}.tmp.{os.getpid()}"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp, metadata=metadata or {})
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return os.path.getsize(path)


def crc32_file(path: str, chunk: int = 64 << 20) -> int:
    c = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            c = zlib.crc32(b, c)
    return c & 0xFFFFFFFF


def atomic_write_json(path: str, obj) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
