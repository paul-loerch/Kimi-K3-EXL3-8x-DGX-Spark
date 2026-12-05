# SPDX-License-Identifier: AGPL-3.0-or-later
"""Append-only JSON-lines log for the ledger. One record per line: `<crc32 of the json, 8 hex> <json>`. A torn LAST line (crash while writing) is
dropped; any other damage raises LedgerCorrupt (strict) or is skipped (strict=False). Records are never rewritten; compaction writes a new file."""
from __future__ import annotations

import json
import os
import zlib


class LedgerCorrupt(RuntimeError):
    pass


class Store:
    def __init__(self, path: str, fsync: bool = False):
        self.path = path
        self.fsync = fsync
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def append(self, rec: dict) -> None:
        body = json.dumps(rec, separators=(",", ":"), ensure_ascii=False)
        line = f"{zlib.crc32(body.encode('utf-8')):08x} {body}\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())

    def load(self, strict: bool = True) -> list:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "rb") as f:
            raw = f.read()
        lines = raw.split(b"\n")
        torn_tail = not raw.endswith(b"\n") and lines and lines[-1] != b""
        if lines and lines[-1] == b"":
            lines.pop()
        out = []
        for i, ln in enumerate(lines):
            last = i == len(lines) - 1
            try:
                crc, _, body = ln.partition(b" ")
                if int(crc, 16) != zlib.crc32(body):
                    raise ValueError("crc")
                out.append(json.loads(body.decode("utf-8")))
            except Exception as e:                                   # noqa: BLE001
                if last and torn_tail:
                    break                                            # torn final write: the record never existed
                if strict:
                    raise LedgerCorrupt(f"{self.path}: record {i + 1} is damaged ({e})") from e
        return out

    def repair(self) -> int:
        """Rewrite the file without a torn tail / damaged lines; returns the number of dropped lines."""
        recs = self.load(strict=False)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in recs:
                body = json.dumps(r, separators=(",", ":"), ensure_ascii=False)
                f.write(f"{zlib.crc32(body.encode('utf-8')):08x} {body}\n")
            f.flush()
            os.fsync(f.fileno())
        with open(self.path, "rb") as f:
            n_old = f.read().count(b"\n")
        os.replace(tmp, self.path)
        return max(0, n_old - len(recs))
