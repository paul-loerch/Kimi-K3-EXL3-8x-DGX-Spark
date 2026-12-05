# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in dump of the two-shot all-reduce runtime's own counters (B24 item c; PROFILE-rc0.md section 2: "Patch 018 has the counters
... but nothing in the engine reads them out").

    K3_COLL_PROF=<dir>         enable; every worker writes <dir>/r<rank>/coll-<n>.json (+ .npz with the raw rows)
    K3_COLL_PROF_EVERY=<N>     dump every N engine steps (default 0 = only on a trigger)
    trigger                    `touch <dir>/dump` on the node: every worker of that node dumps once at its next check (the file's mtime is the
                               trigger id; checked every 32 steps)
    K3_COLL_PROF_RAW=0         summary only (no .npz)

What is read (patches/files/gb10_twoshot.py, unchanged): `stats()` always; `proxy_profile()` + `proxy_arrivals()` when the runtime was
started with GB10_TWOSHOT_PROFILE=1; `gpu_profile()` with GB10_TWOSHOT_GPU_PROFILE=1 (both are launch-time switches of patch 018 and cost a
few timestamp stores per op). Without them the dump holds the counters only.

The hook: patch 018 calls `vllm._gb10_roce.check_health()` once per engine step in every worker (AsyncOutput.get_output, after the step's copy
event). `install()` wraps that module function; the wrapper calls the original first, so the fail-closed check is unchanged. The dump runs
between steps on the host (rings of 8192 ops = ~29 decode steps at 279 two-shot calls per step), never inside a CUDA graph.

The split per op (`summarize`, pure numpy, CPU-tested). Two clocks are involved (GPU globaltimer, the proxy's cntvct), so only durations
taken on ONE clock are combined:
    GPU    stage      entry -> input staged in pinned memory
           bell       staged -> doorbell rung
           spin       doorbell rung -> every rank's reduced chunk seen (this is what the profile sees as "the collective")
           copy       spin done -> output copied
           total      entry -> epoch store
    proxy  notice     (not measurable across clocks; it is inside `spin - own`)
           post1      bell seen -> phase 1 posted
           wait1      phase 1 posted -> every peer's first piece in     (waiting for the slowest rank's phase 1)
           reduce     every peer in -> last piece reduced and posted
           flag       last piece posted -> own flag stored
           own        bell seen -> own flag stored
    mixed  spin_minus_own = GPU spin - proxy own: doorbell notice latency + the wire + waiting for the SLOWEST rank's phase 2
    arrivals: per peer, first-seen time of its phase-1 flag minus the own bell-seen time; the peer with the largest value is the op's
              slowest rank (histogram `slowest_peer`).
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import time

log = logging.getLogger("vllm.k3.collprof")

ENV = "K3_COLL_PROF"
ROCE_MODULE = "vllm._gb10_roce"          # installed by patch 018 at container start (not part of the image: imported by name)
RING = 8192
CHECK_EVERY = 32
_state = {"installed": False, "steps": 0, "dumps": 0, "trigger_mtime": None, "orig": None}


def _pct(a, q):
    import numpy as np
    return float(np.percentile(a, q)) if len(a) else 0.0


def _dist(a) -> dict:
    """ns -> us summary of one duration column"""
    import numpy as np
    a = np.asarray(a, dtype=np.float64) / 1e3
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p50": round(_pct(a, 50), 3), "p95": round(_pct(a, 95), 3),
            "max": round(float(a.max()), 3), "sum_ms": round(float(a.sum()) / 1e3, 4)}


def summarize(proxy, gpu, arrivals=None, rank: int | None = None) -> dict:
    """proxy: [n, 8] rows of GB10TwoShotAllReduce.proxy_profile() (seq, bell seen, phase 1 posted, peers in, first piece reduced, last piece
    posted, flag stored, nbytes; ns). gpu: [m, 8] rows of gpu_profile() (seq, entry, staged, doorbell section done, doorbell rung, spin done,
    copy done, epoch store; ns; rows with seq 0 unused). arrivals: [n, W] rows of proxy_arrivals() or None. Either table may be empty.
    Returns {"ops", "by_bytes": {nbytes: {...}}, "all": {...}} with durations in us."""
    import numpy as np
    proxy = np.asarray(proxy, dtype=np.int64).reshape(-1, 8)
    gpu = np.asarray(gpu, dtype=np.int64).reshape(-1, 8)
    gpu = gpu[gpu[:, 0] != 0]
    proxy = proxy[proxy[:, 0] != 0]
    if arrivals is not None:
        arrivals = np.asarray(arrivals, dtype=np.int64)
        arrivals = arrivals[: proxy.shape[0]] if arrivals.shape[0] >= proxy.shape[0] else None
    gidx = {int(s): i for i, s in enumerate(gpu[:, 0])}

    def block(rows_p, rows_arr):
        out = {"ops": int(rows_p.shape[0])}
        if rows_p.shape[0]:
            out["proxy"] = {
                "post1": _dist(rows_p[:, 2] - rows_p[:, 1]), "wait1": _dist(rows_p[:, 3] - rows_p[:, 2]),
                "reduce": _dist(rows_p[:, 5] - rows_p[:, 3]), "flag": _dist(rows_p[:, 6] - rows_p[:, 5]), "own": _dist(rows_p[:, 6] - rows_p[:, 1])}
        match = [(i, gidx[int(s)]) for i, s in enumerate(rows_p[:, 0]) if int(s) in gidx]
        if match:
            g = gpu[[j for _, j in match]]
            p = rows_p[[i for i, _ in match]]
            spin = g[:, 5] - g[:, 4]
            out["gpu"] = {"stage": _dist(g[:, 2] - g[:, 1]), "bell": _dist(g[:, 4] - g[:, 2]), "spin": _dist(spin),
                          "copy": _dist(g[:, 6] - g[:, 5]), "total": _dist(g[:, 7] - g[:, 1])}
            out["spin_minus_own"] = _dist(spin - (p[:, 6] - p[:, 1]))
            out["matched"] = len(match)
        if rows_arr is not None and rows_arr.shape[0]:
            rel = rows_arr - rows_p[:, 1:2]
            if rank is not None and 0 <= rank < rel.shape[1]:
                rel[:, rank] = np.iinfo(np.int64).min                    # the own column is 0 in the raw rows: never the slowest
            seen = rows_arr != 0
            if rank is not None and 0 <= rank < rel.shape[1]:
                seen[:, rank] = False
            rel = np.where(seen, rel, np.iinfo(np.int64).min)
            slow = rel.argmax(axis=1)
            out["slowest_peer"] = {int(k): int(v) for k, v in zip(*np.unique(slow, return_counts=True))}
            out["slowest_arrival"] = _dist(rel.max(axis=1))
            first = np.where(seen, rows_arr - rows_p[:, 1:2], np.iinfo(np.int64).max).min(axis=1)
            out["rank_skew"] = _dist(rel.max(axis=1) - first)                 # last peer's phase 1 minus the first peer's
        return out

    res = {"ops": int(proxy.shape[0]), "gpu_rows": int(gpu.shape[0]), "by_bytes": {}}
    if proxy.shape[0] == 0 and gpu.shape[0]:
        spin = gpu[:, 5] - gpu[:, 4]
        res["all"] = {"ops": 0, "gpu": {"stage": _dist(gpu[:, 2] - gpu[:, 1]), "bell": _dist(gpu[:, 4] - gpu[:, 2]), "spin": _dist(spin),
                                        "copy": _dist(gpu[:, 6] - gpu[:, 5]), "total": _dist(gpu[:, 7] - gpu[:, 1])}}
        return res
    res["all"] = block(proxy, arrivals)
    for nb in sorted(set(int(x) for x in proxy[:, 7])):
        sel = proxy[:, 7] == nb
        res["by_bytes"][nb] = block(proxy[sel], arrivals[sel] if arrivals is not None else None)
    return res


def collect(rt) -> tuple[dict, dict]:
    """(summary, raw arrays) of one GB10TwoShotAllReduce runtime; tolerates a runtime started without the profile switches."""
    import numpy as np
    raw: dict = {}
    summary: dict = {"stats": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)) for k, v in rt.stats().items()}}
    rank = int(summary["stats"].get("rank", -1))
    proxy = np.zeros((0, 8), dtype=np.int64)
    gpu = np.zeros((0, 8), dtype=np.int64)
    arr = None
    if getattr(rt, "_profile", False):
        proxy = np.asarray(rt.proxy_profile(), dtype=np.int64)
        arr = np.asarray(rt.proxy_arrivals(), dtype=np.int64)
        raw["proxy"], raw["arrivals"] = proxy, arr
    if getattr(rt, "_gpu_profile", False):
        gpu = np.asarray(rt.gpu_profile(), dtype=np.int64)
        raw["gpu"] = gpu
    summary["profile"] = {"proxy": bool(getattr(rt, "_profile", False)), "gpu": bool(getattr(rt, "_gpu_profile", False))}
    summary["split"] = summarize(proxy, gpu, arr, rank if rank >= 0 else None)
    return summary, raw


def dump(out_dir: str, runtime=None, tag: str | None = None) -> str | None:
    """Write one dump of the active runtime (or `runtime`); returns the JSON path, None if there is no two-shot runtime."""
    if runtime is None:
        try:
            R = importlib.import_module(ROCE_MODULE)
        except Exception:                                                          # noqa: BLE001
            return None
        act = getattr(R, "_ACTIVE", None)
        runtime = getattr(act, "twoshot", None) if act is not None else None
    if runtime is None:
        return None
    summary, raw = collect(runtime)
    rank = summary["stats"].get("rank", 0)
    d = os.path.join(out_dir, f"r{rank}")
    os.makedirs(d, exist_ok=True)
    n = _state["dumps"]
    _state["dumps"] += 1
    name = f"coll-{tag}" if tag else f"coll-{n:04d}"
    summary.update(time=time.time(), engine_steps=_state["steps"], host=os.uname().nodename)
    path = os.path.join(d, name + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(path + ".tmp", path)
    if raw and os.environ.get("K3_COLL_PROF_RAW", "1") == "1":
        import numpy as np
        np.savez_compressed(os.path.join(d, name + ".npz"), **raw)
    return path


def _due(out_dir: str, every: int) -> bool:
    s = _state["steps"]
    if every > 0 and s % every == 0:
        return True
    if s % CHECK_EVERY:
        return False
    try:
        m = os.stat(os.path.join(out_dir, "dump")).st_mtime_ns
    except OSError:
        return False
    if m != _state["trigger_mtime"]:
        _state["trigger_mtime"] = m
        return True
    return False


def install() -> bool:
    """Called from register_all(); wraps vllm._gb10_roce.check_health when K3_COLL_PROF is set. Returns True if installed."""
    out_dir = os.environ.get(ENV, "").strip()
    if not out_dir:
        return False
    if _state["installed"]:
        return True
    try:
        R = importlib.import_module(ROCE_MODULE)
    except Exception:                                                              # noqa: BLE001  (image without patch 018: nothing to read)
        log.warning("[k3 collprof] %s is set but vllm._gb10_roce is not importable (patch 018 not applied); no dumps", ENV)
        return False
    every = int(os.environ.get("K3_COLL_PROF_EVERY", "0"))
    orig = R.check_health

    def check_health():
        orig()                                                                     # fail-closed check first, unchanged
        _state["steps"] += 1
        if _due(out_dir, every):
            try:
                p = dump(out_dir)
                if p:
                    log.info("[k3 collprof] wrote %s", p)
            except Exception:                                                      # noqa: BLE001  (diagnostics must never stop serving)
                log.exception("[k3 collprof] dump failed")

    R.check_health = check_health
    _state.update(installed=True, orig=orig)
    log.info("[k3 collprof] two-shot counter dumps on -> %s (every %d steps; trigger file %s/dump)", out_dir, every, out_dir)
    return True
