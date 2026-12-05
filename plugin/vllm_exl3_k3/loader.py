# SPDX-License-Identifier: AGPL-3.0-or-later
"""`--load-format k3pack`: loads a k3pack-1 directory (one TP rank) into the model.

* rank/*.safetensors   plugin-owned parameters, already cut for this rank, names == vLLM parameter names: copied straight into the parameters.
* common/*.safetensors unsliced tensors with the converter's names (norms, conv1d, A_log, dt_bias, kv_b_proj, embeddings, ...): fed through the
                       parameters' own vLLM weight loaders (so decode-buffer side effects and narrowing by TP rank stay vLLM's business).

Every model parameter must be covered exactly once, the manifest must name this very TP rank and size, and every tensor is checked for shape and
dtype before it is copied; a mismatch names the tensor, the file and the expectation.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time

import torch
from safetensors import safe_open

from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from . import layout as L
from . import mem2

log = logging.getLogger("vllm.k3")

SIDECAR_DIR = os.sep + mem2.SIDECAR_DIR + os.sep
_CONV = {"q_conv1d": 0, "k_conv1d": 1, "v_conv1d": 2}
STRICT = os.environ.get("K3_LOAD_STRICT", "1") == "1"
IGNORE_RE = re.compile(os.environ.get("K3_LOAD_IGNORE", r"^$"))
DEFAULT_VISION_WEIGHTS = "/srv/models/kimi-k3-exl3/vision/vision.safetensors"


def _drop_cache(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def load_vision_into(
    model: torch.nn.Module,
    vision_path: str | None = None,
    *,
    strict: bool = True,
) -> dict:
    """Load standalone BF16 vision_tower + mm_projector sidecar into `model`.

    Uses `model.hf_to_vllm_mapper` (mm_projector.proj.0 -> linear_1, proj.2 -> linear_2)
    and each parameter's vLLM `weight_loader`, drops OS page cache (posix_fadvise DONTNEED),
    and verifies 100% of `vision_tower.*` and `mm_projector.*` parameters are loaded.
    """
    path = vision_path or os.environ.get("K3_VISION_WEIGHTS", DEFAULT_VISION_WEIGHTS)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found: standalone BF16 vision sidecar required when language_model_only=False "
            "(set K3_VISION_WEIGHTS or pass --language-model-only)"
        )
    params = dict(model.named_parameters())
    vision_params = {n for n in params if n.startswith(("vision_tower.", "mm_projector."))}
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    covered: set[str] = set()
    errors: list[str] = []
    nbytes = 0
    t0 = time.time()

    with safe_open(path, framework="pt", device="cpu") as f:
        def _iter_weights():
            for name in f.keys():
                yield name, f.get_tensor(name)

        weight_iter = mapper.apply(_iter_weights()) if mapper is not None else _iter_weights()
        for target, t in weight_iter:
            p = params.get(target)
            if p is None:
                errors.append(f"{path}: vision tensor maps to {target} which has no parameter in the model")
                continue
            if t.dtype != p.dtype:
                errors.append(
                    f"{target}: vision sidecar has {t.dtype}{tuple(t.shape)}, "
                    f"model parameter is {p.dtype}{tuple(p.shape)} ({os.path.basename(path)})"
                )
                continue
            loader = getattr(p, "weight_loader", default_weight_loader)
            try:
                loader(p, t)
            except Exception as e:                                           # noqa: BLE001
                errors.append(f"{target}: vLLM vision weight loader failed: {type(e).__name__}: {e}")
                continue
            nbytes += p.numel() * p.element_size()
            if target in covered:
                errors.append(f"{target}: provided twice by vision sidecar")
            covered.add(target)

    _drop_cache(path)

    missing_vis = sorted(n for n in vision_params if n not in covered and not IGNORE_RE.match(n))
    if missing_vis:
        errors.append(
            f"{len(missing_vis)} vision parameters were not provided by {path}, e.g. {missing_vis[:6]}"
        )
    if errors and strict:
        msg = "k3pack vision load problems:\n  " + "\n  ".join(errors[:30]) + (
            f"\n  ... {len(errors) - 30} more" if len(errors) > 30 else ""
        )
        raise RuntimeError(msg)
    log.info(
        "[k3pack] loaded %d/%d vision parameters (%.2f MiB) from %s in %.2f s",
        len(covered), len(vision_params), nbytes / 2**20, path, time.time() - t0,
    )
    return {"covered": covered, "bytes": nbytes, "errors": errors, "path": path}


def load_pack_into(model: torch.nn.Module, pack: str, tp: int, rank: int, language_model_only: bool = True, vision_path: str | None = None) -> dict:
    man_path = os.path.join(pack, "k3pack.json")
    if not os.path.exists(man_path):
        raise FileNotFoundError(f"{man_path} not found: {pack} is not a k3pack-1 directory")
    man = json.load(open(man_path))
    if man.get("format") not in L.FORMATS:
        raise ValueError(f"{pack}: format {man.get('format')!r}, expected one of {L.FORMATS}")
    if not man.get("complete", False):
        raise ValueError(f"{pack}: the pack is marked incomplete (a partial --layers run)")
    if man["tp_size"] != tp or man["tp_rank"] != rank:
        raise ValueError(f"{pack} is the pack of TP rank {man['tp_rank']} of {man['tp_size']}, but this process is TP rank {rank} of {tp}: "
                         f"the wrong node holds this directory (or the node/rank assignment changed)")
    groups_doc = _load_groups(pack, man)
    params = dict(model.named_parameters())
    side = mem2.plan(pack, man)                                  # None unless K3_SCALE8 / K3_EMB8 is on: then some pack tensors come from PACK/mem2 instead
    skip = side.skip if side is not None else frozenset()
    covered: set[str] = set()
    errors: list[str] = []
    nbytes = 0
    t0 = time.time()

    def load_rank_file(path: str):
        nonlocal nbytes
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in skip and SIDECAR_DIR not in path:
                    continue
                p = params.get(name)
                if p is None:
                    errors.append(f"{path}: tensor {name} has no parameter in the model")
                    continue
                t = f.get_tensor(name)
                if tuple(t.shape) != tuple(p.shape) or t.dtype != p.dtype:
                    errors.append(f"{name}: pack has {t.dtype}{tuple(t.shape)}, model parameter is {p.dtype}{tuple(p.shape)} ({os.path.basename(path)})")
                    continue
                p.data.copy_(t)
                nbytes += t.numel() * t.element_size()
                if name in covered:
                    errors.append(f"{name}: provided twice")
                covered.add(name)

    def load_common_file(path: str):
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in f.keys():
                if name in skip:
                    continue
                shard = None
                target = name
                for key, sid in _CONV.items():
                    if f".{key}." in name:
                        target, shard = name.replace(f".{key}.", ".conv1d."), sid
                p = params.get(target)
                if p is None:
                    errors.append(f"{path}: common tensor {name} has no parameter {target}")
                    continue
                t = f.get_tensor(name)
                loader = getattr(p, "weight_loader", default_weight_loader)
                try:
                    if shard is None:
                        loader(p, t)
                    else:
                        loader(p, t, shard)
                except Exception as e:                                       # noqa: BLE001
                    errors.append(f"{name}: vLLM weight loader failed: {type(e).__name__}: {e}")
                    continue
                if target in covered and shard is None:
                    errors.append(f"{target}: provided twice")
                covered.add(target)

    for sub, fn in (("common", load_common_file), ("rank", load_rank_file)):
        files = sorted(rel for rel in man["files"] if rel.startswith(sub + "/"))
        for k, rel in enumerate(files):
            path = os.path.join(pack, rel)
            if os.path.getsize(path) != man["files"][rel]["size"]:
                errors.append(f"{rel}: size {os.path.getsize(path)} != manifest {man['files'][rel]['size']}")
                continue
            fn(path)
            _drop_cache(path)
            if (k + 1) % 20 == 0 or k + 1 == len(files):
                dt = time.time() - t0
                log.info("[k3pack] %s %d/%d files, %.1f GiB plugin-owned so far, %.1f s", sub, k + 1, len(files), nbytes / 2**30, dt)
    if side is not None:
        for path in side.files:
            load_rank_file(path)
            _drop_cache(path)
    if not language_model_only:
        vis = load_vision_into(model, vision_path=vision_path, strict=False)
        dup = covered & vis["covered"]
        if dup:
            errors.append(f"vision parameters provided by both pack and vision sidecar: {sorted(dup)[:6]}")
        covered |= vis["covered"]
        nbytes += vis["bytes"]
        errors += vis["errors"]
    missing = [n for n in params if n not in covered and not IGNORE_RE.match(n)
               and not (language_model_only and n.startswith(("vision_tower.", "mm_projector.")))]
    if missing:
        errors.append(f"{len(missing)} model parameters were not provided by the pack, e.g. {missing[:6]}")
    errors += _attach_groups(model, groups_doc, man)
    if errors:
        msg = "k3pack load problems:\n  " + "\n  ".join(errors[:30]) + (f"\n  ... {len(errors) - 30} more" if len(errors) > 30 else "")
        if STRICT:
            raise RuntimeError(msg)
        log.error(msg)
    log.info("[k3pack] loaded %d parameters (%.2f GiB plugin-owned) in %.1f s", len(covered), nbytes / 2**30, time.time() - t0)
    return {"covered": covered, "bytes": nbytes}


def _load_groups(pack: str, man: dict) -> dict | None:
    """k3groups.json of a v1.2 pack (None for k3pack-1); its identity hash must equal the manifest's (a pack assembled from two packer runs fails)"""
    km = L.KMap.from_json(man.get("kmap"))
    fmt = L.pack_format(km)
    if man.get("format") != fmt:
        raise ValueError(f"{pack}: manifest format {man.get('format')!r} but its K map implies {fmt!r}")
    if fmt == L.FORMAT:
        return None
    from . import groups as G
    path = os.path.join(pack, L.GROUPS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: a {L.FORMAT_GROUPED} pack needs the expert order of its mixed layers")
    doc = json.load(open(path))
    sha = G.groups_sha256(doc)
    if sha != man.get("expert_groups_sha256"):
        raise ValueError(f"{path}: identity hash {sha[:16]} != manifest {str(man.get('expert_groups_sha256'))[:16]}")
    return doc


def _attach_groups(model: torch.nn.Module, doc: dict | None, man: dict) -> list[str]:
    """Check every MoE block's groups against k3groups.json, hand the order to the modules (diagnostics), and make sure all TP ranks hold the
    same permutation: the router logits are summed over the ranks, so one rank with a different order would silently mix rows of different
    experts. Returns load errors."""
    from .moe import Exl3LatentExperts
    errs: list[str] = []
    layers = {int(k): v for k, v in ((doc or {}).get("layers") or {}).items()}
    seen = set()
    for name, mod in model.named_modules():
        if not isinstance(mod, Exl3LatentExperts):
            continue
        m = re.search(r"layers\.(\d+)\.", name)
        i = int(m.group(1)) if m else -1
        ent = layers.get(i)
        if mod.grouped != (ent is not None):
            errs.append(f"layer {i}: model block is {'grouped' if mod.grouped else 'uniform'}, {L.GROUPS_FILE} {'lists' if ent else 'does not list'} it")
            continue
        if ent is None:
            continue
        want = [[g.gw, g.dw, g.hi - g.lo] for g in mod.groups]
        if [list(map(int, g)) for g in ent["groups"]] != want:
            errs.append(f"layer {i}: groups {ent['groups']} in {L.GROUPS_FILE}, the model block has {want}")
        mod.expert_order = [int(e) for e in ent["order"]]
        seen.add(i)
    missing = sorted(set(layers) - seen)
    if missing:
        errs.append(f"{L.GROUPS_FILE} lists layers without a grouped MoE block: {missing[:8]}")
    # every rank enters the check, also a uniform pack (hash 0) and a rank whose local checks failed (flag), so no rank waits forever
    sha = man.get("expert_groups_sha256") if doc is not None else None
    errs += _same_on_all_ranks(sha or "0" * 64, bad=bool(errs))
    return errs


CHECK_MAGIC = "k3-expert-order-1"      # every rank's record carries it, so a missing, empty or all-zero row can never pass for a record


def _tp_position() -> tuple[int, int]:
    """(this rank's position in the TP group, the group's size)"""
    from vllm.distributed.parallel_state import get_tp_group
    g = get_tp_group()
    return int(g.rank_in_group), int(g.world_size)


def _gather_rank_records(rec: dict, world: int) -> list:
    """Every TP rank's record, in rank order, over the TP group's CPU process group (gloo, the transport of vLLM's own cross-rank file checks).

    It BLOCKS until every rank has entered. That is the point: each rank arrives here when ITS loading ends, and the ranks end 20-40 s apart.
    Until 2026-11-21 this was a TP all-gather of five numbers, which the patched image sends over the small-message RoCE path; that path waits
    a spin count (B12X_ROCE_SPIN_LIMIT, 20,000,000 = about 10 s) and then gives up WITHOUT raising: the runtime is poisoned, the output buffer
    is not filled, and the worker dies at its next small collective (the first 16-row forward of the warm-up). Boots 1 and 2 of that night."""
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group
    rows: list = [None] * world
    dist.all_gather_object(rows, rec, group=get_tp_group().cpu_group)
    return rows


def _judge_rank_records(rows: list, me: int, mine: dict) -> list[str]:
    """The decision of the cross-rank check, on the gathered rows (pure; tests/test_moe_groups.py). A row that is not a well-formed record of
    the rank at its position FAILS: the old comparison only held the rows against each other, so an unfilled (all-zero) buffer passed."""
    def ok(r: int, x) -> bool:
        return (isinstance(x, dict) and x.get("magic") == CHECK_MAGIC and x.get("rank") == r and isinstance(x.get("bad"), bool)
                and isinstance(x.get("sha"), str) and len(x["sha"]) == 64)
    broken = [r for r, x in enumerate(rows) if not ok(r, x)]
    if broken:
        return [f"the expert-order check got no valid record from TP rank(s) {broken} of {len(rows)} (got {[repr(rows[r])[:60] for r in broken[:3]]}): "
                "refusing to load without having seen every rank's expert order"]
    if rows[me] != mine:
        return [f"the expert-order check returned {rows[me]!r} at this rank's own position {me}, sent {mine!r}: the gather is not trustworthy"]
    failed = [r for r, x in enumerate(rows) if x["bad"]]
    if failed and not mine["bad"]:
        return [f"TP ranks {failed} failed their expert-group checks (see their logs)"]
    if any(x["sha"] != mine["sha"] for x in rows):
        return [f"the TP ranks hold different expert orders (k3groups hashes {[x['sha'][:12] for x in rows]}): "
                "every rank must be cut from the same width map by the same packer run"]
    return []


def _same_on_all_ranks(sha: str, bad: bool = False) -> list[str]:
    """Every TP rank must hold the same expert order (`sha` = the manifest's expert_groups_sha256, 64 zeros for a pack without groups). Every
    rank enters, also a uniform pack and a rank whose local checks failed (`bad`), so no rank waits for one that never comes. One log line per
    rank says what was agreed, so a boot shows that the check ran."""
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() <= 1:
            return []
        t0 = time.time()
        me, world = _tp_position()
        mine = {"magic": CHECK_MAGIC, "rank": me, "sha": str(sha), "bad": bool(bad)}
        rows = _gather_rank_records(mine, world)
    except Exception as e:                                                       # noqa: BLE001
        return [f"could not compare the expert order across TP ranks ({type(e).__name__}: {e}); refusing to load without that check"]
    errs = _judge_rank_records(rows, me, mine)
    if not errs:
        what = "no expert groups (uniform pack)" if set(sha) == {"0"} else "expert order k3groups"
        log.info("[k3pack] rank check passed on TP rank %d: all %d ranks agree on %s %s (CPU process group, waited %.1f s for the other ranks)",
                 me, len(rows), what, sha[:16], time.time() - t0)
    return errs


@register_model_loader("k3pack")
class K3PackLoader(BaseModelLoader):
    def download_model(self, model_config) -> None:
        pass

    def load_weights(self, model: torch.nn.Module, model_config) -> None:
        language_model_only = bool(getattr(model_config.multimodal_config, "language_model_only", True))
        load_pack_into(
            model,
            model_config.model,
            get_tensor_model_parallel_world_size(),
            get_tensor_model_parallel_rank(),
            language_model_only=language_model_only,
        )
