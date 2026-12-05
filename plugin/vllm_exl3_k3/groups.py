# SPDX-License-Identifier: AGPL-3.0-or-later
"""v1.2 expert groups: the renumbering of a mixed-width MoE layer, its router permutation, and the checks that prove routing is unchanged.

A mixed layer's experts are renumbered (layout.canonical_order) so that every width group is one contiguous id range [lo, hi); one
exl3_moe_coop launch per group uses the kernel's existing [min_expert, max_expert) filter. The renumbering is folded into the router at pack
time: gate.weight rows and e_score_correction_bias are permuted with the same order, so

    logits_new[:, n] = logits_old[:, order[n]]        and the routed experts satisfy   order[ids_new] == ids_old   (as sets, same weights)

Nothing in the forward pass knows the original ids; `order` is kept (k3groups.json, module attribute) for diagnostics only.

torch only, no vLLM: the pack tool, the validator, the loader and the CPU tests share this file.
"""
from __future__ import annotations

import hashlib
import json

import torch

from . import layout as L


# ---------------------------------------------------------------------------------------------------------------
# Routing reference (vLLM fused_grouped_topk with num_expert_group = topk_group = 1, the K3 configuration)
# ---------------------------------------------------------------------------------------------------------------

def route(logits: torch.Tensor, bias: torch.Tensor, topk: int, renormalize: bool = True, scale: float = 1.0,
          scoring: str = "sigmoid") -> tuple[torch.Tensor, torch.Tensor]:
    """-> (weights fp32 [T, topk], ids int64 [T, topk]); choice on score + bias, weights from the score (noaux_tc)"""
    logits = logits.float()
    scores = torch.sigmoid(logits) if scoring == "sigmoid" else torch.softmax(logits, dim=-1)
    choice = scores + bias.float()
    ids = torch.topk(choice, topk, dim=-1, sorted=True).indices
    w = scores.gather(1, ids)
    if renormalize:
        w = w / w.sum(-1, keepdim=True)
    return w * scale, ids


def permute_router(gate: torch.Tensor, bias: torch.Tensor, order: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """gate [E, in] rows and bias [E] in the renumbered order (new id n holds original expert order[n])"""
    idx = torch.as_tensor(order, dtype=torch.long)
    return gate.index_select(0, idx).contiguous(), bias.index_select(0, idx).contiguous()


def routing_equivalence(gate_old: torch.Tensor, bias_old: torch.Tensor, gate_new: torch.Tensor, bias_new: torch.Tensor, order: list[int],
                        topk: int, x: torch.Tensor, renormalize: bool = True, scale: float = 1.0) -> dict:
    """Route the inputs x [T, in] through the original and the renumbered router; the renumbered selection mapped back through `order` must be
    the original selection with bit-identical weights. Returns counts; `mismatch` must be 0. `ties` counts tokens whose k-th and (k+1)-th choice
    scores are exactly equal in the original router (the only case where a permutation can legitimately change topk's choice)."""
    lo = x.float() @ gate_old.float().t()
    ln = x.float() @ gate_new.float().t()
    wo, io = route(lo, bias_old, topk, renormalize, scale)
    wn, in_ = route(ln, bias_new, topk, renormalize, scale)
    om = torch.as_tensor(order, dtype=torch.long)
    in_old = om[in_]
    so, po = io.sort(-1)
    sn, pn = in_old.sort(-1)
    same_ids = (so == sn).all(-1)
    same_w = (wo.gather(1, po) == wn.gather(1, pn)).all(-1)
    choice = torch.sigmoid(lo) + bias_old.float()
    top = torch.topk(choice, min(topk + 1, choice.shape[1]), dim=-1).values
    ties = int((top[:, topk - 1] == top[:, topk]).sum()) if choice.shape[1] > topk else 0
    bad = ~(same_ids & same_w)
    return {"tokens": int(x.shape[0]), "mismatch": int(bad.sum()), "id_mismatch": int((~same_ids).sum()),
            "weight_mismatch": int((same_ids & ~same_w).sum()), "ties": ties}


def probe_inputs(n_in: int, n: int = 512, seed: int = 1234, scales=(0.02, 0.1, 0.5)) -> torch.Tensor:
    """Deterministic router test inputs: Gaussian rows at three scales (moderate logits, saturating sigmoid, and between)"""
    g = torch.Generator().manual_seed(seed)
    parts = [torch.randn((n // len(scales) + 1, n_in), generator=g) * s for s in scales]
    return torch.cat(parts)[:n].to(torch.bfloat16).float()


# ---------------------------------------------------------------------------------------------------------------
# k3groups.json
# ---------------------------------------------------------------------------------------------------------------

def layer_entry(order: list[int], groups: tuple, router_check: dict | None = None, sources: dict | None = None) -> dict:
    ent = {"order": [int(e) for e in order], "groups": [[int(a) for a in g] for g in groups]}
    if router_check is not None:
        ent["router_check"] = router_check
    if sources is not None:
        ent["sources"] = sources
    return ent


def canonical_bytes(doc: dict) -> bytes:
    """The hashed part of k3groups.json: format + per layer order and groups (router_check / sources are provenance, not identity)"""
    core = {"format": doc.get("format"), "layers": {k: {"order": v["order"], "groups": v["groups"]} for k, v in sorted(doc["layers"].items(), key=lambda kv: int(kv[0]))}}
    return json.dumps(core, sort_keys=True, separators=(",", ":")).encode()


def groups_sha256(doc: dict) -> str:
    return hashlib.sha256(canonical_bytes(doc)).hexdigest()


def check_doc(doc: dict, kmap: L.KMap, n_experts: int) -> list[str]:
    """k3groups.json against the K map: same layers, same groups, canonical order"""
    errs = []
    if doc.get("format") != L.GROUPS_FORMAT:
        errs.append(f"{L.GROUPS_FILE}: format {doc.get('format')!r}, expected {L.GROUPS_FORMAT!r}")
    layers = {int(k): v for k, v in (doc.get("layers") or {}).items()}
    if set(layers) != set(kmap.expert_groups):
        errs.append(f"{L.GROUPS_FILE} lists layers {sorted(layers)}, the K map's expert_groups {sorted(kmap.expert_groups)}")
    for i, ent in sorted(layers.items()):
        g_doc = tuple(tuple(int(a) for a in g) for g in ent.get("groups", []))
        g_km = tuple(tuple(int(a) for a in g) for g in kmap.expert_groups.get(i, ()))
        if g_doc != g_km:
            errs.append(f"layer {i}: groups {g_doc} in {L.GROUPS_FILE}, {g_km} in the K map")
        errs += [f"layer {i}: {e}" for e in L.check_order(list(ent.get("order", [])), g_doc, n_experts)]
    return errs


def widths_from_doc_entry(ent: dict, n_experts: int) -> tuple[list[int], list[int]]:
    """per ORIGINAL expert id: (gate/up words, down words)"""
    gw, dw = [0] * n_experts, [0] * n_experts
    pos = 0
    for g in ent["groups"]:
        for _ in range(int(g[2])):
            e = ent["order"][pos]
            gw[e], dw[e] = int(g[0]), int(g[1])
            pos += 1
    return gw, dw
