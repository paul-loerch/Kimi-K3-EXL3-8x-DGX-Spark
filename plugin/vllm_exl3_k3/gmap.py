# SPDX-License-Identifier: AGPL-3.0-or-later
"""B33 global expert width map ("gmap"): the opt-in switch and the rules a width map must satisfy to be served.

A gmap build gives every MoE layer its own mix of expert widths (layers 1-36 almost all 1.5 bit, layer 91 at 3.46 bits on average, ...), with
per-expert widths from {1, 1.5, 2, 3, 4} bits and ARBITRARY counts per layer. The serving mechanics are the v1.2 expert groups of 2026-11-09
(layout.canonical_order, groups.py, moe.Exl3ExpertGroup, exl3_ops.grouped_coop): a layer with more than one width is renumbered into contiguous
width groups and gets one kernel launch per group; a layer whose experts all share one width (also a width other than 2 bits) stays on the
single-launch path under the v1.0 parameter names.

Opt-in: K3_GMAP=1 (config/recipe.gmap.env). OFF (the default) this plugin refuses a k3pack-2 pack at config time, before a weight is read, and
a uniform k3pack-1 pack takes exactly the release candidate's code path (tests/test_gmap.py: the same kernel calls with the same arguments as
k3-serve-mla2, the same parameter names, the same scratch).

No torch, no vLLM import: the pack tool, the checker (tools/gmap_check.py) and the plugin share this file.
"""
from __future__ import annotations

import os

ENV = "K3_GMAP"
ENABLED = os.environ.get(ENV, "0") == "1"
WIDTH_BITS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)                 # the widths a gmap build may use
WIDTH_WORDS = tuple(int(b * 16) for b in WIDTH_BITS)   # words per 16 x 16 tile: 16, 24, 32, 48, 64
BASE_WORDS = 32                                        # the uniform pack's expert width (2 bits)
# (gate/up, down) width pairs per layer = kernel launches per decode step of that layer. 5 = every allowed width once (gate/up = down). A map
# with gate/up != down could ask for up to 25; nothing measured supports that (2026-11-09: 3 groups +6-11 %, 5 groups +19-35 % at equal bytes).
MAX_GROUPS = int(os.environ.get("K3_GMAP_MAX_GROUPS", "8"))


def refuse_if_off(what: str) -> None:
    if not ENABLED:
        raise ValueError(f"{what} has mixed per-expert widths (k3pack-2, a global-width-map build), and {ENV} is not 1 in this process: the mixed-width "
                         f"expert path is opt-in. Boot it with config/recipe.gmap.env (-e {ENV}=1), or serve the uniform pack.")


def check_groups(layer: int, groups) -> list[str]:
    """Reasons why the width groups ((gate/up words, down words, n), ...) of one layer cannot be served (empty = fine). Counts are free: a group
    of 1 expert and a group of 895 are both legal."""
    errs = []
    if len(groups) > MAX_GROUPS:
        errs.append(f"layer {layer}: {len(groups)} width groups, at most {MAX_GROUPS} are served (one kernel launch each; K3_GMAP_MAX_GROUPS)")
    for g in groups:
        gw, dw, n = int(g[0]), int(g[1]), int(g[2])
        if gw not in WIDTH_WORDS or dw not in WIDTH_WORDS:
            errs.append(f"layer {layer}: width group {gw / 16:g}/{dw / 16:g} bits (gate-up/down) is outside {WIDTH_BITS}")
        if n <= 0:
            errs.append(f"layer {layer}: width group {gw / 16:g}/{dw / 16:g} bits has {n} experts")
    return errs


def check_kmap(kmap, n_experts: int | None = None) -> list[str]:
    """A K map's expert widths against the gmap rules: every mixed layer's groups (check_groups, and that they cover n_experts when given), every
    uniform layer's per-layer width."""
    errs = []
    for layer, groups in sorted(kmap.expert_groups.items()):
        errs += check_groups(layer, groups)
        if len(groups) < 2:
            errs.append(f"layer {layer}: a mixed layer needs at least two width groups (a one-width layer is packed as a uniform layer)")
        if n_experts is not None and sum(int(g[2]) for g in groups) != n_experts:
            errs.append(f"layer {layer}: the width groups cover {sum(int(g[2]) for g in groups)} experts, the model has {n_experts}")
    for layer, (gw, dw) in sorted(kmap.experts.items()):
        if kmap.expert_groups and (int(gw) not in WIDTH_WORDS or int(dw) not in WIDTH_WORDS):
            errs.append(f"layer {layer}: uniform expert width {int(gw) / 16:g}/{int(dw) / 16:g} bits is outside {WIDTH_BITS}")
    return errs


def launches(groups) -> int:
    """kernel launches of one decode step of a layer with these groups (1 for a uniform layer)"""
    return max(1, len(groups or ()))


# ---------------------------------------------------------------------------------------------------------------
# B34: one kernel launch per mixed layer (K3_GMAP_ONELAUNCH=1, off by default; exl3_ops.ONELAUNCH is the run-time switch)
# ---------------------------------------------------------------------------------------------------------------

ONELAUNCH_ENV = "K3_GMAP_ONELAUNCH"
MIX_MAX_GROUPS = 8                                     # MOE_COOP_MIX_GROUPS of the kernel patch (kernel/onelaunch.patch)
MIX_MAX_TOPK = 16                                      # the kernel's ordered reduction holds one slot per warp (16 warps)


def mix_descriptor(groups) -> tuple[list[int], list[float], list[float]]:
    """What the one-launch kernel is told about a mixed layer: (upper id bound, gate/up bits, down bits) of every width group, in the
    renumbered order. groups: ((gate/up words, down words, n), ...) as in the K map. Group g holds the renumbered ids [hi[g - 1], hi[g])."""
    errs = check_groups(-1, groups)
    if len(groups) < 2:
        errs.append("a one-launch descriptor needs at least two width groups (a one-width layer is a uniform layer)")
    if len(groups) > MIX_MAX_GROUPS:
        errs.append(f"{len(groups)} width groups, the one-launch kernel holds at most {MIX_MAX_GROUPS}")
    if errs:
        raise ValueError("width groups cannot be served in one launch: " + "; ".join(errs))
    hi, kgu, kd, pos = [], [], [], 0
    for g in groups:
        pos += int(g[2])
        hi.append(pos)
        kgu.append(int(g[0]) / 16.0)
        kd.append(int(g[1]) / 16.0)
    return hi, kgu, kd


def mix_group_of(hi: list[int], local: int) -> int:
    """Host twin of mix_group() in exl3_moe_coop_kernel.cuh: the width group of a renumbered expert id"""
    g = 0
    for j in range(len(hi) - 1):
        g += 1 if local >= hi[j] else 0
    return g
