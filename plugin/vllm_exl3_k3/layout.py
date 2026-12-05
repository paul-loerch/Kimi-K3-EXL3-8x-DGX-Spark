# SPDX-License-Identifier: AGPL-3.0-or-later
"""k3pack-1: the single source of truth for how the converter's EXL3 output is cut into per-TP-rank tensors.

Pure Python (no torch, no numpy, no vLLM) so that the pack tool, the validator, the plugin and the CPU tests all
import the same rules. Nothing here touches a GPU.

Vocabulary
----------
converter key   a quantized Linear of the converter's module tree, e.g. ``language_model.model.layers.1.self_attn.qkv_proj``.
                Its tensors are ``<key>.trellis`` (int16 [in/16, out/16, 16K]), ``.suh`` (fp16 [in]), ``.svh`` (fp16 [out]),
                ``.mul1`` (int32 marker).  Unquantized tensors are ``<key>.weight``.
unit            one EXL3 matrix of one TP rank (one kernel launch): ``Exl3Unit``.  Pack tensors ``<module>.<attr>_trellis``,
                ``<module>.<attr>_suh``, ``<module>.<attr>_svh``.
segment         one contiguous block of output rows of a vLLM linear module: an EXL3 unit, a BF16 block, or zero padding.
rule            the segments of one vLLM module (``ModuleRule``), in output order.
common          tensors that stay unsliced and keep their original names; they go through vLLM's own weight loaders.

Slicing semantics (authoritative: exllamav3 ``LinearEXL3.tp_import_split`` / ``tp_import_split_n``)
  column shard (split output): trellis dim 1 [first/16 : last/16], svh [first : last], suh whole;
  row shard    (split input) : trellis dim 0 [first/16 : last/16], suh [first : last], svh whole;
  a merged output is the concatenation of column slices (trellis dim 1, svh dim 0).
Every extent must be a multiple of 128 (the Hadamard block); ``check_tp`` enforces it.

See NOTES.md ("Pack format") for the on-disk layout built from these rules.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

FORMAT = "k3pack-1"                                    # uniform expert widths per layer (v1.0 / v1.1); the v1.0 packer output, unchanged
FORMAT_GROUPED = "k3pack-2"                            # v1.2: at least one MoE layer with mixed per-expert widths (expert groups)
FORMATS = (FORMAT, FORMAT_GROUPED)
GROUPS_FILE = "k3groups.json"                          # per mixed layer: expert order (new id -> original id) and the width groups
GROUPS_FORMAT = "k3groups-1"
MARKER_MUL1_SIGNED = 0x83DCD12D - (1 << 32)          # the converter stores uint32 0x83DCD12D viewed as int32
TEXT = "language_model.model"
HEAD = "language_model.lm_head"
EXPERT_KINDS = ("g", "u", "d")                         # gate (w1), up (w3), down (w2)
HAD = 128


# ---------------------------------------------------------------------------------------------------------------
# Model dimensions
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Dims:
    hidden: int
    n_layers: int
    vocab: int
    q_heads: int
    kda_heads: int
    kda_dim: int
    conv_k: int
    q_lora: int
    kv_lora: int
    qk_nope: int
    qk_rope: int
    v_dim: int
    dense_inter: int
    moe_inter: int
    n_shared: int
    n_experts: int
    topk: int
    latent: int
    first_dense: int
    kda_layers: frozenset            # 0-indexed layer ids
    rms_eps: float = 1e-5
    situ_beta: float = 4.0
    situ_linear_beta: float = 25.0

    @property
    def kda_proj(self) -> int:
        return self.kda_heads * self.kda_dim

    @property
    def mla_q(self) -> int:
        return self.q_heads * (self.qk_nope + self.qk_rope)

    @property
    def mla_o(self) -> int:
        return self.q_heads * self.v_dim

    @property
    def kv_a_rows(self) -> int:
        return self.kv_lora + self.qk_rope

    @property
    def shared_inter(self) -> int:
        return self.moe_inter * self.n_shared

    def is_kda(self, i: int) -> bool:
        return i in self.kda_layers

    def is_moe(self, i: int) -> bool:
        return i >= self.first_dense

    def lp(self, i: int) -> str:
        """vLLM parameter prefix of layer i"""
        return f"{TEXT}.layers.{i}"

    @staticmethod
    def from_config(cfg: dict) -> "Dims":
        """cfg: the checkpoint's config.json (nested text_config) or the text config itself"""
        t = cfg.get("text_config", cfg)
        la = t["linear_attn_config"]
        n = int(t["num_hidden_layers"])
        kda = frozenset(int(i) - 1 for i in la["kda_layers"])          # 1-indexed in the config
        mla = frozenset(int(i) - 1 for i in la["full_attn_layers"])
        if kda | mla != frozenset(range(n)) or kda & mla:
            raise ValueError("kda_layers / full_attn_layers do not partition the layers")
        return Dims(
            hidden=int(t["hidden_size"]), n_layers=n, vocab=int(t["vocab_size"]),
            q_heads=int(t["num_attention_heads"]), kda_heads=int(la["num_heads"]), kda_dim=int(la["head_dim"]),
            conv_k=int(la["short_conv_kernel_size"]), q_lora=int(t["q_lora_rank"]), kv_lora=int(t["kv_lora_rank"]),
            qk_nope=int(t["qk_nope_head_dim"]), qk_rope=int(t["qk_rope_head_dim"]), v_dim=int(t["v_head_dim"]),
            dense_inter=int(t["intermediate_size"]), moe_inter=int(t["moe_intermediate_size"]),
            n_shared=int(t.get("num_shared_experts") or 0), n_experts=int(t["num_experts"]),
            topk=int(t["num_experts_per_token"]), latent=int(t["routed_expert_hidden_size"]),
            first_dense=int(t.get("first_k_dense_replace", 0)), kda_layers=kda,
            rms_eps=float(t.get("rms_norm_eps", 1e-5)),
            situ_beta=float(t.get("activation_situ_beta", 4.0)),
            situ_linear_beta=float(t.get("activation_situ_linear_beta", 25.0)),
        )


# ---------------------------------------------------------------------------------------------------------------
# Units and rules
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Exl3Unit:
    """One EXL3 matrix of one TP rank, cut from one converter key.

    split: "col"        output sliced into tp equal parts (out_full % (tp*128) == 0)
           "colblocks"  the source output is ``blocks`` equal blocks (q|k|v), each sliced into tp parts, slices concatenated
           "row"        input sliced into tp equal parts
           "rep"        whole tensor on every rank
    """
    attr: str
    src: str                       # converter key relative to the layer prefix, or absolute (starts with "language_model.")
    in_full: int
    out_full: int
    split: str
    blocks: int = 1

    def local(self, tp: int) -> tuple[int, int]:
        if self.split in ("col", "colblocks"):
            return self.in_full, self.out_full // tp
        if self.split == "row":
            return self.in_full // tp, self.out_full
        return self.in_full, self.out_full

    def pieces(self, rank: int, tp: int) -> list[tuple[str, int, int]]:
        """Slices of the converter tensors that make up this unit on `rank`: [("out"|"in"|"all", first, last)]"""
        if self.split == "col":
            w = self.out_full // tp
            return [("out", rank * w, (rank + 1) * w)]
        if self.split == "colblocks":
            bo = self.out_full // self.blocks
            w = bo // tp
            return [("out", b * bo + rank * w, b * bo + (rank + 1) * w) for b in range(self.blocks)]
        if self.split == "row":
            w = self.in_full // tp
            return [("in", rank * w, (rank + 1) * w)]
        return [("all", 0, 0)]


@dataclass(frozen=True)
class Seg:
    """One block of output rows of a vLLM linear module"""
    kind: str                      # "exl3" | "bf16" | "zeros"
    attr: str
    rows: int                      # rank-local output rows
    unit: Exl3Unit | None = None
    src: str | None = None         # bf16: converter tensor name relative to the layer prefix (".weight" included)
    src_rows: int = 0              # bf16: rows of the converter tensor
    in_features: int = 0           # bf16: input features (columns)
    split: str = "rep"             # bf16: "rep" (whole) | "rows" (output rows sliced into tp parts)


@dataclass(frozen=True)
class ModuleRule:
    path: str                      # module path relative to the layer prefix ("self_attn.in_proj_qkvgfab") or absolute for the head
    segs: tuple
    in_local: int

    @property
    def out_local(self) -> int:
        return sum(s.rows for s in self.segs)


def _exl3_seg(attr, src, in_full, out_full, split, tp, blocks=1) -> Seg:
    u = Exl3Unit(attr, src, in_full, out_full, split, blocks)
    return Seg("exl3", attr, u.local(tp)[1], unit=u)


def layer_rules(d: Dims, i: int, tp: int) -> list[ModuleRule]:
    """The vLLM linear modules of layer i whose weights are plugin-owned (EXL3 or segmented), in construction order.
    The router, the latent projections and the experts are not LinearBase modules; see moe_spec()."""
    H = d.hidden
    rules: list[ModuleRule] = []
    if d.is_kda(i):
        D = d.kda_proj
        pad = (-(4 * (D // tp) + d.kda_dim + d.kda_heads // tp)) % 16
        segs = [
            _exl3_seg("qkv", "self_attn.qkv_proj", H, 3 * D, "colblocks", tp, blocks=3),
            _exl3_seg("g", "self_attn.g_proj", H, D, "col", tp),
            Seg("bf16", "f_a", d.kda_dim, src="self_attn.f_a_proj.weight", src_rows=d.kda_dim, in_features=H, split="rep"),
            Seg("bf16", "b", d.kda_heads // tp, src="self_attn.b_proj.weight", src_rows=d.kda_heads, in_features=H, split="rows"),
        ]
        if pad:
            segs.append(Seg("zeros", "pad", pad))
        rules.append(ModuleRule("self_attn.in_proj_qkvgfab", tuple(segs), H))
        rules.append(ModuleRule("self_attn.o_proj", (_exl3_seg("w", "self_attn.o_proj", D, H, "row", tp),), D // tp))
    else:
        rules.append(ModuleRule("self_attn.fused_qkv_a_g_proj", (
            _exl3_seg("q_a", "self_attn.q_a_proj", H, d.q_lora, "rep", tp),
            Seg("bf16", "kv_a", d.kv_a_rows, src="self_attn.kv_a_proj_with_mqa.weight", src_rows=d.kv_a_rows,
                in_features=H, split="rep"),
            _exl3_seg("g", "self_attn.g_proj", H, d.mla_o, "col", tp),
        ), H))
        rules.append(ModuleRule("self_attn.q_b_proj", (_exl3_seg("w", "self_attn.q_b_proj", d.q_lora, d.mla_q, "col", tp),),
                                d.q_lora))
        rules.append(ModuleRule("self_attn.o_proj", (_exl3_seg("w", "self_attn.o_proj", d.mla_o, H, "row", tp),),
                                d.mla_o // tp))
    if d.is_moe(i):
        S = d.shared_inter
        m = "block_sparse_moe.shared_experts"
        rules.append(ModuleRule(f"{m}.gate_up_proj", (
            _exl3_seg("gate", f"{m}.gate_proj", H, S, "col", tp),
            _exl3_seg("up", f"{m}.up_proj", H, S, "col", tp)), H))
        rules.append(ModuleRule(f"{m}.down_proj", (_exl3_seg("w", f"{m}.down_proj", S, H, "row", tp),), S // tp))
    else:
        I = d.dense_inter
        rules.append(ModuleRule("mlp.gate_up_proj", (
            _exl3_seg("gate", "mlp.gate_proj", H, I, "col", tp),
            _exl3_seg("up", "mlp.up_proj", H, I, "col", tp)), H))
        rules.append(ModuleRule("mlp.down_proj", (_exl3_seg("w", "mlp.down_proj", I, H, "row", tp),), I // tp))
    return rules


def head_rule(d: Dims, tp: int) -> ModuleRule:
    return ModuleRule(HEAD, (_exl3_seg("w", HEAD, d.hidden, d.vocab, "col", tp),), d.hidden)


@dataclass(frozen=True)
class MoeSpec:
    """Plugin-owned parts of a MoE layer that are not LinearBase modules (S1 sharding, design-serving 3.3).

    down  routed_expert_down_proj  EXL3, input sliced:   [H/tp -> latent]   (row)
    up    routed_expert_up_proj    EXL3, output sliced:  [latent -> H/tp]   (col)
    gate  router                   BF16, input sliced:   weight [E, H/tp]
    experts: 9 stacked tensors per layer, E x (TP slice of every expert)
    """
    down: Exl3Unit
    up: Exl3Unit
    gate_src: str
    gate_shape_full: tuple
    experts_src: str
    n_experts: int
    hidden: int
    latent: int
    inter: int


def moe_spec(d: Dims, i: int, tp: int) -> MoeSpec:
    m = "block_sparse_moe"
    return MoeSpec(
        down=Exl3Unit("w", f"{m}.routed_expert_down_proj", d.hidden, d.latent, "row"),
        up=Exl3Unit("w", f"{m}.routed_expert_up_proj", d.latent, d.hidden, "col"),
        gate_src=f"{m}.gate.weight", gate_shape_full=(d.n_experts, d.hidden),
        experts_src=f"{m}.experts", n_experts=d.n_experts, hidden=d.hidden, latent=d.latent, inter=d.moe_inter,
    )


def expert_slice_dims(d: Dims, tp: int) -> dict:
    """Per-rank shapes of the stacked expert tensors for given words-per-tile (gw for gate/up, dw for down)"""
    I = d.moe_inter // tp
    return {"H": d.latent, "I": I, "E": d.n_experts}


# ---------------------------------------------------------------------------------------------------------------
# Names and shapes of everything plugin-owned (the pack's rank/ content), and of the common tensors
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PSpec:
    name: str
    shape: tuple
    dtype: str                      # "i16" | "f16" | "bf16" | "f32"


def unit_param_names(module: str, attr: str) -> tuple[str, str, str]:
    return (f"{module}.{attr}_trellis", f"{module}.{attr}_suh", f"{module}.{attr}_svh")


@dataclass
class KMap:
    """Trellis words per 16x16 tile (= 16*K) per unit; K = words/16.  Keys are unit names ``<module path>.<attr>`` relative
    to the model root (layer prefix included); ``default`` applies to everything not listed, ``experts[layer]`` = (gw, dw)."""
    default_words: int = 64                          # K4
    head_words: int = 96                             # K6
    experts_words: tuple = (32, 32)                  # (gate/up, down) K2
    overrides: dict = field(default_factory=dict)    # unit name -> words
    experts: dict = field(default_factory=dict)      # layer idx (as int) -> (gw, dw)
    # v1.2: layer idx -> ((gw, dw, n), ...) in renumbered order (widest first). A layer listed here has its experts renumbered so that every
    # width group is one contiguous id range; the router rows and the selection bias are permuted the same way at pack time (k3groups.json).
    expert_groups: dict = field(default_factory=dict)

    def unit_words(self, unit_name: str, is_head: bool = False) -> int:
        if unit_name in self.overrides:
            return int(self.overrides[unit_name])
        return self.head_words if is_head else self.default_words

    def expert_words(self, layer: int) -> tuple[int, int]:
        if layer in self.expert_groups:
            raise ValueError(f"layer {layer} has mixed expert widths (expert groups); use KMap.groups_of()")
        gw, dw = self.experts.get(layer, self.experts_words)
        return int(gw), int(dw)

    def groups_of(self, layer: int, n_experts: int) -> list["ExpertGroup"]:
        """The width groups of one MoE layer as contiguous id ranges (a uniform layer is one group over all experts)."""
        g = self.expert_groups.get(layer)
        if not g:
            gw, dw = self.expert_words(layer)
            return [ExpertGroup(gw, dw, 0, n_experts)]
        out, lo = [], 0
        for gw, dw, n in g:
            out.append(ExpertGroup(int(gw), int(dw), lo, lo + int(n)))
            lo += int(n)
        if lo != n_experts:
            raise ValueError(f"layer {layer}: expert groups cover {lo} experts, the model has {n_experts}")
        return out

    def is_grouped(self, layer: int) -> bool:
        return layer in self.expert_groups

    def to_json(self) -> dict:
        j = {"default_words": self.default_words, "head_words": self.head_words,
             "experts_words": list(self.experts_words), "overrides": dict(self.overrides),
             "experts": {str(k): list(v) for k, v in self.experts.items()}}
        if self.expert_groups:                       # absent for uniform packs: their config / manifest stay byte-identical to v1.0
            j["expert_groups"] = {str(k): [list(x) for x in v] for k, v in sorted(self.expert_groups.items())}
        return j

    @staticmethod
    def from_json(j: dict | None) -> "KMap":
        if not j:
            return KMap()
        return KMap(default_words=int(j.get("default_words", 64)), head_words=int(j.get("head_words", 96)),
                    experts_words=tuple(j.get("experts_words", (32, 32))),
                    overrides={k: int(v) for k, v in (j.get("overrides") or {}).items()},
                    experts={int(k): tuple(v) for k, v in (j.get("experts") or {}).items()},
                    expert_groups={int(k): tuple(tuple(int(a) for a in x) for x in v) for k, v in (j.get("expert_groups") or {}).items()})


def pack_format(kmap: KMap) -> str:
    return FORMAT_GROUPED if kmap.expert_groups else FORMAT


@dataclass(frozen=True)
class ExpertGroup:
    """One width group of a MoE layer: experts [lo, hi) of the renumbered layer, gate/up at gw words per tile, down at dw."""
    gw: int
    dw: int
    lo: int
    hi: int

    @property
    def n(self) -> int:
        return self.hi - self.lo


def canonical_order(gu_words: list, d_words: list) -> list[int]:
    """order[new id] = original id. Width groups widest first ((gate/up words, down words) descending), original id ascending inside a group.
    The order is a pure function of the width map, so every rank (and the validator) derives the same permutation."""
    if len(gu_words) != len(d_words):
        raise ValueError("gate/up and down width lists differ in length")
    return sorted(range(len(gu_words)), key=lambda e: (-int(gu_words[e]), -int(d_words[e]), e))


def groups_from_widths(gu_words: list, d_words: list) -> tuple[list[int], tuple]:
    """-> (order, ((gw, dw, n), ...)) for one layer"""
    order = canonical_order(gu_words, d_words)
    groups: list[list[int]] = []
    for e in order:
        key = (int(gu_words[e]), int(d_words[e]))
        if groups and (groups[-1][0], groups[-1][1]) == key:
            groups[-1][2] += 1
        else:
            groups.append([key[0], key[1], 1])
    return order, tuple(tuple(g) for g in groups)


def check_order(order: list, groups: tuple, n_experts: int) -> list[str]:
    """Reasons why `order` is not THE canonical permutation for these groups (empty list = fine)"""
    errs = []
    if sorted(order) != list(range(n_experts)):
        return [f"expert order is not a permutation of 0..{n_experts - 1}"]
    if sum(int(g[2]) for g in groups) != n_experts:
        return [f"groups cover {sum(int(g[2]) for g in groups)} experts, expected {n_experts}"]
    keys = [(int(g[0]), int(g[1])) for g in groups]
    if len(set(keys)) != len(keys):
        errs.append(f"a width appears in two groups {keys}")
    if keys != sorted(keys, reverse=True):
        errs.append(f"groups are not ordered widest first: {keys}")
    if any(int(g[2]) <= 0 for g in groups):
        errs.append("a group with no experts")
    lo = 0
    for g in groups:
        seg = order[lo:lo + int(g[2])]
        if seg != sorted(seg):
            errs.append(f"original ids inside group {tuple(g[:2])} are not ascending")
        lo += int(g[2])
    if len(groups) < 2:
        errs.append("a grouped layer needs at least two width groups (a uniform layer is packed without renumbering)")
    return errs


def unit_name(module_full: str, attr: str) -> str:
    return f"{module_full}.{attr}"


def exl3_unit_specs(module_full: str, seg: Seg, tp: int, words: int) -> list[PSpec]:
    u = seg.unit
    il, ol = u.local(tp)
    t, su, sv = unit_param_names(module_full, seg.attr)
    return [PSpec(t, (il // 16, ol // 16, words), "i16"), PSpec(su, (il,), "f16"), PSpec(sv, (ol,), "f16")]


def rank_params(d: Dims, tp: int, kmap: KMap) -> dict[str, PSpec]:
    """Every plugin-owned parameter of one TP rank, name -> PSpec.  This is exactly the content of the pack's rank/ files."""
    out: dict[str, PSpec] = {}

    def add(p: PSpec):
        if p.name in out:
            raise ValueError(f"duplicate parameter {p.name}")
        out[p.name] = p

    for i in range(d.n_layers):
        lp = d.lp(i)
        for rule in layer_rules(d, i, tp):
            mod = f"{lp}.{rule.path}"
            for seg in rule.segs:
                if seg.kind == "exl3":
                    for p in exl3_unit_specs(mod, seg, tp, kmap.unit_words(unit_name(mod, seg.attr))):
                        add(p)
                elif seg.kind == "bf16":
                    add(PSpec(f"{mod}.{seg.attr}_weight", (seg.rows, seg.in_features), "bf16"))
        if d.is_moe(i):
            ms = moe_spec(d, i, tp)
            m = f"{lp}.block_sparse_moe"
            for p in exl3_unit_specs(f"{m}.routed_expert_down_proj", Seg("exl3", "w", ms.down.local(tp)[1], unit=ms.down), tp,
                                     kmap.unit_words(unit_name(f"{m}.routed_expert_down_proj", "w"))):
                add(p)
            for p in exl3_unit_specs(f"{m}.routed_expert_up_proj", Seg("exl3", "w", ms.up.local(tp)[1], unit=ms.up), tp,
                                     kmap.unit_words(unit_name(f"{m}.routed_expert_up_proj", "w"))):
                add(p)
            add(PSpec(f"{m}.gate.weight", (d.n_experts, d.hidden // tp), "bf16"))
            H, I = d.latent, d.moe_inter // tp
            for prefix, grp in expert_param_prefixes(m, kmap, i, d.n_experts):
                for p in expert_bank_specs(prefix, grp.n, H, I, grp.gw, grp.dw):
                    add(p)
    hr = head_rule(d, tp)
    for seg in hr.segs:
        for p in exl3_unit_specs(hr.path, seg, tp, kmap.unit_words(unit_name(hr.path, seg.attr), is_head=True)):
            add(p)
    return out


def expert_param_prefixes(moe_prefix: str, kmap: KMap, layer: int, n_experts: int) -> list[tuple[str, ExpertGroup]]:
    """Parameter prefixes of the stacked expert tensors of one layer: ``<moe>.experts`` (uniform, the v1.0 names) or
    ``<moe>.experts.groups.<j>`` per width group (mixed layer)"""
    gs = kmap.groups_of(layer, n_experts)
    if not kmap.is_grouped(layer):
        return [(f"{moe_prefix}.experts", gs[0])]
    return [(f"{moe_prefix}.experts.groups.{j}", g) for j, g in enumerate(gs)]


EXPERT_TENSORS = ("g_trellis", "u_trellis", "d_trellis", "g_suh", "g_svh", "u_suh", "u_svh", "d_suh", "d_svh")


def expert_bank_specs(prefix: str, n: int, H: int, I: int, gw: int, dw: int) -> list[PSpec]:
    """The nine stacked tensors of n experts (this rank's 384-wide slice of the intermediate dimension)"""
    return [PSpec(f"{prefix}.g_trellis", (n, H // 16, I // 16, gw), "i16"),
            PSpec(f"{prefix}.u_trellis", (n, H // 16, I // 16, gw), "i16"),
            PSpec(f"{prefix}.d_trellis", (n, I // 16, H // 16, dw), "i16"),
            PSpec(f"{prefix}.g_suh", (n, H), "f16"), PSpec(f"{prefix}.g_svh", (n, I), "f16"),
            PSpec(f"{prefix}.u_suh", (n, H), "f16"), PSpec(f"{prefix}.u_svh", (n, I), "f16"),
            PSpec(f"{prefix}.d_suh", (n, I), "f16"), PSpec(f"{prefix}.d_svh", (n, H), "f16")]


def common_specs(d: Dims) -> dict[str, PSpec]:
    """Converter tensors (not EXL3-owned) that are copied unsliced into common/ and loaded by vLLM's own weight loaders, with the shapes and
    dtypes the converter writes (kimi_k3_spec.layer_tensors). Experts, vision tower and projector are not included."""
    H, T = d.hidden, TEXT
    out: dict[str, PSpec] = {}

    def add(name, shape, dtype):
        out[name] = PSpec(name, tuple(shape), dtype)

    add(f"{T}.embed_tokens.weight", (d.vocab, H), "bf16")
    add(f"{T}.norm.weight", (H,), "bf16")
    add(f"{T}.output_attn_res_norm.weight", (H,), "bf16")
    add(f"{T}.output_attn_res_proj.weight", (1, H), "bf16")
    a_log = 1 << (d.kda_heads - 1).bit_length()          # A_log is stored zero-padded to the next power of two (128 for 96 heads)
    for i in range(d.n_layers):
        p = d.lp(i)
        add(f"{p}.input_layernorm.weight", (H,), "bf16")
        add(f"{p}.post_attention_layernorm.weight", (H,), "bf16")
        for site in ("self_attention", "mlp"):
            add(f"{p}.{site}_res_norm.weight", (H,), "bf16")
            add(f"{p}.{site}_res_proj.weight", (1, H), "bf16")
        a = f"{p}.self_attn"
        if d.is_kda(i):
            D = d.kda_proj
            add(f"{a}.f_b_proj.weight", (D, d.kda_dim), "bf16")
            for n in ("q_conv1d", "k_conv1d", "v_conv1d"):
                add(f"{a}.{n}.weight", (D, 1, d.conv_k), "f32")
            add(f"{a}.A_log", (a_log,), "f32")
            add(f"{a}.dt_bias", (D,), "f32")
            add(f"{a}.o_norm.weight", (d.kda_dim,), "f32")
        else:
            add(f"{a}.q_a_layernorm.weight", (d.q_lora,), "bf16")
            add(f"{a}.kv_a_layernorm.weight", (d.kv_lora,), "bf16")
            add(f"{a}.kv_b_proj.weight", (d.q_heads * (d.qk_nope + d.v_dim), d.kv_lora), "bf16")
        if d.is_moe(i):
            m = f"{p}.block_sparse_moe"
            add(f"{m}.gate.e_score_correction_bias", (d.n_experts,), "f32")
            add(f"{m}.routed_expert_norm.weight", (d.latent,), "bf16")
    return out


def common_tensors(d: Dims) -> list[str]:
    return list(common_specs(d))


def source_tensors_for_units(d: Dims, tp: int) -> dict[str, str]:
    """converter key (absolute) -> kind ("exl3" | "bf16") for every converter tensor the plugin-owned pack consumes (expert
    matrices excluded; they are enumerated by the pack tool from the expert index)"""
    out: dict[str, str] = {}
    for i in range(d.n_layers):
        lp = d.lp(i)
        for rule in layer_rules(d, i, tp):
            for s in rule.segs:
                if s.kind == "exl3":
                    out[f"{lp}.{s.unit.src}"] = "exl3"
                elif s.kind == "bf16":
                    out[f"{lp}.{s.src}"] = "bf16"
        if d.is_moe(i):
            ms = moe_spec(d, i, tp)
            out[f"{lp}.{ms.down.src}"] = "exl3"
            out[f"{lp}.{ms.up.src}"] = "exl3"
            out[f"{lp}.{ms.gate_src}"] = "bf16"
    out[HEAD] = "exl3"
    return out


# ---------------------------------------------------------------------------------------------------------------
# Alignment / divisibility checks
# ---------------------------------------------------------------------------------------------------------------

def check_tp(d: Dims, tp: int) -> list[str]:
    """Reasons why `tp` cannot slice this model exactly (empty list = fine)"""
    errs: list[str] = []

    def need(what: str, n: int, parts: int):
        per = n // parts if n % parts == 0 else None
        if per is None:
            errs.append(f"{what}: {n} is not divisible by {parts}")
        elif per % HAD:
            errs.append(f"{what}: slice {per} is not a multiple of {HAD}")

    for i in range(d.n_layers):
        for rule in layer_rules(d, i, tp):
            for s in rule.segs:
                if s.kind != "exl3":
                    if s.kind == "bf16" and s.split == "rows" and s.src_rows % tp:
                        errs.append(f"layer {i} {rule.path}.{s.attr}: {s.src_rows} rows not divisible by {tp}")
                    continue
                u = s.unit
                if u.split == "col":
                    need(f"layer {i} {u.src} out", u.out_full, tp)
                elif u.split == "colblocks":
                    need(f"layer {i} {u.src} out block", u.out_full // u.blocks, tp)
                elif u.split == "row":
                    need(f"layer {i} {u.src} in", u.in_full, tp)
                elif u.in_full % HAD or u.out_full % HAD:
                    errs.append(f"layer {i} {u.src}: replicated shape {u.in_full}x{u.out_full} is not 128-aligned")
        if d.is_moe(i):
            need(f"layer {i} router/down input", d.hidden, tp)
            need(f"layer {i} up output", d.hidden, tp)
            need(f"layer {i} expert intermediate", d.moe_inter, tp)
            if d.latent % HAD:
                errs.append(f"latent {d.latent} is not a multiple of {HAD}")
        break_after = (i >= 3)       # structure repeats; checking the first MLA/KDA/MoE layers is enough
        if break_after and d.n_layers > 4:
            break
    need("lm_head vocab", d.vocab, tp)
    if d.q_heads % tp or d.kda_heads % tp:
        errs.append("heads not divisible by tp")
    return errs


def to_manifest(d: Dims, tp: int, kmap: KMap) -> dict:
    return {"format": pack_format(kmap), "tp_size": tp, "kmap": kmap.to_json(), "hidden": d.hidden, "layers": d.n_layers,
            "experts": d.n_experts, "latent": d.latent, "codebook": "mul1"}


if __name__ == "__main__":                       # python3 layout.py <config.json> [tp]
    import sys
    cfg = json.load(open(sys.argv[1]))
    tp = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    d = Dims.from_config(cfg)
    print("check_tp:", check_tp(d, tp) or "ok")
    ps = rank_params(d, tp, KMap())
    tot = 0
    sizes = {"i16": 2, "f16": 2, "bf16": 2, "f32": 4}
    for p in ps.values():
        n = 1
        for s in p.shape:
            n *= s
        tot += n * sizes[p.dtype]
    print(f"{len(ps)} plugin-owned tensors per rank, {tot / 2**30:.2f} GiB (default K map: units K4, head K6, experts K2)")
