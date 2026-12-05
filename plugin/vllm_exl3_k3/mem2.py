# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in memory levers of task B32 (design: the 1M memory-plan notes). Everything is OFF by default, and with the switches off this
module only parses three environment variables: no parameter, no loader decision and no kernel call changes (tests/test_mem2.py).

  K3_SCALE8 = off | expand | kernel
      The three latent-side scale vectors of every routed expert (g_suh, u_suh, d_svh: [E, 3584] fp16, the same on all ranks, 1.65 GiB per rank) are stored
      as 8-bit codes [E, 3584] plus one 256-entry fp16 table per layer and vector: 0.825 GiB per rank. The per-expert gain (a power of two) is folded
      exactly into the short rank-local vector of the same matrix (g_svh, u_svh, d_suh), which stays fp16.
        expand  the codes are expanded to fp16 at the end of loading and the codes are dropped: SAME memory as today, the numbers of the 8-bit path with the
                unmodified kernels. This is the quality check that needs no kernel build.
        kernel  the kernels read the codes through the table (ext functions exl3_moe_coop_s8 / exl3_moe_s8, not written yet: KERNEL ABI in MEMORY-PLAN.md
                section b). Without them the process refuses to start. This is the mode that saves the memory.
  K3_EMB8 = off | 1
      The rank's vocabulary shard of the token embedding ([V/tp, 7168] bf16, 0.273 GiB) as int8 with one fp32 scale per row: 0.137 GiB. Lossy (about 1 % of
      the row norm), which is why the plan does not recommend it.
  K3_MALLOC_TRIM = off | 1 | log
      At the end of loading every worker logs its RssAnon / RssFile / RssShmem; with 1 it first asks glibc to return freed heap (malloc_trim(0)).
      No effect on results: only pages that are already free inside the C heap go back to the kernel.
  K3_MEM_BALLAST_GIB = x
      Allocates and touches x GiB on the GPU after loading: stands in for x GiB of extra expert bits in the fill test (GPU-TEST.md step 6).

The 8-bit data comes from a sidecar next to the pack (PACK/mem2/, written by tools/k3_mem2_convert.py); the pack itself is never modified, so the same
directory serves both settings and switching off is the rollback.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os

import torch

log = logging.getLogger("vllm.k3")

SIDECAR_FORMAT = "k3mem2-1"
SIDECAR_DIR = "mem2"
SIDECAR_MANIFEST = "k3mem2.json"
FLOOR = 1.0
LEVELS = 128                                           # magnitudes per table; code = level | (sign << 7)
BIG = {"g": "suh", "u": "suh", "d": "svh"}             # the latent-side (3584-wide, replicated) vector of each expert matrix
SMALL = {"g": "svh", "u": "svh", "d": "suh"}           # the rank-local (384-wide) vector of the same matrix: takes the folded gain, stays fp16
EMB_PARAM = "language_model.model.embed_tokens"
S8_EXT_FUNCS = ("exl3_moe_coop_s8", "exl3_moe_s8")


def _choice(name: str, allowed: tuple) -> str:
    v = os.environ.get(name, "").strip().lower()
    if v in ("", "0", "off"):
        return ""
    if v not in allowed:
        raise RuntimeError(f"{name}={os.environ.get(name)!r}: allowed values are off, {', '.join(allowed)} (refusing to start with an unknown memory switch)")
    return v


def _ballast() -> float:
    v = os.environ.get("K3_MEM_BALLAST_GIB", "").strip()
    if v in ("", "0", "off"):
        return 0.0
    try:
        x = float(v)
    except ValueError:
        x = -1.0
    if not 0.0 <= x <= 16.0:
        raise RuntimeError(f"K3_MEM_BALLAST_GIB={v!r}: expected a number of GiB between 0 and 16")
    return x


SCALE8 = _choice("K3_SCALE8", ("expand", "kernel"))
MALLOC_TRIM = _choice("K3_MALLOC_TRIM", ("1", "log"))
EMB8 = _choice("K3_EMB8", ("1",)) == "1"
BALLAST_GIB = _ballast()


def active() -> bool:
    return bool(SCALE8) or EMB8


# ---------------------------------------------------------------------------------------------------------------
# scale8 codec (pure torch, CPU): used by the pack-side converter, the loader's expand mode and the tests
# ---------------------------------------------------------------------------------------------------------------

def _pow2_gain(mag: torch.Tensor) -> torch.Tensor:
    """Per-row power of two closest to the geometric mean of the non-zero magnitudes ([E, N] float64 -> [E] float64)."""
    nz = mag > 0
    lg = torch.where(nz, torch.log2(mag.clamp_min(1e-300)), torch.zeros_like(mag))
    cnt = nz.sum(1).clamp_min(1)
    return torch.pow(2.0, torch.round(lg.sum(1) / cnt))


def _boundaries(mags: torch.Tensor) -> torch.Tensor:
    """Decision thresholds between sorted positive magnitudes: geometric midpoints (nearest level in the log domain)."""
    return torch.sqrt(mags[:-1] * mags[1:])


def scale8_fit(big: torch.Tensor, small: torch.Tensor, lloyd: int = 2) -> dict:
    """big [E, N] fp16 (g_suh / u_suh / d_svh of one layer), small [E, M] fp16 (the other vector of the same matrices).

    Returns q8 uint8 [E, N], lut fp16 [1, 256] (entries 0..127 = +magnitudes ascending, 128..255 = the same negated), small fp16 [E, M] (= small * gain,
    exact because the gain is a power of two) and stats. The matrix a kernel builds from (q8, lut, small) equals the one from (big, small) except for the
    rounding of big / gain to the table: relative error per element `rel_rms` / `rel_max`.
    """
    assert big.dtype == torch.float16 and small.dtype == torch.float16 and big.dim() == 2 and small.dim() == 2 and big.shape[0] == small.shape[0]
    b = big.double()
    mag = b.abs()
    gain = _pow2_gain(mag)
    small_adj = (small.double() * gain[:, None]).to(torch.float16)
    # a power-of-two gain is exact unless the product leaves the fp16 range (overflow or subnormal): give those experts gain 1
    bad = ~((small_adj.double() == small.double() * gain[:, None]).all(1))
    if bool(bad.any()):
        gain = torch.where(bad, torch.ones_like(gain), gain)
        small_adj = (small.double() * gain[:, None]).to(torch.float16)
    norm = mag / gain[:, None]
    nzv = norm[norm > 0]
    has_zero = bool((norm == 0).any())
    n_lv = LEVELS - (1 if has_zero else 0)
    if nzv.numel() == 0:
        levels = torch.ones(n_lv, dtype=torch.float64)
    else:
        lo, hi = math.log(float(nzv.min())), math.log(float(nzv.max()))
        if hi - lo < 1e-9:
            hi = lo + 1e-9
        lv = torch.linspace(lo, hi, n_lv, dtype=torch.float64)
        x = torch.log(nzv)
        uniq = torch.unique(nzv)
        if uniq.numel() <= n_lv:
            # the vectors already sit on a table of this size (a converter that fitted its scales with this function): reproduce it, error zero
            lv = torch.log(torch.cat([uniq, uniq[-1:].expand(n_lv - uniq.numel())]))
            lloyd = -1
        if lloyd > 0:
            # start from the high-resolution optimum for squared (relative) error: level density ~ (sample density)^(1/3), then Lloyd iterations;
            # the two end levels stay on min / max so that the largest error is bounded by the neighbouring step
            bins = 4096
            hist = torch.histc(x, bins=bins, min=lo, max=hi).pow(1.0 / 3.0)
            hist = hist + FLOOR * hist.mean()                 # part of the levels stays evenly spread: bounds the largest error in the tails
            cdf = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(hist, 0)]) / hist.sum()
            edges = torch.linspace(lo, hi, bins + 1, dtype=torch.float64)
            t = torch.linspace(0.0, 1.0, n_lv, dtype=torch.float64)
            j = torch.searchsorted(cdf, t, right=True).clamp(1, bins) - 1
            frac = ((t - cdf[j]) / (cdf[j + 1] - cdf[j]).clamp_min(1e-300)).clamp(0.0, 1.0)
            lv = edges[j] + frac * (edges[j + 1] - edges[j])
            lv[0], lv[-1] = lo, hi
        for _ in range(max(0, lloyd - 1)):
            idx = torch.bucketize(x, (lv[:-1] + lv[1:]) / 2)
            s = torch.zeros(n_lv, dtype=torch.float64).scatter_add_(0, idx, x)
            c = torch.zeros(n_lv, dtype=torch.float64).scatter_add_(0, idx, torch.ones_like(x))
            new = torch.where(c > 0, s / c.clamp_min(1), lv)
            new[0], new[-1] = lo, hi
            lv = torch.sort(new).values
        levels = torch.exp(lv)
    mags16 = levels.to(torch.float16)
    if has_zero:
        mags16 = torch.cat([torch.zeros(1, dtype=torch.float16), mags16])
    if not bool(torch.isfinite(mags16).all()):
        raise ValueError("scale8: a table entry is not finite in fp16")
    m = mags16.double()
    if has_zero:
        code = torch.where(norm > 0, torch.bucketize(norm, _boundaries(m[1:])) + 1, torch.zeros(norm.shape, dtype=torch.long))
    else:
        code = torch.bucketize(norm, _boundaries(m))
    q8 = (code + torch.signbit(b).long() * LEVELS).to(torch.uint8)
    lut = torch.cat([mags16, -mags16]).reshape(1, 2 * LEVELS)
    rec = scale8_dequant(q8, lut).double() * gain[:, None]
    nz = mag > 0
    rel = torch.where(nz, (rec - b).abs() / mag.clamp_min(1e-300), (rec != 0).double())
    stats = {"rel_rms": float(rel.pow(2).mean().sqrt()), "rel_max": float(rel.max()), "zeros": int((~nz).sum()),
             "range": float(nzv.max() / nzv.min()) if nzv.numel() else 1.0, "gain_log2_min": float(torch.log2(gain).min()),
             "gain_log2_max": float(torch.log2(gain).max()), "gain_fallback": int(bad.sum()),
             "sign_errors": int((torch.signbit(rec) != torch.signbit(b))[nz].sum())}
    return {"q8": q8, "lut": lut, "small": small_adj, "stats": stats}


def scale8_dequant(q8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """fp16 [E, N] the kernels multiply with: lut[code]. lut is [1, 256] (one table per layer and vector) or [E, 256]."""
    assert q8.dtype == torch.uint8 and lut.dtype == torch.float16 and lut.shape[-1] == 2 * LEVELS
    if lut.shape[0] == 1:
        return lut[0][q8.long()]
    return torch.gather(lut, 1, q8.long())


# ---------------------------------------------------------------------------------------------------------------
# emb8 codec
# ---------------------------------------------------------------------------------------------------------------

def emb8_encode(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """w [R, H] (bf16 rows of this rank's vocabulary shard) -> q8 int8 [R, H], scale fp32 [R] with row ~ q8 * scale (symmetric, 127 = the row's max)."""
    x = w.float()
    amax = x.abs().amax(dim=1)
    scale = (amax / 127.0).to(torch.float32)
    q = torch.where(scale[:, None] > 0, torch.round(x / scale.clamp_min(1e-30)[:, None]), torch.zeros_like(x)).clamp_(-127, 127).to(torch.int8)
    rec = (q.float() * scale[:, None]).to(w.dtype).float()
    num, den = (rec - x).pow(2).sum(1), x.pow(2).sum(1)
    rel = torch.where(den > 0, (num / den.clamp_min(1e-30)).sqrt(), torch.zeros_like(den))
    return q, scale, {"rel_rms_mean": float(rel.mean()), "rel_rms_max": float(rel.max()), "zero_rows": int((amax == 0).sum())}


def emb8_lookup(q8: torch.Tensor, scale: torch.Tensor, ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q8[ids].to(torch.float32) * scale[ids].unsqueeze(-1)).to(dtype)


def emb8_shard(full: torch.Tensor, tp: int, rank: int, padding: int = 64) -> torch.Tensor:
    """The rows VocabParallelEmbedding keeps on `rank` (no added vocabulary): padded vocab / tp rows starting at rank * that, rows past the vocab are zero."""
    v = full.shape[0]
    per = (((v + padding - 1) // padding) * padding) // tp
    a, b = min(rank * per, v), min((rank + 1) * per, v)
    out = torch.zeros((per, full.shape[1]), dtype=full.dtype)
    out[:b - a] = full[a:b]
    return out


def _refuse_loader(param, loaded_weight, *a, **kw):
    raise RuntimeError("this parameter is filled from the pack's mem2 sidecar by the k3pack loader")


def emb8_method():
    """Quant method instance for the token embedding (built lazily: needs vLLM)."""
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class Emb8Method(QuantizeMethodBase):
        def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype, **extra):
            rows = sum(output_partition_sizes)
            layer.register_parameter("q8", torch.nn.Parameter(torch.empty((rows, input_size_per_partition), dtype=torch.int8), requires_grad=False))
            layer.register_parameter("scale", torch.nn.Parameter(torch.empty((rows,), dtype=torch.float32), requires_grad=False))
            layer.q8.weight_loader = layer.scale.weight_loader = _refuse_loader
            layer._k3_emb_dtype = params_dtype

        def apply(self, layer, *a, **k):
            raise NotImplementedError("the 8-bit embedding has no linear form")

        def embedding(self, layer, input_):
            return emb8_lookup(layer.q8, layer.scale, input_, layer._k3_emb_dtype)

    return Emb8Method()


def emb8_class(base):
    """Subclass of the image's VocabParallelEmbedding that stores `embed_tokens` in 8 bits; any other embedding is built as stock."""

    class Emb8VocabParallelEmbedding(base):
        def __init__(self, *a, **kw):
            if str(kw.get("prefix", "")).endswith("embed_tokens") and kw.get("quant_method") is None:
                kw["quant_method"] = emb8_method()
            super().__init__(*a, **kw)

    return Emb8VocabParallelEmbedding


def check_model(model, vllm_config) -> None:
    """Refusals that need the built model (called from the model class when a switch is on)."""
    if EMB8:
        extra = getattr(vllm_config, "additional_config", None)
        if isinstance(extra, dict) and extra.get("decode_backend", "auto") != "auto":
            raise RuntimeError("K3_EMB8=1 cannot be combined with decode_backend=latency_specialized: its prepared embedding gathers bf16 rows of embed_tokens.weight")
        if not any(n.endswith("embed_tokens.q8") for n, _ in model.named_parameters()):
            raise RuntimeError("K3_EMB8=1 but the model has no embed_tokens.q8 parameter: the embedding class was not rebound")


# ---------------------------------------------------------------------------------------------------------------
# Routed experts: parameters, finalize, launches
# ---------------------------------------------------------------------------------------------------------------

class _Rows:
    """`.data[e]` = the fp16 vector of expert e (what the per-expert debug reference of moe.py reads)."""

    def __init__(self, q8, lut):
        self._q8, self._lut = q8, lut

    @property
    def data(self):
        return self

    def __getitem__(self, e):
        q = self._q8.data[e:e + 1]
        return scale8_dequant(q, self._lut.data if self._lut.data.shape[0] == 1 else self._lut.data[e:e + 1])[0]


def experts_create(mod, P) -> None:
    """Parameters of Exl3LatentExperts with K3_SCALE8 on: codes + table for the three wide vectors, fp16 for the three short ones."""
    E, H, I = mod.E, mod.H, mod.I
    for k in ("g", "u", "d"):
        n = f"{k}_{BIG[k]}"
        mod.register_parameter(f"{n}_q8", P((E, H), torch.uint8))
        mod.register_parameter(f"{n}_lut", P((1, 2 * LEVELS), torch.float16))
        mod.register_parameter(f"{k}_{SMALL[k]}", P((E, I), torch.float16))
    mod._s8 = None


def ext_has_s8(ext_mod) -> bool:
    return all(hasattr(ext_mod, f) for f in S8_EXT_FUNCS)


def experts_finalize(mod, ops) -> None:
    """Pointer tables for the kernels. expand: fp16 copies of the wide vectors, codes released. kernel: tables point at the codes."""
    for k in ("g", "u", "d"):
        assert getattr(mod, f"{k}_trellis").data.is_contiguous()
    if SCALE8 == "kernel" and not ext_has_s8(ops.ext()):
        raise RuntimeError("K3_SCALE8=kernel needs the ExLlamaV3 extension with " + " / ".join(S8_EXT_FUNCS) + " (not in this overlay); "
                           "use K3_SCALE8=expand for the quality check, or leave it off")
    tabs, luts, views = {}, {}, {}
    for k in ("g", "u", "d"):
        n = f"{k}_{BIG[k]}"
        q8, lut, small = getattr(mod, f"{n}_q8"), getattr(mod, f"{n}_lut"), getattr(mod, f"{k}_{SMALL[k]}")
        if SCALE8 == "expand":
            wide = scale8_dequant(q8.data, lut.data).contiguous()
            views[n] = wide
            wide_ptr = ops.ptr_table(wide)
        else:
            wide_ptr = ops.ptr_table(q8.data)
            luts[k] = lut.data
        tr = ops.ptr_table(getattr(mod, f"{k}_trellis").data)
        sm = ops.ptr_table(small.data)
        tabs[k] = (tr, wide_ptr, sm) if BIG[k] == "suh" else (tr, sm, wide_ptr)
    for k in ("g", "u", "d"):
        n = f"{k}_{BIG[k]}"
        if SCALE8 == "expand":
            q8 = getattr(mod, f"{n}_q8")
            object.__setattr__(mod, n, _Expanded(views[n]))
            q8.data = torch.empty((0,), dtype=torch.uint8, device=q8.device)          # the codes are not needed any more: memory as with fp16
        else:
            object.__setattr__(mod, n, _Rows(getattr(mod, f"{n}_q8"), getattr(mod, f"{n}_lut")))
    mod.tabs = tabs
    mod._s8 = luts if SCALE8 == "kernel" else None


class _Expanded:
    def __init__(self, t):
        self.data = t


def coop_launch_s8(ops, sc, x16, sel, rw, tabs, luts, kg, kd, situ_linear_beta):
    """exl3_moe_coop with 8-bit wide scale vectors: the argument list of exl3_moe_coop followed by the three tables (g_suh, u_suh, d_svh), each a
    256-entry fp16 device tensor. The g/u suh and d svh pointer tables point at uint8 rows."""
    t = x16.shape[0]
    ops.ext().exl3_moe_coop_s8(
        x16, sel, rw, -1, -1, sc.hi,
        *tabs["g"], *tabs["u"], *tabs["d"],
        None, None, None,
        float(kg), float(kg), float(kd), False, True,
        ops.COOP_ACT_SITU, float(situ_linear_beta), True,
        sc.had_g, sc.had_u, sc.gu_g, sc.gu_u, sc.act_out, sc.d_out, sc.ctr, sc.out,
        None, None,
        luts["g"], luts["u"], luts["d"],
    )
    return sc.out[:t]


class _S8Ext:
    """Presents exl3_moe_s8 under the name exl3_moe with the three tables appended, so ops.tiers_forward (the plan around the launches) is reused unchanged."""

    def __init__(self, real, luts):
        self._real, self._luts = real, luts

    def exl3_moe(self, *args):
        return self._real.exl3_moe_s8(*args, self._luts["g"], self._luts["u"], self._luts["d"])

    def __getattr__(self, name):
        return getattr(self._real, name)


def tiers_forward_s8(ops, ts, y16, sel, w, tabs, luts, kg, kd, n_experts, situ_linear_beta):
    real = ops.ext
    proxy = _S8Ext(real(), luts)
    ops.ext = lambda: proxy
    try:
        return ops.tiers_forward(ts, y16, sel, w, tabs, kg, kd, n_experts, situ_linear_beta)
    finally:
        ops.ext = real


# ---------------------------------------------------------------------------------------------------------------
# Sidecar (PACK/mem2): what the loader skips in the pack and reads instead
# ---------------------------------------------------------------------------------------------------------------

def pack_id(man: dict) -> str:
    """Ties a sidecar to one pack: file names and sizes, rank, K map (the manifest's creation time would also change on a re-pack of equal content)."""
    h = hashlib.sha256()
    h.update(json.dumps({"files": {k: v["size"] for k, v in sorted(man["files"].items())}, "tp": man["tp_size"], "rank": man["tp_rank"],
                         "kmap": man.get("kmap")}, sort_keys=True).encode())
    return h.hexdigest()[:24]


class Plan:
    def __init__(self):
        self.skip: set[str] = set()
        self.files: list[str] = []
        self.features: list[str] = []


def plan(pack: str, man: dict) -> Plan | None:
    """None with both switches off (the loader then runs exactly as before, whether or not a sidecar exists)."""
    if not active():
        return None
    mp = os.path.join(pack, SIDECAR_DIR, SIDECAR_MANIFEST)
    want = [f for f, on in (("scale8", bool(SCALE8)), ("emb8", EMB8)) if on]
    if not os.path.exists(mp):
        raise FileNotFoundError(f"{mp} not found: {'/'.join(want)} is switched on but this pack has no mem2 sidecar (tools/k3_mem2_convert.py {pack} "
                                + " ".join("--" + f for f in want) + ")")
    side = json.load(open(mp))
    if side.get("format") != SIDECAR_FORMAT:
        raise ValueError(f"{mp}: format {side.get('format')!r}, expected {SIDECAR_FORMAT!r}")
    if side.get("pack_id") != pack_id(man):
        raise ValueError(f"{mp} was made for another pack (pack_id {side.get('pack_id')} != {pack_id(man)}): re-run tools/k3_mem2_convert.py")
    p = Plan()
    for f in want:
        feat = (side.get("features") or {}).get(f)
        if not feat or not feat.get("complete"):
            raise ValueError(f"{mp}: feature {f} is missing or incomplete; run tools/k3_mem2_convert.py {pack} --{f}")
        for rel, meta in sorted(feat["files"].items()):
            path = os.path.join(pack, rel)
            if not os.path.exists(path) or os.path.getsize(path) != meta["size"]:
                raise ValueError(f"{rel}: missing or size differs from {SIDECAR_MANIFEST}")
            p.files.append(path)
        p.skip.update(feat["replaces"])
        p.features.append(f)
    log.info("[k3-mem2] sidecar %s: %s, %d files, %d pack tensors replaced", mp, "+".join(p.features), len(p.files), len(p.skip))
    return p


# ---------------------------------------------------------------------------------------------------------------
# Ballast (fill test)
# ---------------------------------------------------------------------------------------------------------------

def install_ballast(model) -> int:
    if BALLAST_GIB <= 0:
        return 0
    n = int(BALLAST_GIB * 2**30)
    dev = next(model.parameters()).device
    t = torch.empty((n,), dtype=torch.uint8, device=dev)
    t.zero_()                                              # touch every page: on unified memory an untouched allocation is not resident
    model._k3_ballast = t
    log.warning("[k3-mem2] BALLAST: %.2f GiB allocated and zeroed on %s (K3_MEM_BALLAST_GIB; stands in for extra expert bits in the fill test)", n / 2**30, dev)
    return n


def rss() -> dict:
    """RssAnon / RssFile / RssShmem / VmRSS of this process in GiB (Linux; empty elsewhere)."""
    out = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem"):
                    out[k] = int(v.split()[0]) / 2**20
    except OSError:
        pass
    return out


def malloc_trim() -> dict | None:
    """K3_MALLOC_TRIM: log this process's resident memory by kind, and with `1` return freed C-heap pages to the kernel first."""
    if not MALLOC_TRIM:
        return None
    before, freed = rss(), None
    if MALLOC_TRIM == "1":
        try:
            import ctypes
            freed = int(ctypes.CDLL("libc.so.6").malloc_trim(0))
        except (OSError, AttributeError):
            freed = None
    after = rss()
    fmt = lambda d: " ".join(f"{k} {v:.2f}" for k, v in sorted(d.items())) or "n/a"
    log.info("[k3-mem2] host memory (GiB) before: %s | after malloc_trim(%s): %s", fmt(before), "not run" if MALLOC_TRIM == "log" else freed, fmt(after))
    return {"before": before, "after": after, "trim": freed}


def log_state() -> None:
    if active() or BALLAST_GIB or MALLOC_TRIM:
        log.info("[k3-mem2] switches: K3_SCALE8=%s K3_EMB8=%s K3_MEM_BALLAST_GIB=%g K3_MALLOC_TRIM=%s", SCALE8 or "off", "1" if EMB8 else "off", BALLAST_GIB,
                 MALLOC_TRIM or "off")
