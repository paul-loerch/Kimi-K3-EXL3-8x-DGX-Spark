# Kimi-K3 EXL3 on eight DGX Sparks

Serve **Kimi-K3 in mixed-precision EXL3 (`pack-dn6`, `~1.96 bpw`, `88.534 GiB/node`)** with **vLLM + custom NVIDIA SM121 (GB10) CUDA kernels** across **eight NVIDIA DGX Spark** nodes: tensor parallel 8 + decode context parallel 8 over a 100 GbE RoCE fabric, **MXFP8 DSpark-Block5 (`K=5`, + local INT8 Markov + suffix-hybrid splice)**, full **BF16 MoonViT-V2 Vision**, and the model's full **1,048,576-token (1M)** context window.

- **Pre-Sharded Weights (Hugging Face):** [`ilovex86/Kimi-K3-EXL3`](https://huggingface.co/ilovex86/Kimi-K3-EXL3)
- **Sibling Recipe:** [`paul-loerch/Kimi-K3.1-Pro-EXL3-8x-DGX-Spark`](https://github.com/paul-loerch/Kimi-K3.1-Pro-EXL3-8x-DGX-Spark)

[Results](#results-at-a-glance) · [What it is](#what-it-is) · [Requirements](#requirements) · [Quick start](#quick-start) · [Configuration](#configuration) · [Operations](#operations) · [How it works](#how-it-works) · [Patches](#patches) · [Benchmarks](#benchmarks) · [Known limitations](#known-limitations)

---

## Results at a glance

### Quality Gate (`64` Rows, `131,008` Positions vs. Native `Kimi-K3` FP32 Teacher)

```text
+-----------------------+----------+----------+-----------+----------+----------+-----------+----------+
| Checkpoint            | Size/N   | Gen KL v | Gen Top-1 | Gen Top5 | All KL v | All Top-1 | CVaR99 v |
+-----------------------+----------+----------+-----------+----------+----------+-----------+----------+
| pack-dn5 (Wave 3)     | 87.83 GiB|  0.00800 |   97.57%  |  99.90%  |  0.01432 |   96.33%  |   0.348  |
| pack-dn6 (Released)   | 88.53 GiB|  0.00796 |   97.83%  |  99.92%  |  0.01314 |   96.32%  |   0.320  |
+-----------------------+----------+----------+-----------+----------+----------+-----------+----------+
```

### Serving Speed & Practical Arena v2 (`8× DGX Spark`, `C=1`)

```text
+-----------------------------------------------+---------------------+---------------------------------------------------+
| Metric / Gate                                 | Measured Result     | Notes                                             |
+-----------------------------------------------+---------------------+---------------------------------------------------+
| Code Decode (No-Think, T=0.6 / T=0.0)         | 29.08 / 28.35 tok/s | MXFP8 DSpark-Block5 (K=5 + suffix-hybrid splice)  |
| Chat Decode (No-Think, T=0.0 / T=0.6)         | 21.51 / 19.45 tok/s | Calibrated dynamic speculative depth              |
| Reasoning Code / Copy-Edit (T=0.0)            | 27.44 / 43.43 tok/s | Exact speculative verification                    |
| Cold Uncached Prefill (16k / 43k)             | 540.8 / 535.6 tok/s | SM121 1-tier EXL3 MoE + g46-vis-1m pipeline       |
| Context Window & Vision                       | 1,048,576 tok · 5/5 | 1,060,226-tok KV pool + BF16 MoonViT-V2 Vision    |
| Practical Arena v2 (effort=low, C=1)          | 4/4·15/16·7->8·24/32| Tools · Coding · Edit P@1->P@2 · LCB v6 (75.0%)   |
+-----------------------------------------------+---------------------+---------------------------------------------------+
```

See [BENCHMARKS.md](BENCHMARKS.md) for full breakdowns and head-to-head Practical Arena v2 results.

---

## What it is

| Component | Specification |
|---|---|
| **Weights** | [`ilovex86/Kimi-K3-EXL3`](https://huggingface.co/ilovex86/Kimi-K3-EXL3) (`k3pack-2` pre-sharded TP=8 EXL3 `pack-dn6`, `88.534 GiB/node`, `693.42 GiB` HF repo) derived from `moonshotai/Kimi-K3` |
| **Hardware** | 8 × NVIDIA DGX Spark (GB10, SM121, 128 GB unified LPDDR5X each), 100 GbE RoCE switch (MTU 9000) |
| **Architecture** | Hybrid KDA (69 layers) + Gated-NoPE MLA (24 layers) LatentMoE (93 layers, 896 experts/layer) + MoonViT-V2 Vision |
| **Speculative Decoding** | MXFP8 DSpark-Block5 (`K=5` + local INT8 Markov + suffix-hybrid splice) — exact verification, zero change to output distribution |
| **Memory Plan** | `88.534 GiB/node` weights + `3.88 GB/node` KV pool (`1,060,226` tokens across DCP=8) |
| **License** | Apache-2.0 for this repository's scripts, kernels, and docs; model weights retain Moonshot AI's original license ([NOTICE](NOTICE)) |

---

## Requirements

- **Eight NVIDIA DGX Spark nodes** running DGX OS with Docker + NVIDIA Container Toolkit.
- **100 GbE RoCE fabric** with jumbo frames (`MTU 9000`) end-to-end across all eight nodes. Verify every pair with `ib_write_bw`.
- **~110 GB free NVMe per node** for the node's own rank shard (`common/` + `rank<r>/` + `vision/` + `dspark-block5/`) plus ~15 GB for Docker image and JIT caches.
- **GPU clock cap at 2,200 MHz on all 8 nodes** (`sudo nvidia-smi -lgc 0,2200`; re-apply after reboot).
- **Host settings:** `nofile >= 524288`, passwordless SSH from `NODE1` to `NODE2..NODE8`, and `DROP_CACHES=1` before start.

---

## Quick start

1. **Describe your cluster:**
   ```bash
   cp cluster.env.example cluster.env
   $EDITOR cluster.env
   ```
2. **Download each node's pre-sharded EXL3 weights** from [`ilovex86/Kimi-K3-EXL3`](https://huggingface.co/ilovex86/Kimi-K3-EXL3) (on each node `r` in `0..7`):
   ```bash
   hf download ilovex86/Kimi-K3-EXL3 \
     --include "*.json" "*.py" "*.model" "LICENSE" "common/*" "rank${r}/*" "vision/*" "dspark-block5/*" \
     --local-dir "$MODEL_DIR"
   mv "$MODEL_DIR/rank${r}/k3pack.json" "$MODEL_DIR/k3pack.json"
   mv "$MODEL_DIR/rank${r}" "$MODEL_DIR/rank"
   ```
3. **Sync the recipe & plugin overlays** to all 8 nodes and start:
   ```bash
   launch/up.sh --dry-run
   launch/up.sh --wait
   ```
4. **Query the OpenAI-compatible API** on `NODE1:8000`:
   ```bash
   curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "k3-exl3",
     "messages": [{"role": "user", "content": "Explain why two-sided Hessians help 2-bit MoE quantization in two sentences."}],
     "chat_template_kwargs": {"thinking_effort": "low"}
   }'
   ```

---

## Configuration

See `config/recipe.env` and [PATCHES.md](PATCHES.md) for every environment toggle.

## Operations

- **Always tear down cleanly with `launch/down.sh`** (never `docker kill` mid-collective on RoCE/NCCL).
- **Drop Linux page caches (`DROP_CACHES=1`)** before every boot after copying weights.
- **Monitor both GPU & ACPI thermal zones** with `launch/status.sh` — keep all 8 nodes `< 80 °C`.

## How it works

1. **Sensitivity-guided EXL3 `pack-dn6` weights:** Mixed-precision per-expert bitwidths (`Asym-7` hulls, two-sided Hessians `2sgu`, post-quantized `H_q`, 92-layer `U*`-refit, 8-bit `lm_head` & late `D/U`). See the [plain-language quantization guide](https://github.com/paul-loerch/presentations/blob/main/paper-braindump/exl3-optimizations-easy.md) and the [technical paper](https://github.com/paul-loerch/presentations/blob/main/paper-braindump/exl3-optimizations.pdf).
2. **Native SM121 (Blackwell GB10) CUDA kernels:** Zero-spill `EXL3_GEMV=3`, 1-tier fused Gate+Up SM121 EXL3 MoE, cooperative decode GEMM, native SM121 KDA RecoverSSM verify/commit, and RoCE one-shot/two-shot collectives.
3. **Exact MXFP8 DSpark-Block5 Speculative Decoding:** Verifies up to `K=5` tokens per forward pass with calibrated dynamic depth without changing the output distribution.

## Patches

All runtime patches and SM121 CUDA kernels are cataloged in [PATCHES.md](PATCHES.md).

## Benchmarks

Full quality gates and Practical Arena v2 results live in [BENCHMARKS.md](BENCHMARKS.md).

## Known limitations

- **Sub-2-bit quantization trade-off:** Fitting a trillion-scale MoE model into 8×128 GB unified RAM at 1M context caps weights at `~1.96 bpw`; it is not lossless relative to the native checkpoint.
- **Unified memory headroom is tight at 1M context:** Run only one serving stack at a time.
- **GPU clock cap is not persistent across reboots:** Re-apply `sudo nvidia-smi -lgc 0,2200` on all 8 nodes after any reboot.
- **Plain HTTP API:** Place a TLS/auth reverse proxy in front of `API_PORT` before exposing outside localhost.
