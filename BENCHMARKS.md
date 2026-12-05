# Benchmarks & Certification — Kimi-K3 EXL3 (`pack-dn6`) on 8× DGX Spark

All numbers in this document are measured directly on an 8× NVIDIA DGX Spark (GB10, SM121, 100 GbE RoCE, 2,200 MHz GPU clock cap) cluster with zero extrapolation.

## 1. Official 64-Row FP32 Teacher Quality Gate (`131,008` positions)

| Checkpoint | Avg bpw | Size / Rank | Gen KL LB ↓ | Gen Top-1 ↑ | Gen Top-5 ↑ | All-Pos KL LB ↓ | All-Pos Top-1 ↑ | Gen CVaR99 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pack-dn5` (Wave 3) | 1.958 | 87.83 GiB | 0.00800 | 97.57% | 99.90% | 0.01432 | 96.33% | 0.348 |
| **`pack-dn6` (Released)** | **1.960** | **88.54 GiB** | **0.00796** | **97.83%** | **99.92%** | **0.01314** | **96.32%** | **0.320** |

## 2. Speed & 1M Context Certification

| Gate / Workload | Measured (`pack-dn6` + `g46-vis-1m`) | Notes |
|---|---|---|
| Single-user Code (`T=0.6` / `T=0.0`, no-think) | **29.08 / 28.35 tok/s** | MXFP8 DSpark-Block5 (`K=5`) + suffix-hybrid |
| Single-user Chat (`T=0.0` / `T=0.6`, no-think) | **21.51 / 19.45 tok/s** | Calibrated dynamic speculative depth |
| Reasoning Code / Copy-Edit (`T=0.0`) | **27.44 / 43.43 tok/s** | Exact speculative verification |
| Cold Uncached Prefill (`16k` / `43k`) | **540.8 / 535.6 tok/s** | `MNBT=4096`, thermal-safe |
| Context Window & MoonViT-V2 Vision | **1,048,576 tok · 5/5 Vision PASS** | `1,060,226`-token KV pool + unquantized BF16 vision |

## 3. Practical Arena v2 — Head-to-Head (`Kimi-K3 pack-dn6` vs `Kimi-K3.1-Pro EXL3 v3`)

Evaluated apples-to-apples at `effort=low`, `C=1` on the exact same 8× DGX Spark cluster:

| Model | Effort | Tools | Hard Coding | Edit P@1 → P@2 | LCB v6 (32) | Showcase WebKit Clean | Blind Visual (/50) | Blind Wins | Loop/Trunc Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Kimi-K3 EXL3` (`pack-dn6`)** | low | **4/4** | **15/16** | 7/8 → 8/8 | 24/32 (8E/9M/7H) | **6/6** | 33.5 / 50 | 0 / 6 | 4/62 (6.5%) |
| **`Kimi-K3.1-Pro EXL3 v3` (`pack-k31-v3`)** | low | **4/4** | **15/16** | **8/8 → 8/8** | **26/32** (8E/11M/7H) | 5/6 *(+`01_saas` 6/7)* | **40.8 / 50** | **6 / 6** | **2/62 (3.2%)** |
