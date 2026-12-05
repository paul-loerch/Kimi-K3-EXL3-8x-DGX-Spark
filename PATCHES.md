# Runtime Patches & SM121 CUDA Kernels — Kimi-K3

Every custom SM121 (Blackwell GB10) kernel and runtime hook in this recipe is opt-in via `config/recipe.env`.

| Component / Switch | What it does | Measured Effect | Numerical Property |
|---|---|---|---|
| `EXL3_GEMV=3` | SM121 FP32-acc warp-direct Dense EXL3 GEMV (0 register spills) | −4.6 to −5.9 ms/step | FP32 accumulation |
| `EXL3_MOE_COOP_FAST_B=1` | Cooperative decode MoE Kernel B (`WKK=1, WN=8`, 0 spills) + autotune cache | −4.2+ ms/step at `M=6..8` | bit-exact |
| `EXL3_MOE_SM121=1` + `K3_MOE_SM121_1TIER=1` | 17-pair fused Gate+Up + `red.v4.f32` + 1-tier MoE prefill dispatch | 2.4× faster MoE prefill | reduction order |
| `K3_KDA_VERIFY_SM121=1` + `K3_KDA_FUSE_ONORM=1` | Native SM121 fused depth-4 causal conv1d + parent-aware KDA RecoverSSM verify & commit + gated RMSNorm | −1.26 ms/step (`M≤8`) | max_abs ≤ 1e-6 |
| `K3_ATTN_RES_SM121=1` + `K3_FUSE_*` | Fused AttnRes, RMSNorm, residual/mask/prep/mmout epilogues | Cuts launch overhead across 93 layers | bit-exact / FP32 |
| `K3_CUTE_ROUTER=1` + `K3_CUTE_SKINNY=1` | CuTe DSL SM121 router GEMV + skinny projections | Faster decode projection tail | minimal FP32 |
| `VLLM_GB10_ONESHOT_AR=1` + `VLLM_GB10_ROCE=1` | One-shot/two-shot RoCE all-reduce & DCP reduce-scatter over 100 GbE | Cuts 186-layer collective latency | fixed rank order |
| `K3_SPEC=dspark` + `K3_DSPARK_LOCAL_MARKOV=1` | DSpark-Block5 (`K=5`, MXFP8 draft + local INT8 Markov + suffix-hybrid splice) + calibrated `t_K` dynamic-K | 2–4× single-user effective TPS | exact distribution |
| `K3_VISION_WEIGHTS` | Full BF16 MoonViT-V2 Vision encoder (`K3_VISION_IN_PATCH_LIMIT=8192`) | Multimodal up to 950k+ context | exact BF16 |
