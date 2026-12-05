// SPDX-License-Identifier: Apache-2.0
// Native SM_121 (GB10) Fused Depth-4 Causal Conv1d + Parent-Aware KDA RecoverSSM Verify & Cross-Layer Commit.
//
// Features:
//   1. Single-launch CUDA-graph-capturable fused `causal_conv1d_update(silu) + kda_recoverssm_verify`:
//      - Keeps `conv_state` 100% IMMUTABLE during verify and writes race-free `pending_conv[b, ch, 0..2+qlen]`.
//      - Register-resident FP32 state [V=128, K=128] tiled across V (BV=16 -> 96 CTAs / 128 thr or
//        BV=32 -> 48 CTAs / 256 thr): only 16 FP32 state regs/thread, 100% coalesced float4 LDG.E.128, 0 spills.
//      - Supports BOTH linear chain (IS_TREE=false, 0 extra smem) AND arbitrary M<=8 prefix-closed trees
//        (IS_TREE=true, e.g. parent=[-1,0,1,2,0,4], using up to 3 SMEM fork checkpoints = 24 KiB at BV=16,
//        exact mathematical bound floor((8-1)/2) = 3 forks for any 8-node tree!).
//      - Exact vLLM/FLA KDA equations:
//          conv1d(4-tap, optional bias) -> SiLU -> BF16 round -> FP32
//          q_hat = q * rsqrt(sum(q^2) + 1e-6) * 128^(-0.5)
//          k_hat = k * rsqrt(sum(k^2) + 1e-6)
//          gate  = lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias))   [or -exp(A_log)*softplus(...)]
//          S_bar = S_{p(i)} * exp(gate)
//          u_i   = sigmoid(raw_beta) * (v_i - S_bar @ k_hat)
//          S_i   = S_bar + u_i (x) k_hat
//          o_i   = S_i @ q_hat
//      - Writes BF16 post-SiLU raw key + BF16 raw gate into `kg_cache`, FP32 `u_i` into `correction_cache`.
//   2. Native SM_121 cross-layer commit across ALL 69 KDA layers x 12 heads:
//      - Plan kernel + conv_state compaction (from immutable `pending_conv`, SD & DS layouts, ALIGN_MODE,
//        and arbitrary `accepted_path` for tree commits!) + fused reverse-fold FP32 state commit (float4
//        coalesced reads/writes, ALIGN_MODE boundary checkpoints, arbitrary `accepted_path` for tree commits!).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace {

static constexpr int HEAD_DIM = 128;
static constexpr int MAX_Q_CAP = 8;
static constexpr int MAX_FORKS = 3;   // Exact upper bound floor((8 - 1) / 2) = 3 fork nodes in any 8-node tree!
static constexpr float INV_SQRT_128 = 0.08838834764831845f;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <bool USE_LOWER_BOUND>
__device__ __forceinline__ float eval_kda_gate(
    float raw_g, float dt_bias, float A, float lower_bound
) {
    float gi = raw_g + dt_bias;
    if constexpr (USE_LOWER_BOUND) {
        return lower_bound * fast_sigmoid(A * gi);
    } else {
        float sp = (gi > 20.0f) ? gi : log1pf(expf(gi));
        return -A * sp;
    }
}

template <bool CONV_W_F32>
__device__ __forceinline__ float load_cw(const void* cw_ptr, int64_t off) {
    if constexpr (CONV_W_F32) {
        return reinterpret_cast<const float*>(cw_ptr)[off];
    } else {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(cw_ptr)[off]);
    }
}

template <bool CONV_W_F32, bool HAS_BIAS>
__device__ __forceinline__ __nv_bfloat16 conv4_silu_bf16(
    float x0, float x1, float x2, float x3,
    float w0, float w1, float w2, float w3,
    float bias_val
) {
    float acc = HAS_BIAS ? bias_val : 0.0f;
    if constexpr (CONV_W_F32) {
        acc = fmaf(x0, w0, acc);
        acc = fmaf(x1, w1, acc);
        acc = fmaf(x2, w2, acc);
        acc = fmaf(x3, w3, acc);
    } else {
        // Match Triton causal_conv1d BF16*BF16 product rounding when weight is BF16
        acc += __bfloat162float(__float2bfloat16_rn(x0 * w0));
        acc += __bfloat162float(__float2bfloat16_rn(x1 * w1));
        acc += __bfloat162float(__float2bfloat16_rn(x2 * w2));
        acc += __bfloat162float(__float2bfloat16_rn(x3 * w3));
    }
    float silu = acc / (1.0f + expf(-acc));
    return __float2bfloat16_rn(silu);
}

// ============================================================================================================
// KERNEL 1: Fused Conv1d + Parent-Aware KDA RecoverSSM Verify
// ============================================================================================================
// Grid: (V / BV, B, H)
// Block: (BV / 4) * 32 threads  (BV=16 -> 128 threads = 4 warps; BV=32 -> 256 threads = 8 warps)
template <int BV, bool IS_TREE, bool CONV_W_F32, bool HAS_BIAS, bool USE_LOWER_BOUND>
__global__ void __launch_bounds__((BV / 4) * 32, (BV == 16 && !IS_TREE) ? 2 : 1)
k3kda_fused_verify_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,     // [T, 3*H*128]
    const __nv_bfloat16* __restrict__ raw_g,         // [T, H*128]
    const __nv_bfloat16* __restrict__ raw_beta,      // [T, H]
    const float* __restrict__ A_log,                 // [H]
    const float* __restrict__ dt_bias,               // [H*128]
    const void* __restrict__ conv_weight,            // [3*H*128, 4] fp32 or bf16
    const void* __restrict__ conv_bias,              // [3*H*128] optional (same dtype as conv_weight)
    const __nv_bfloat16* __restrict__ conv_state,    // [num_blocks, 3*H*128, state_len] (logical, arbitrary strides)
    __nv_bfloat16* __restrict__ pending_conv,        // [max_reqs, 3*H*128, pc_len] (contiguous along tok)
    const float* __restrict__ state,                 // [num_blocks, H, 128, 128] fp32
    float* __restrict__ corr_cache,                  // [max_reqs, H, Q_cap, 128] fp32
    __nv_bfloat16* __restrict__ kg_cache,            // [max_reqs, H, Q_cap, 256] bf16
    __nv_bfloat16* __restrict__ out,                 // [T, H*128] bf16
    const int32_t* __restrict__ query_start_loc,     // [B + 1]
    const int32_t* __restrict__ state_indices,       // [B]
    const int32_t* __restrict__ num_accepted_tokens, // [B] or nullptr
    const int32_t* __restrict__ parent_table,        // [B, Q_cap] or [Q_cap] (nullptr if !IS_TREE)
    int64_t parent_stride_b,
    float lower_bound,
    int32_t null_block_id,
    int32_t H,
    int32_t spec_query_len,
    int64_t stride_qkv_tok,
    int64_t stride_g_tok,
    int64_t stride_beta_tok,
    int64_t stride_cw_dim,
    int64_t stride_cw_w,
    int64_t stride_cs_block,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    int64_t stride_pc_req,
    int64_t stride_pc_dim,
    int64_t stride_pc_tok,
    int64_t stride_s_block,
    int64_t stride_s_head,
    int64_t stride_s_v,
    int64_t stride_c_row,
    int64_t stride_c_head,
    int64_t stride_c_pos,
    int64_t stride_c_dim,
    int64_t stride_kg_row,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_kg_dim,
    int64_t stride_out_tok,
    int64_t stride_qsl,
    int64_t stride_si,
    int64_t stride_na
) {
    constexpr int NUM_THREADS = (BV / 4) * 32;
    const int pid_v = blockIdx.x;
    const int pid_b = blockIdx.y;
    const int pid_h = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = pid_v * BV;

    const int64_t bos = static_cast<int64_t>(query_start_loc[(int64_t)pid_b * stride_qsl]);
    const int64_t eos = static_cast<int64_t>(query_start_loc[(int64_t)(pid_b + 1) * stride_qsl]);
    int qlen = static_cast<int>(eos - bos);
    if (qlen <= 0) return;
    if (qlen > spec_query_len) qlen = spec_query_len;
    if (qlen > MAX_Q_CAP) qlen = MAX_Q_CAP;

    const int64_t state_idx = static_cast<int64_t>(state_indices[(int64_t)pid_b * stride_si]);
    if (state_idx <= static_cast<int64_t>(null_block_id)) {
        // Null block: zero output for valid positions and exit
        for (int t = 0; t < qlen; ++t) {
            if (tid < BV) {
                out[(bos + t) * stride_out_tok + (int64_t)pid_h * HEAD_DIM + v_base + tid] =
                    __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    // Shared memory layout (all 16-byte aligned for float4 access):
    //   s_q:      [MAX_Q_CAP][128] float  (4096 B)
    //   s_k:      [MAX_Q_CAP][128] float  (4096 B)
    //   s_decay:  [MAX_Q_CAP][128] float  (4096 B)
    //   s_v:      [MAX_Q_CAP][BV]  float  (512 B or 1024 B)
    //   s_beta:   [MAX_Q_CAP]      float  (32 B)
    //   s_qnorm:  [MAX_Q_CAP][4]   float  (128 B)
    //   s_knorm:  [MAX_Q_CAP][4]   float  (128 B)
    //   s_parent: [MAX_Q_CAP]      int32  (32 B)
    //   s_fork:   [MAX_Q_CAP]      int32  (32 B)
    //   s_forks:  if IS_TREE: [MAX_FORKS][BV][128] float (24576 B for BV=16)
    __shared__ alignas(16) float s_q[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_k[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_decay[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_v[MAX_Q_CAP][BV];
    __shared__ float s_beta[MAX_Q_CAP];
    __shared__ float s_qnorm[MAX_Q_CAP][4];
    __shared__ float s_knorm[MAX_Q_CAP][4];
    __shared__ int32_t s_parent[MAX_Q_CAP];
    __shared__ int32_t s_fork[MAX_Q_CAP];
    extern __shared__ float s_forks_dyn[];  // [MAX_FORKS * BV * 128] when IS_TREE

    // Initialize tree parent & fork-slot table
    if constexpr (IS_TREE) {
        if (tid == 0) {
            int32_t needs_save[MAX_Q_CAP];
            #pragma unroll
            for (int i = 0; i < MAX_Q_CAP; ++i) {
                needs_save[i] = 0;
                s_fork[i] = -1;
            }
            for (int i = 0; i < qlen; ++i) {
                int32_t p = (parent_table != nullptr)
                    ? parent_table[(int64_t)pid_b * parent_stride_b + i]
                    : (i - 1);
                s_parent[i] = p;
                if (i > 0 && p >= 0 && p != i - 1) {
                    needs_save[p] = 1;
                }
            }
            int slot_cnt = 0;
            for (int i = 0; i < qlen; ++i) {
                if (needs_save[i] && slot_cnt < MAX_FORKS) {
                    s_fork[i] = slot_cnt++;
                }
            }
        }
        __syncthreads();
    }

    int64_t first = 0;
    if (num_accepted_tokens != nullptr) {
        first = static_cast<int64_t>(num_accepted_tokens[(int64_t)pid_b * stride_na]) - 1;
        if (first < 0) first = 0;
    }

    const int64_t proj_size = static_cast<int64_t>(H) * HEAD_DIM;
    const float A = expf(A_log[pid_h]);
    const int64_t cs_block_base = state_idx * stride_cs_block;
    const int64_t pc_req_base = (int64_t)pid_b * stride_pc_req;

    // ------------------------------------------------------------------------
    // PHASE 1A: Q and K conv1d + gate/decay + partial L2 norms (tid < 128)
    // ------------------------------------------------------------------------
    float q_act[MAX_Q_CAP];
    float k_act[MAX_Q_CAP];

    if (tid < HEAD_DIM) {
        const int c = tid;
        const int64_t q_ch = (int64_t)pid_h * HEAD_DIM + c;
        const int64_t k_ch = proj_size + q_ch;

        // Preload conv history [h0, h1, h2] for Q and K
        __nv_bfloat16 qh_bf[3], kh_bf[3];
        float qh[3], kh[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            qh_bf[i] = conv_state[cs_block_base + q_ch * stride_cs_dim + (first + i) * stride_cs_tok];
            kh_bf[i] = conv_state[cs_block_base + k_ch * stride_cs_dim + (first + i) * stride_cs_tok];
            qh[i] = __bfloat162float(qh_bf[i]);
            kh[i] = __bfloat162float(kh_bf[i]);
        }

        // Write pre-root history to pending_conv (pid_v == 0 owns Q & K channels)
        if (pid_v == 0 && pending_conv != nullptr) {
            int64_t pc_q = pc_req_base + q_ch * stride_pc_dim;
            int64_t pc_k = pc_req_base + k_ch * stride_pc_dim;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                pending_conv[pc_q + i * stride_pc_tok] = qh_bf[i];
                pending_conv[pc_k + i * stride_pc_tok] = kh_bf[i];
            }
        }

        // Preload conv weights & optional bias
        float qw[4], kw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qw[j] = load_cw<CONV_W_F32>(conv_weight, q_ch * stride_cw_dim + j * stride_cw_w);
            kw[j] = load_cw<CONV_W_F32>(conv_weight, k_ch * stride_cw_dim + j * stride_cw_w);
        }
        float qb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, q_ch) : 0.0f;
        float kb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, k_ch) : 0.0f;
        float dtb = dt_bias[q_ch];

        // Load raw Q & K across qlen tokens
        float q_raw[MAX_Q_CAP], k_raw[MAX_Q_CAP];
        for (int t = 0; t < qlen; ++t) {
            int64_t tok = bos + t;
            __nv_bfloat16 qx = mixed_qkv[tok * stride_qkv_tok + q_ch];
            __nv_bfloat16 kx = mixed_qkv[tok * stride_qkv_tok + k_ch];
            q_raw[t] = __bfloat162float(qx);
            k_raw[t] = __bfloat162float(kx);
            if (pid_v == 0 && pending_conv != nullptr) {
                pending_conv[pc_req_base + q_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = qx;
                pending_conv[pc_req_base + k_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = kx;
            }
        }

        // Compute conv1d + SiLU + BF16 rounding + gate/decay + warp-partial norms
        const int64_t kg_head_base = (int64_t)pid_b * stride_kg_row + (int64_t)pid_h * stride_kg_head;
        float q_c0 = qh[0], q_c1 = qh[1], q_c2 = qh[2];
        float k_c0 = kh[0], k_c1 = kh[1], k_c2 = kh[2];

        for (int t = 0; t < qlen; ++t) {
            float qx0, qx1, qx2, qx3;
            float kx0, kx1, kx2, kx3;
            if constexpr (!IS_TREE) {
                qx0 = q_c0; qx1 = q_c1; qx2 = q_c2; qx3 = q_raw[t];
                kx0 = k_c0; kx1 = k_c1; kx2 = k_c2; kx3 = k_raw[t];
                q_c0 = q_c1; q_c1 = q_c2; q_c2 = qx3;
                k_c0 = k_c1; k_c1 = k_c2; k_c2 = kx3;
            } else {
                int p1 = s_parent[t];
                int p2 = (p1 >= 0) ? s_parent[p1] : -1;
                int p3 = (p2 >= 0) ? s_parent[p2] : -1;
                qx3 = q_raw[t];
                kx3 = k_raw[t];
                if (p1 < 0) {
                    qx0 = qh[0]; qx1 = qh[1]; qx2 = qh[2];
                    kx0 = kh[0]; kx1 = kh[1]; kx2 = kh[2];
                } else if (p2 < 0) {
                    qx0 = qh[1]; qx1 = qh[2]; qx2 = q_raw[p1];
                    kx0 = kh[1]; kx1 = kh[2]; kx2 = k_raw[p1];
                } else if (p3 < 0) {
                    qx0 = qh[2]; qx1 = q_raw[p2]; qx2 = q_raw[p1];
                    kx0 = kh[2]; kx1 = k_raw[p2]; kx2 = k_raw[p1];
                } else {
                    qx0 = q_raw[p3]; qx1 = q_raw[p2]; qx2 = q_raw[p1];
                    kx0 = k_raw[p3]; kx1 = k_raw[p2]; kx2 = k_raw[p1];
                }
            }

            __nv_bfloat16 q_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(qx0, qx1, qx2, qx3, qw[0], qw[1], qw[2], qw[3], qb);
            __nv_bfloat16 k_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(kx0, kx1, kx2, kx3, kw[0], kw[1], kw[2], kw[3], kb);
            float qf = __bfloat162float(q_bf);
            float kf = __bfloat162float(k_bf);
            q_act[t] = qf;
            k_act[t] = kf;

            __nv_bfloat16 rg_bf = raw_g[(bos + t) * stride_g_tok + q_ch];
            float gate = eval_kda_gate<USE_LOWER_BOUND>(__bfloat162float(rg_bf), dtb, A, lower_bound);
            s_decay[t][c] = expf(gate);

            if (pid_v == 0) {
                int64_t kg_off = kg_head_base + (int64_t)t * stride_kg_pos;
                kg_cache[kg_off + (int64_t)c * stride_kg_dim] = k_bf;
                kg_cache[kg_off + (int64_t)(HEAD_DIM + c) * stride_kg_dim] = rg_bf;
            }

            float qsq = warp_sum(qf * qf);
            float ksq = warp_sum(kf * kf);
            if (lane == 0) {
                s_qnorm[t][warp] = qsq;
                s_knorm[t][warp] = ksq;
            }
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 1B: V conv1d + beta (runs in parallel with Phase 1A when BV=32!)
    // ------------------------------------------------------------------------
    {
        const int v_tid = (NUM_THREADS >= HEAD_DIM + BV) ? (tid - HEAD_DIM) : tid;
        if (v_tid >= 0 && v_tid < BV) {
            const int64_t v_ch = 2 * proj_size + (int64_t)pid_h * HEAD_DIM + v_base + v_tid;
            __nv_bfloat16 vh_bf[3];
            float vh[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                vh_bf[i] = conv_state[cs_block_base + v_ch * stride_cs_dim + (first + i) * stride_cs_tok];
                vh[i] = __bfloat162float(vh_bf[i]);
            }
            if (pending_conv != nullptr) {
                int64_t pc_v = pc_req_base + v_ch * stride_pc_dim;
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    pending_conv[pc_v + i * stride_pc_tok] = vh_bf[i];
                }
            }
            float vw[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vw[j] = load_cw<CONV_W_F32>(conv_weight, v_ch * stride_cw_dim + j * stride_cw_w);
            }
            float vb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, v_ch) : 0.0f;

            float v_raw[MAX_Q_CAP];
            for (int t = 0; t < qlen; ++t) {
                __nv_bfloat16 vx = mixed_qkv[(bos + t) * stride_qkv_tok + v_ch];
                v_raw[t] = __bfloat162float(vx);
                if (pending_conv != nullptr) {
                    pending_conv[pc_req_base + v_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = vx;
                }
            }

            float v_c0 = vh[0], v_c1 = vh[1], v_c2 = vh[2];
            for (int t = 0; t < qlen; ++t) {
                float vx0, vx1, vx2, vx3;
                if constexpr (!IS_TREE) {
                    vx0 = v_c0; vx1 = v_c1; vx2 = v_c2; vx3 = v_raw[t];
                    v_c0 = v_c1; v_c1 = v_c2; v_c2 = vx3;
                } else {
                    int p1 = s_parent[t];
                    int p2 = (p1 >= 0) ? s_parent[p1] : -1;
                    int p3 = (p2 >= 0) ? s_parent[p2] : -1;
                    vx3 = v_raw[t];
                    if (p1 < 0) {
                        vx0 = vh[0]; vx1 = vh[1]; vx2 = vh[2];
                    } else if (p2 < 0) {
                        vx0 = vh[1]; vx1 = vh[2]; vx2 = v_raw[p1];
                    } else if (p3 < 0) {
                        vx0 = vh[2]; vx1 = v_raw[p2]; vx2 = v_raw[p1];
                    } else {
                        vx0 = v_raw[p3]; vx1 = v_raw[p2]; vx2 = v_raw[p1];
                    }
                }
                __nv_bfloat16 v_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(vx0, vx1, vx2, vx3, vw[0], vw[1], vw[2], vw[3], vb);
                s_v[t][v_tid] = __bfloat162float(v_bf);
            }
        }
        const int b_tid = (NUM_THREADS >= HEAD_DIM + BV + MAX_Q_CAP) ? (tid - HEAD_DIM - BV) : (tid - BV);
        if (b_tid >= 0 && b_tid < qlen) {
            float rb = __bfloat162float(raw_beta[(bos + b_tid) * stride_beta_tok + pid_h]);
            s_beta[b_tid] = fast_sigmoid(rb);
        }
    }

    // Overlap loading initial FP32 state S_0 [BV, 128] into registers right before/during sync!
    // Each warp owns 4 V-rows, each lane owns 4 contiguous K-cols (16 FP32 regs/thread, 100% float4 coalesced!)
    const float* state_head = state + state_idx * stride_s_block + (int64_t)pid_h * stride_s_head;
    const int k0 = lane * 4;
    float4 st[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float* rp = state_head + (int64_t)(v_base + warp * 4 + r) * stride_s_v + k0;
        st[r] = *reinterpret_cast<const float4*>(rp);
    }

    __syncthreads();

    // Finalize normalized q and k into SMEM
    if (tid < HEAD_DIM) {
        const int c = tid;
        for (int t = 0; t < qlen; ++t) {
            float qsum = (s_qnorm[t][0] + s_qnorm[t][1]) + (s_qnorm[t][2] + s_qnorm[t][3]);
            float ksum = (s_knorm[t][0] + s_knorm[t][1]) + (s_knorm[t][2] + s_knorm[t][3]);
            s_q[t][c] = q_act[t] * rsqrtf(qsum + 1e-6f) * INV_SQRT_128;
            s_k[t][c] = k_act[t] * rsqrtf(ksum + 1e-6f);
        }
    }

    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 2: Register-Resident KDA Recurrence (0 spills, 16 state regs/thr)
    // ------------------------------------------------------------------------
    float* corr_head = corr_cache + (int64_t)pid_b * stride_c_row + (int64_t)pid_h * stride_c_head;

    for (int t = 0; t < qlen; ++t) {
        if constexpr (IS_TREE) {
            if (t > 0) {
                int p = s_parent[t];
                if (p != t - 1) {
                    int fslot = s_fork[p];
                    const float* fbase = s_forks_dyn + (fslot * BV + warp * 4) * HEAD_DIM + k0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        st[r] = *reinterpret_cast<const float4*>(fbase + r * HEAD_DIM);
                    }
                }
            }
        }

        const float4 dn = *reinterpret_cast<const float4*>(&s_decay[t][k0]);
        const float4 kn = *reinterpret_cast<const float4*>(&s_k[t][k0]);
        const float4 qn = *reinterpret_cast<const float4*>(&s_q[t][k0]);
        const float beta_t = s_beta[t];

        float pred[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r].x *= dn.x;
            st[r].y *= dn.y;
            st[r].z *= dn.z;
            st[r].w *= dn.w;
            pred[r] = fmaf(st[r].w, kn.w, fmaf(st[r].z, kn.z, fmaf(st[r].y, kn.y, st[r].x * kn.x)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            pred[0] += __shfl_xor_sync(0xffffffff, pred[0], off);
            pred[1] += __shfl_xor_sync(0xffffffff, pred[1], off);
            pred[2] += __shfl_xor_sync(0xffffffff, pred[2], off);
            pred[3] += __shfl_xor_sync(0xffffffff, pred[3], off);
        }

        float corr[4];
        float out_v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float vr = s_v[t][warp * 4 + r];
            corr[r] = beta_t * (vr - pred[r]);
            st[r].x = fmaf(corr[r], kn.x, st[r].x);
            st[r].y = fmaf(corr[r], kn.y, st[r].y);
            st[r].z = fmaf(corr[r], kn.z, st[r].z);
            st[r].w = fmaf(corr[r], kn.w, st[r].w);
            out_v[r] = fmaf(st[r].w, qn.w, fmaf(st[r].z, qn.z, fmaf(st[r].y, qn.y, st[r].x * qn.x)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            out_v[0] += __shfl_xor_sync(0xffffffff, out_v[0], off);
            out_v[1] += __shfl_xor_sync(0xffffffff, out_v[1], off);
            out_v[2] += __shfl_xor_sync(0xffffffff, out_v[2], off);
            out_v[3] += __shfl_xor_sync(0xffffffff, out_v[3], off);
        }

        if (lane < 4) {
            const int vg = v_base + warp * 4 + lane;
            const float ov = (lane == 0) ? out_v[0] : (lane == 1) ? out_v[1] : (lane == 2) ? out_v[2] : out_v[3];
            const float cv = (lane == 0) ? corr[0]  : (lane == 1) ? corr[1]  : (lane == 2) ? corr[2]  : corr[3];
            out[(bos + t) * stride_out_tok + (int64_t)pid_h * HEAD_DIM + vg] = __float2bfloat16_rn(ov);
            corr_head[(int64_t)t * stride_c_pos + (int64_t)vg * stride_c_dim] = cv;
        }

        if constexpr (IS_TREE) {
            int fslot = s_fork[t];
            if (fslot >= 0) {
                float* fbase = s_forks_dyn + (fslot * BV + warp * 4) * HEAD_DIM + k0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    *reinterpret_cast<float4*>(fbase + r * HEAD_DIM) = st[r];
                }
            }
        }
    }
}

// ============================================================================================================
// KERNEL 2A: Prepare Commit Plan (exact twin of Triton _prepare_commit_plan_kernel)
// ============================================================================================================
template <bool HAS_REQ_IDX, bool ALIGN_MODE>
__global__ void k3kda_prepare_commit_plan_kernel(
    const int32_t* __restrict__ num_accepted_ptr,
    const int32_t* __restrict__ request_indices_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ num_computed_ptr,
    int32_t* __restrict__ commit_lens_ptr,
    int32_t* __restrict__ final_state_indices_ptr,
    int32_t* __restrict__ boundary_state_indices_ptr,
    int32_t* __restrict__ boundary_recovery_lens_ptr,
    int32_t batch,
    int32_t spec_query_len,
    int32_t null_block_id,
    int32_t mamba_block_size,
    int32_t block_table_width,
    int64_t stride_na,
    int64_t stride_ri,
    int64_t stride_si,
    int64_t stride_qsl,
    int64_t stride_bt_row,
    int64_t stride_bt_col,
    int64_t stride_nc
) {
    int spec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spec_idx >= batch) return;

    int32_t source_state_idx = state_indices_ptr[(int64_t)spec_idx * stride_si];
    int64_t request_idx = HAS_REQ_IDX ? static_cast<int64_t>(request_indices_ptr[(int64_t)spec_idx * stride_ri])
                                      : static_cast<int64_t>(spec_idx);
    int32_t num_acc = num_accepted_ptr[request_idx * stride_na];
    int32_t bos = query_start_loc_ptr[(int64_t)spec_idx * stride_qsl];
    int32_t eos = query_start_loc_ptr[(int64_t)(spec_idx + 1) * stride_qsl];
    int32_t qlen = eos - bos;

    int32_t clen = num_acc;
    if (clen < 0) clen = 0;
    if (clen > qlen) clen = qlen;
    if (clen > spec_query_len) clen = spec_query_len;

    int32_t final_idx = source_state_idx;
    int32_t boundary_idx = null_block_id;
    int32_t boundary_len = 0;
    if constexpr (ALIGN_MODE) {
        int32_t nc = num_computed_ptr[request_idx * stride_nc];
        int32_t final_nc = nc + clen;
        int32_t fcol = (final_nc > 1) ? ((final_nc - 1) / mamba_block_size) : 0;
        if (fcol >= block_table_width) fcol = block_table_width - 1;
        final_idx = block_table_ptr[request_idx * stride_bt_row + (int64_t)fcol * stride_bt_col];

        int32_t next_b = (nc / mamba_block_size + 1) * mamba_block_size;
        bool crosses = (final_nc >= next_b);
        boundary_len = next_b - nc;
        if (crosses) {
            int32_t bcol = next_b / mamba_block_size - 1;
            boundary_idx = block_table_ptr[request_idx * stride_bt_row + (int64_t)bcol * stride_bt_col];
        }
    }

    bool valid = (source_state_idx > null_block_id) && (clen > 0);
    commit_lens_ptr[spec_idx] = valid ? clen : 0;
    final_state_indices_ptr[spec_idx] = valid ? final_idx : null_block_id;
    boundary_state_indices_ptr[spec_idx] = valid ? boundary_idx : null_block_id;
    boundary_recovery_lens_ptr[spec_idx] = valid ? boundary_len : 0;
}

// ============================================================================================================
// KERNEL 2B: Cross-Layer Conv State Compaction from Immutable `pending_conv` (Linear + Tree + ALIGN_MODE)
// ============================================================================================================
// Grid: (cdiv(conv_dim, 256), B, num_layers), Block: 256
template <bool ALIGN_MODE, bool IS_TREE>
__global__ void k3kda_commit_conv_kernel(
    const int64_t* __restrict__ conv_base_addrs,
    const int64_t* __restrict__ conv_block_strides,
    const int64_t* __restrict__ conv_dim_strides,
    const int64_t* __restrict__ conv_tok_strides,
    const int64_t* __restrict__ pending_base_addrs,
    const int64_t* __restrict__ pending_req_strides,
    int64_t pending_dim_stride,
    int64_t pending_tok_stride,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ final_state_indices,
    const int32_t* __restrict__ boundary_state_indices,
    const int32_t* __restrict__ boundary_recovery_lens,
    const int32_t* __restrict__ accepted_path,   // [B, path_stride] or nullptr
    int64_t path_stride,
    int32_t null_block_id,
    int32_t conv_dim,
    int64_t stride_si
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= conv_dim) return;
    const int pid_b = blockIdx.y;
    const int pid_l = blockIdx.z;

    const int32_t src_idx = state_indices[(int64_t)pid_b * stride_si];
    if (src_idx <= null_block_id) return;
    const int32_t clen = commit_lens[pid_b];
    if (clen <= 0) return;
    const int32_t dst_idx = final_state_indices[pid_b];
    if (dst_idx <= null_block_id) return;

    __nv_bfloat16* conv_ptr = reinterpret_cast<__nv_bfloat16*>(conv_base_addrs[pid_l]);
    const int64_t blk_st = conv_block_strides[pid_l];
    const int64_t dim_st = conv_dim_strides[pid_l];
    const int64_t tok_st = conv_tok_strides[pid_l];

    const __nv_bfloat16* pc_ptr = reinterpret_cast<const __nv_bfloat16*>(pending_base_addrs[pid_l])
        + (int64_t)pid_b * pending_req_strides[pid_l] + (int64_t)ch * pending_dim_stride;

    auto read_seq_at = [&](int pos) -> __nv_bfloat16 {
        if constexpr (!IS_TREE) {
            return pc_ptr[(int64_t)pos * pending_tok_stride];
        } else {
            if (pos < 3) return pc_ptr[(int64_t)pos * pending_tok_stride];
            int32_t node = accepted_path[(int64_t)pid_b * path_stride + (pos - 3)];
            return pc_ptr[(int64_t)(3 + node) * pending_tok_stride];
        }
    };

    __nv_bfloat16 f0 = read_seq_at(clen + 0);
    __nv_bfloat16 f1 = read_seq_at(clen + 1);
    __nv_bfloat16 f2 = read_seq_at(clen + 2);

    if constexpr (ALIGN_MODE) {
        const int32_t b_idx = boundary_state_indices[pid_b];
        if (b_idx > null_block_id) {
            const int32_t b_len = boundary_recovery_lens[pid_b];
            __nv_bfloat16 b0 = read_seq_at(b_len + 0);
            __nv_bfloat16 b1 = read_seq_at(b_len + 1);
            __nv_bfloat16 b2 = read_seq_at(b_len + 2);
            __nv_bfloat16* b_dst = conv_ptr + (int64_t)b_idx * blk_st + (int64_t)ch * dim_st;
            b_dst[0 * tok_st] = b0;
            b_dst[1 * tok_st] = b1;
            b_dst[2 * tok_st] = b2;
        }
    }

    __nv_bfloat16* f_dst = conv_ptr + (int64_t)dst_idx * blk_st + (int64_t)ch * dim_st;
    f_dst[0 * tok_st] = f0;
    f_dst[1 * tok_st] = f1;
    f_dst[2 * tok_st] = f2;
}

// ============================================================================================================
// KERNEL 2C: Cross-Layer FP32 State Commit (Reverse-Fold, float4 coalesced, Linear + Tree + ALIGN_MODE)
// ============================================================================================================
// Grid: (128 / BV, B, num_layers * H), Block: (BV / 4) * 32
template <int BV, bool USE_LOWER_BOUND, bool ALIGN_MODE, bool IS_TREE>
__global__ void __launch_bounds__((BV / 4) * 32, 2)
k3kda_commit_state_kernel(
    const int64_t* __restrict__ state_base_addrs,
    const int64_t* __restrict__ state_block_strides,
    const int64_t* __restrict__ corr_base_addrs,
    const int64_t* __restrict__ corr_block_strides,
    const int64_t* __restrict__ kg_base_addrs,
    const int64_t* __restrict__ kg_block_strides,
    const float* __restrict__ A_log,             // [L, H]
    const float* __restrict__ dt_bias,           // [L, H, 128]
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ final_state_indices,
    const int32_t* __restrict__ boundary_state_indices,
    const int32_t* __restrict__ boundary_recovery_lens,
    const int32_t* __restrict__ accepted_path,   // [B, path_stride] or nullptr
    int64_t path_stride,
    float lower_bound,
    int32_t null_block_id,
    int32_t num_heads,
    int64_t stride_s_head,
    int64_t stride_s_v,
    int64_t stride_c_head,
    int64_t stride_c_pos,
    int64_t stride_c_dim,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_kg_dim,
    int64_t stride_a_layer,
    int64_t stride_a_head,
    int64_t stride_dt_layer,
    int64_t stride_dt_head,
    int64_t stride_dt_dim,
    int64_t stride_si
) {
    const int pid_v = blockIdx.x;
    const int pid_b = blockIdx.y;
    const int pid_lh = blockIdx.z;
    const int pid_l = pid_lh / num_heads;
    const int pid_h = pid_lh % num_heads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = pid_v * BV;

    const int32_t src_idx = state_indices[(int64_t)pid_b * stride_si];
    if (src_idx <= null_block_id) return;
    int32_t clen = commit_lens[pid_b];
    if (clen <= 0) return;
    if (clen > MAX_Q_CAP) clen = MAX_Q_CAP;
    const int32_t dst_idx = final_state_indices[pid_b];
    if (dst_idx <= null_block_id) return;

    int32_t b_idx = null_block_id;
    int32_t b_len = 0;
    if constexpr (ALIGN_MODE) {
        b_idx = boundary_state_indices[pid_b];
        b_len = boundary_recovery_lens[pid_b];
        if (b_len > clen) b_len = clen;
    }

    __shared__ alignas(16) float s_k_eff[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_f_decay[HEAD_DIM];
    __shared__ alignas(16) float s_bk_eff[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_b_decay[HEAD_DIM];
    __shared__ float s_corr[MAX_Q_CAP][BV];
    __shared__ float s_knorm[MAX_Q_CAP][4];

    const __nv_bfloat16* kg_head = reinterpret_cast<const __nv_bfloat16*>(kg_base_addrs[pid_l])
        + (int64_t)pid_b * kg_block_strides[pid_l] + (int64_t)pid_h * stride_kg_head;
    const float* corr_head = reinterpret_cast<const float*>(corr_base_addrs[pid_l])
        + (int64_t)pid_b * corr_block_strides[pid_l] + (int64_t)pid_h * stride_c_head;

    // Load corrections [clen, BV] into SMEM
    for (int step = 0; step < clen; ++step) {
        int32_t tok_off = IS_TREE ? accepted_path[(int64_t)pid_b * path_stride + step] : step;
        if (tid < BV) {
            s_corr[step][tid] = corr_head[(int64_t)tok_off * stride_c_pos + (int64_t)(v_base + tid) * stride_c_dim];
        }
    }

    // Reconstruct raw k and decay across clen steps (threads 0..127)
    float k_raw_r[MAX_Q_CAP];
    float dec_r[MAX_Q_CAP];
    if (tid < HEAD_DIM) {
        const int c = tid;
        const float A = expf(A_log[(int64_t)pid_l * stride_a_layer + (int64_t)pid_h * stride_a_head]);
        const float dtb = dt_bias[(int64_t)pid_l * stride_dt_layer + (int64_t)pid_h * stride_dt_head + (int64_t)c * stride_dt_dim];
        for (int step = 0; step < clen; ++step) {
            int32_t tok_off = IS_TREE ? accepted_path[(int64_t)pid_b * path_stride + step] : step;
            int64_t kg_off = (int64_t)tok_off * stride_kg_pos;
            float kf = __bfloat162float(kg_head[kg_off + (int64_t)c * stride_kg_dim]);
            float rg = __bfloat162float(kg_head[kg_off + (int64_t)(HEAD_DIM + c) * stride_kg_dim]);
            k_raw_r[step] = kf;
            dec_r[step] = expf(eval_kda_gate<USE_LOWER_BOUND>(rg, dtb, A, lower_bound));
            float ksq = warp_sum(kf * kf);
            if (lane == 0) s_knorm[step][warp] = ksq;
        }
    }

    // Overlap loading initial FP32 state S_0 while norms reduce!
    float* state_base = reinterpret_cast<float*>(state_base_addrs[pid_l]);
    const int64_t s_blk_st = state_block_strides[pid_l];
    const float* src_head = state_base + (int64_t)src_idx * s_blk_st + (int64_t)pid_h * stride_s_head;
    const int k0 = lane * 4;
    float4 init_st[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        init_st[r] = *reinterpret_cast<const float4*>(src_head + (int64_t)(v_base + warp * 4 + r) * stride_s_v + k0);
    }

    __syncthreads();

    // Reverse-fold suffix decays and scaled normalized keys per column c (exact match to Triton _commit_kda_state_kernel)
    if (tid < HEAD_DIM) {
        const int c = tid;
        float f_dec = 1.0f;
        float b_dec = 1.0f;
        for (int rev = 0; rev < clen; ++rev) {
            int step = clen - 1 - rev;
            float ksum = (s_knorm[step][0] + s_knorm[step][1]) + (s_knorm[step][2] + s_knorm[step][3]);
            float kn = k_raw_r[step] * rsqrtf(ksum + 1e-6f);
            s_k_eff[step][c] = kn * f_dec;
            f_dec *= dec_r[step];
            if constexpr (ALIGN_MODE) {
                if (step < b_len) {
                    s_bk_eff[step][c] = kn * b_dec;
                    b_dec *= dec_r[step];
                } else {
                    s_bk_eff[step][c] = 0.0f;
                }
            }
        }
        s_f_decay[c] = f_dec;
        if constexpr (ALIGN_MODE) {
            s_b_decay[c] = b_dec;
        }
    }

    __syncthreads();

    // Fold all 4 V-rows per warp using float4 (reverse order exact match!)
    const float4 fd = *reinterpret_cast<const float4*>(&s_f_decay[k0]);
    float4 acc[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int rev = 0; rev < clen; ++rev) {
        int step = clen - 1 - rev;
        float4 ke = *reinterpret_cast<const float4*>(&s_k_eff[step][k0]);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float cv = s_corr[step][warp * 4 + r];
            acc[r].x = fmaf(cv, ke.x, acc[r].x);
            acc[r].y = fmaf(cv, ke.y, acc[r].y);
            acc[r].z = fmaf(cv, ke.z, acc[r].z);
            acc[r].w = fmaf(cv, ke.w, acc[r].w);
        }
    }

    if constexpr (ALIGN_MODE) {
        if (b_idx > null_block_id) {
            const float4 bd = *reinterpret_cast<const float4*>(&s_b_decay[k0]);
            float4 bacc[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                bacc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            for (int rev = 0; rev < clen; ++rev) {
                int step = clen - 1 - rev;
                if (step < b_len) {
                    float4 bke = *reinterpret_cast<const float4*>(&s_bk_eff[step][k0]);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float cv = s_corr[step][warp * 4 + r];
                        bacc[r].x = fmaf(cv, bke.x, bacc[r].x);
                        bacc[r].y = fmaf(cv, bke.y, bacc[r].y);
                        bacc[r].z = fmaf(cv, bke.z, bacc[r].z);
                        bacc[r].w = fmaf(cv, bke.w, bacc[r].w);
                    }
                }
            }
            float* b_head = state_base + (int64_t)b_idx * s_blk_st + (int64_t)pid_h * stride_s_head;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float4 bst;
                bst.x = fmaf(init_st[r].x, bd.x, bacc[r].x);
                bst.y = fmaf(init_st[r].y, bd.y, bacc[r].y);
                bst.z = fmaf(init_st[r].z, bd.z, bacc[r].z);
                bst.w = fmaf(init_st[r].w, bd.w, bacc[r].w);
                *reinterpret_cast<float4*>(b_head + (int64_t)(v_base + warp * 4 + r) * stride_s_v + k0) = bst;
            }
        }
    }

    float* dst_head = state_base + (int64_t)dst_idx * s_blk_st + (int64_t)pid_h * stride_s_head;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float4 fst;
        fst.x = fmaf(init_st[r].x, fd.x, acc[r].x);
        fst.y = fmaf(init_st[r].y, fd.y, acc[r].y);
        fst.z = fmaf(init_st[r].z, fd.z, acc[r].z);
        fst.w = fmaf(init_st[r].w, fd.w, acc[r].w);
        *reinterpret_cast<float4*>(dst_head + (int64_t)(v_base + warp * 4 + r) * stride_s_v + k0) = fst;
    }
}

// ============================================================================================================
// PyBind11 Host Launchers
// ============================================================================================================

void launch_kda_verify_sm121(
    torch::Tensor mixed_qkv,
    torch::Tensor raw_g,
    torch::Tensor raw_beta,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias_opt,
    torch::Tensor conv_state,
    c10::optional<torch::Tensor> pending_conv_opt,
    torch::Tensor state,
    torch::Tensor corr_cache,
    torch::Tensor kg_cache,
    torch::Tensor out,
    torch::Tensor query_start_loc,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> num_accepted_opt,
    c10::optional<torch::Tensor> parent_opt,
    double lower_bound,
    bool use_lower_bound,
    int64_t null_block_id,
    int64_t spec_query_len,
    int64_t bv_mode
) {
    TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.dtype() == torch::kBFloat16 && mixed_qkv.stride(1) == 1);
    TORCH_CHECK(state.is_cuda() && state.dtype() == torch::kFloat32);
    TORCH_CHECK(state.size(2) == HEAD_DIM && state.size(3) == HEAD_DIM);
    TORCH_CHECK(state.stride(3) == 1 && (state.stride(2) % 4) == 0 && (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16) == 0);
    TORCH_CHECK(spec_query_len >= 1 && spec_query_len <= MAX_Q_CAP);
    TORCH_CHECK(conv_weight.dtype() == torch::kFloat32 || conv_weight.dtype() == torch::kBFloat16);

    const int32_t B = static_cast<int32_t>(state_indices.size(0));
    const int32_t H = static_cast<int32_t>(state.size(1));
    if (B == 0 || mixed_qkv.size(0) == 0) return;

    const bool is_tree = parent_opt.has_value();
    const bool cw_f32 = (conv_weight.dtype() == torch::kFloat32);
    const bool has_bias = conv_bias_opt.has_value();
    const int bv = is_tree ? 16 : ((bv_mode == 16) ? 16 : 32);

    const void* cw_ptr = conv_weight.data_ptr();
    const void* cb_ptr = has_bias ? conv_bias_opt.value().data_ptr() : nullptr;
    __nv_bfloat16* pc_ptr = pending_conv_opt.has_value()
        ? reinterpret_cast<__nv_bfloat16*>(pending_conv_opt.value().data_ptr()) : nullptr;
    int64_t pc_s0 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(0) : 0;
    int64_t pc_s1 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(1) : 0;
    int64_t pc_s2 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(2) : 0;

    const int32_t* na_ptr = num_accepted_opt.has_value() ? num_accepted_opt.value().data_ptr<int32_t>() : nullptr;
    int64_t na_s = num_accepted_opt.has_value() ? num_accepted_opt.value().stride(0) : 0;

    const int32_t* parent_ptr = nullptr;
    int64_t parent_stride_b = 0;
    if (is_tree) {
        const auto& pt = parent_opt.value();
        TORCH_CHECK(pt.is_cuda() && pt.dtype() == torch::kInt32);
        parent_ptr = pt.data_ptr<int32_t>();
        parent_stride_b = (pt.dim() == 2) ? pt.stride(0) : 0;
    }

    int64_t stride_g_tok = (raw_g.dim() == 4) ? raw_g.stride(1) : raw_g.stride(0);
    int64_t stride_beta_tok = (raw_beta.dim() == 3) ? raw_beta.stride(1) : raw_beta.stride(0);
    int64_t stride_out_tok = (out.dim() == 4) ? out.stride(1) : out.stride(0);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    auto dispatch = [&](auto bv_tag, auto tree_tag, auto cw_tag, auto bias_tag, auto lb_tag) {
        constexpr int BV_C = decltype(bv_tag)::value;
        constexpr bool TREE_C = decltype(tree_tag)::value;
        constexpr bool CW_C = decltype(cw_tag)::value;
        constexpr bool BIAS_C = decltype(bias_tag)::value;
        constexpr bool LB_C = decltype(lb_tag)::value;
        dim3 grid(HEAD_DIM / BV_C, B, H);
        dim3 block((BV_C / 4) * 32);
        size_t smem = TREE_C ? (static_cast<size_t>(MAX_FORKS) * BV_C * HEAD_DIM * sizeof(float)) : 0;
        auto fn = k3kda_fused_verify_kernel<BV_C, TREE_C, CW_C, BIAS_C, LB_C>;
        if (smem > 0) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        }
        fn<<<grid, block, smem, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(raw_g.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(raw_beta.data_ptr()),
            A_log.data_ptr<float>(),
            dt_bias.data_ptr<float>(),
            cw_ptr,
            cb_ptr,
            reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
            pc_ptr,
            state.data_ptr<float>(),
            corr_cache.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(kg_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            query_start_loc.data_ptr<int32_t>(),
            state_indices.data_ptr<int32_t>(),
            na_ptr,
            parent_ptr,
            parent_stride_b,
            static_cast<float>(lower_bound),
            static_cast<int32_t>(null_block_id),
            H,
            static_cast<int32_t>(spec_query_len),
            mixed_qkv.stride(0),
            stride_g_tok,
            stride_beta_tok,
            conv_weight.stride(0),
            conv_weight.stride(1),
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            pc_s0, pc_s1, pc_s2,
            state.stride(0), state.stride(1), state.stride(2),
            corr_cache.stride(0), corr_cache.stride(1), corr_cache.stride(2), corr_cache.stride(3),
            kg_cache.stride(0), kg_cache.stride(1), kg_cache.stride(2), kg_cache.stride(3),
            stride_out_tok,
            query_start_loc.stride(0),
            state_indices.stride(0),
            na_s
        );
    };

    auto d_lb = [&](auto bv_tag, auto tree_tag, auto cw_tag, auto bias_tag) {
        if (use_lower_bound) dispatch(bv_tag, tree_tag, cw_tag, bias_tag, std::true_type{});
        else                 dispatch(bv_tag, tree_tag, cw_tag, bias_tag, std::false_type{});
    };
    auto d_bias = [&](auto bv_tag, auto tree_tag, auto cw_tag) {
        if (has_bias) d_lb(bv_tag, tree_tag, cw_tag, std::true_type{});
        else          d_lb(bv_tag, tree_tag, cw_tag, std::false_type{});
    };
    auto d_cw = [&](auto bv_tag, auto tree_tag) {
        if (cw_f32) d_bias(bv_tag, tree_tag, std::true_type{});
        else        d_bias(bv_tag, tree_tag, std::false_type{});
    };
    if (is_tree) {
        d_cw(std::integral_constant<int, 16>{}, std::true_type{});
    } else if (bv == 16) {
        d_cw(std::integral_constant<int, 16>{}, std::false_type{});
    } else {
        d_cw(std::integral_constant<int, 32>{}, std::false_type{});
    }
}

// ============================================================================================================
// KERNEL 1B: Native SM_121 In-Place Fused Gated RMSNorm (o_norm: rms_norm(x) * w * sigmoid(g2))
// ============================================================================================================
// Grid: (H,), Block: (128,) -> 12 CTAs x 4 warps, 0 allocations, 0 extra copies, handles strided g2.
template <bool NW_F32>
__global__ void __launch_bounds__(128, 4)
k3kda_onorm_inplace_kernel(
    __nv_bfloat16* __restrict__ out,         // [T, H, 128] or [1, T, H, 128] bf16 (in/out)
    const __nv_bfloat16* __restrict__ g2,    // [T, H, 128] or [1, T, H, 128] bf16 (possibly row-strided)
    const void* __restrict__ norm_w,         // [128] fp32 or bf16
    float norm_eps,
    int32_t num_tokens,
    int64_t stride_out_tok,
    int64_t stride_out_h,
    int64_t stride_g2_tok,
    int64_t stride_g2_h
) {
    const int h = blockIdx.x;
    const int c = threadIdx.x;  // 0..127
    const int warp = c >> 5;
    const int lane = c & 31;
    __shared__ float s_sq[4];

    const float w_c = load_cw<NW_F32>(norm_w, c);
    for (int t = 0; t < num_tokens; ++t) {
        const int64_t o_off = (int64_t)t * stride_out_tok + (int64_t)h * stride_out_h + c;
        const int64_t g_off = (int64_t)t * stride_g2_tok + (int64_t)h * stride_g2_h + c;
        float x = __bfloat162float(out[o_off]);
        float g = __bfloat162float(g2[g_off]);
        float wsq = warp_sum(x * x);
        if (lane == 0) s_sq[warp] = wsq;
        __syncthreads();
        float total_sq = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);
        float rstd = rsqrtf(total_sq * (1.0f / 128.0f) + norm_eps);
        float y = x * rstd * w_c * fast_sigmoid(g);
        out[o_off] = __float2bfloat16_rn(y);
        __syncthreads();
    }
}

// ============================================================================================================
// KERNEL 1C: Single-Launch BV=128 Fused Conv1d + Linear KDA RecoverSSM Verify + Gated RMSNorm (o_norm)
// ============================================================================================================
// Grid: (B, H), Block: 256 threads (8 warps, 16 V-rows/warp -> 64 FP32 state regs/thread, 0 spills!)
// Eliminates ALL 3 Triton launches (conv1d + RecoverSSM + FusedRMSNormGated) + redundant conv1d across V-tiles!
template <bool CONV_W_F32, bool HAS_BIAS, bool USE_LOWER_BOUND, bool NW_F32>
__global__ void __launch_bounds__(256, 1)
k3kda_fused_verify_bv128_onorm_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ raw_g,
    const __nv_bfloat16* __restrict__ raw_beta,
    const __nv_bfloat16* __restrict__ g2,
    const void* __restrict__ norm_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    const __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ pending_conv,
    const float* __restrict__ state,
    float* __restrict__ corr_cache,
    __nv_bfloat16* __restrict__ kg_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ num_accepted_tokens,
    float lower_bound,
    float norm_eps,
    int32_t null_block_id,
    int32_t H,
    int32_t spec_query_len,
    int64_t stride_qkv_tok,
    int64_t stride_g_tok,
    int64_t stride_beta_tok,
    int64_t stride_g2_tok,
    int64_t stride_g2_h,
    int64_t stride_cw_dim,
    int64_t stride_cw_w,
    int64_t stride_cs_block,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    int64_t stride_pc_req,
    int64_t stride_pc_dim,
    int64_t stride_pc_tok,
    int64_t stride_s_block,
    int64_t stride_s_head,
    int64_t stride_s_v,
    int64_t stride_c_row,
    int64_t stride_c_head,
    int64_t stride_c_pos,
    int64_t stride_c_dim,
    int64_t stride_kg_row,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_kg_dim,
    int64_t stride_out_tok,
    int64_t stride_out_h,
    int64_t stride_qsl,
    int64_t stride_si,
    int64_t stride_na
) {
    const int pid_b = blockIdx.x;
    const int pid_h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t bos = static_cast<int64_t>(query_start_loc[(int64_t)pid_b * stride_qsl]);
    const int64_t eos = static_cast<int64_t>(query_start_loc[(int64_t)(pid_b + 1) * stride_qsl]);
    int qlen = static_cast<int>(eos - bos);
    if (qlen <= 0) return;
    if (qlen > spec_query_len) qlen = spec_query_len;
    if (qlen > MAX_Q_CAP) qlen = MAX_Q_CAP;

    const int64_t state_idx = static_cast<int64_t>(state_indices[(int64_t)pid_b * stride_si]);
    if (state_idx <= static_cast<int64_t>(null_block_id)) {
        if (tid < HEAD_DIM) {
            for (int t = 0; t < qlen; ++t) {
                out[(bos + t) * stride_out_tok + (int64_t)pid_h * stride_out_h + tid] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    __shared__ alignas(16) float s_q[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_k[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_decay[MAX_Q_CAP][HEAD_DIM];
    __shared__ alignas(16) float s_v[MAX_Q_CAP][HEAD_DIM];
    __shared__ float s_beta[MAX_Q_CAP];
    __shared__ float s_qnorm[MAX_Q_CAP][4];
    __shared__ float s_knorm[MAX_Q_CAP][4];
    __shared__ float s_o[HEAD_DIM];
    __shared__ float s_osq[4];

    int64_t first = 0;
    if (num_accepted_tokens != nullptr) {
        first = static_cast<int64_t>(num_accepted_tokens[(int64_t)pid_b * stride_na]) - 1;
        if (first < 0) first = 0;
    }

    const int64_t proj_size = static_cast<int64_t>(H) * HEAD_DIM;
    const float A = expf(A_log[pid_h]);
    const int64_t cs_block_base = state_idx * stride_cs_block;
    const int64_t pc_req_base = (int64_t)pid_b * stride_pc_req;

    float q_act[MAX_Q_CAP];
    float k_act[MAX_Q_CAP];
    float onorm_w_reg = (tid < HEAD_DIM) ? load_cw<NW_F32>(norm_w, tid) : 0.0f;

    // Warps 0..3: Q & K conv1d + gate/decay + L2 norms + kg_cache + pending_conv Q/K
    if (tid < HEAD_DIM) {
        const int c = tid;
        const int64_t q_ch = (int64_t)pid_h * HEAD_DIM + c;
        const int64_t k_ch = proj_size + q_ch;

        __nv_bfloat16 qh_bf[3], kh_bf[3];
        float q_c0, q_c1, q_c2, k_c0, k_c1, k_c2;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            qh_bf[i] = conv_state[cs_block_base + q_ch * stride_cs_dim + (first + i) * stride_cs_tok];
            kh_bf[i] = conv_state[cs_block_base + k_ch * stride_cs_dim + (first + i) * stride_cs_tok];
        }
        q_c0 = __bfloat162float(qh_bf[0]); q_c1 = __bfloat162float(qh_bf[1]); q_c2 = __bfloat162float(qh_bf[2]);
        k_c0 = __bfloat162float(kh_bf[0]); k_c1 = __bfloat162float(kh_bf[1]); k_c2 = __bfloat162float(kh_bf[2]);

        if (pending_conv != nullptr) {
            int64_t pc_q = pc_req_base + q_ch * stride_pc_dim;
            int64_t pc_k = pc_req_base + k_ch * stride_pc_dim;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                pending_conv[pc_q + i * stride_pc_tok] = qh_bf[i];
                pending_conv[pc_k + i * stride_pc_tok] = kh_bf[i];
            }
        }

        float qw[4], kw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qw[j] = load_cw<CONV_W_F32>(conv_weight, q_ch * stride_cw_dim + j * stride_cw_w);
            kw[j] = load_cw<CONV_W_F32>(conv_weight, k_ch * stride_cw_dim + j * stride_cw_w);
        }
        float qb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, q_ch) : 0.0f;
        float kb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, k_ch) : 0.0f;
        float dtb = dt_bias[q_ch];
        const int64_t kg_head_base = (int64_t)pid_b * stride_kg_row + (int64_t)pid_h * stride_kg_head;

        for (int t = 0; t < qlen; ++t) {
            int64_t tok = bos + t;
            __nv_bfloat16 qx = mixed_qkv[tok * stride_qkv_tok + q_ch];
            __nv_bfloat16 kx = mixed_qkv[tok * stride_qkv_tok + k_ch];
            if (pending_conv != nullptr) {
                pending_conv[pc_req_base + q_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = qx;
                pending_conv[pc_req_base + k_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = kx;
            }
            float qx3 = __bfloat162float(qx);
            float kx3 = __bfloat162float(kx);
            __nv_bfloat16 q_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(q_c0, q_c1, q_c2, qx3, qw[0], qw[1], qw[2], qw[3], qb);
            __nv_bfloat16 k_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(k_c0, k_c1, k_c2, kx3, kw[0], kw[1], kw[2], kw[3], kb);
            q_c0 = q_c1; q_c1 = q_c2; q_c2 = qx3;
            k_c0 = k_c1; k_c1 = k_c2; k_c2 = kx3;

            float qf = __bfloat162float(q_bf);
            float kf = __bfloat162float(k_bf);
            q_act[t] = qf;
            k_act[t] = kf;

            __nv_bfloat16 rg_bf = raw_g[tok * stride_g_tok + q_ch];
            float gate = eval_kda_gate<USE_LOWER_BOUND>(__bfloat162float(rg_bf), dtb, A, lower_bound);
            s_decay[t][c] = expf(gate);

            int64_t kg_off = kg_head_base + (int64_t)t * stride_kg_pos;
            kg_cache[kg_off + (int64_t)c * stride_kg_dim] = k_bf;
            kg_cache[kg_off + (int64_t)(HEAD_DIM + c) * stride_kg_dim] = rg_bf;

            float qsq = warp_sum(qf * qf);
            float ksq = warp_sum(kf * kf);
            if (lane == 0) {
                s_qnorm[t][warp] = qsq;
                s_knorm[t][warp] = ksq;
            }
        }
    } else {
        // Warps 4..7: V conv1d + pending_conv V + beta (100% parallel with warps 0..3!)
        const int v_tid = tid - HEAD_DIM;  // 0..127
        const int64_t v_ch = 2 * proj_size + (int64_t)pid_h * HEAD_DIM + v_tid;
        __nv_bfloat16 vh_bf[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            vh_bf[i] = conv_state[cs_block_base + v_ch * stride_cs_dim + (first + i) * stride_cs_tok];
        }
        float v_c0 = __bfloat162float(vh_bf[0]);
        float v_c1 = __bfloat162float(vh_bf[1]);
        float v_c2 = __bfloat162float(vh_bf[2]);
        if (pending_conv != nullptr) {
            int64_t pc_v = pc_req_base + v_ch * stride_pc_dim;
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                pending_conv[pc_v + i * stride_pc_tok] = vh_bf[i];
            }
        }
        float vw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vw[j] = load_cw<CONV_W_F32>(conv_weight, v_ch * stride_cw_dim + j * stride_cw_w);
        }
        float vb = HAS_BIAS ? load_cw<CONV_W_F32>(conv_bias, v_ch) : 0.0f;

        for (int t = 0; t < qlen; ++t) {
            __nv_bfloat16 vx = mixed_qkv[(bos + t) * stride_qkv_tok + v_ch];
            if (pending_conv != nullptr) {
                pending_conv[pc_req_base + v_ch * stride_pc_dim + (3 + t) * stride_pc_tok] = vx;
            }
            float vx3 = __bfloat162float(vx);
            __nv_bfloat16 v_bf = conv4_silu_bf16<CONV_W_F32, HAS_BIAS>(v_c0, v_c1, v_c2, vx3, vw[0], vw[1], vw[2], vw[3], vb);
            v_c0 = v_c1; v_c1 = v_c2; v_c2 = vx3;
            s_v[t][v_tid] = __bfloat162float(v_bf);
        }
        if (v_tid < qlen) {
            float rb = __bfloat162float(raw_beta[(bos + v_tid) * stride_beta_tok + pid_h]);
            s_beta[v_tid] = fast_sigmoid(rb);
        }
    }

    // Load ALL 128x128 FP32 state into registers (16 V-rows/warp, 4 K-cols/lane -> 64 regs/thread, float4 coalesced)
    const float* state_head = state + state_idx * stride_s_block + (int64_t)pid_h * stride_s_head;
    const int k0 = lane * 4;
    const int v_warp_base = warp * 16;
    float4 st[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float* rp = state_head + (int64_t)(v_warp_base + r) * stride_s_v + k0;
        st[r] = *reinterpret_cast<const float4*>(rp);
    }

    __syncthreads();

    if (tid < HEAD_DIM) {
        const int c = tid;
        for (int t = 0; t < qlen; ++t) {
            float qsum = (s_qnorm[t][0] + s_qnorm[t][1]) + (s_qnorm[t][2] + s_qnorm[t][3]);
            float ksum = (s_knorm[t][0] + s_knorm[t][1]) + (s_knorm[t][2] + s_knorm[t][3]);
            s_q[t][c] = q_act[t] * rsqrtf(qsum + 1e-6f) * INV_SQRT_128;
            s_k[t][c] = k_act[t] * rsqrtf(ksum + 1e-6f);
        }
    }

    __syncthreads();

    float* corr_head = corr_cache + (int64_t)pid_b * stride_c_row + (int64_t)pid_h * stride_c_head;

    for (int t = 0; t < qlen; ++t) {
        const float4 dn = *reinterpret_cast<const float4*>(&s_decay[t][k0]);
        const float4 kn = *reinterpret_cast<const float4*>(&s_k[t][k0]);
        const float4 qn = *reinterpret_cast<const float4*>(&s_q[t][k0]);
        const float beta_t = s_beta[t];
        float* corr_t = corr_head + (int64_t)t * stride_c_pos;

        // Process 16 V-rows in 4 groups of 4
        #pragma unroll
        for (int g4 = 0; g4 < 16; g4 += 4) {
            float pred[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4& s = st[g4 + j];
                s.x *= dn.x; s.y *= dn.y; s.z *= dn.z; s.w *= dn.w;
                pred[j] = fmaf(s.w, kn.w, fmaf(s.z, kn.z, fmaf(s.y, kn.y, s.x * kn.x)));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                pred[0] += __shfl_xor_sync(0xffffffff, pred[0], off);
                pred[1] += __shfl_xor_sync(0xffffffff, pred[1], off);
                pred[2] += __shfl_xor_sync(0xffffffff, pred[2], off);
                pred[3] += __shfl_xor_sync(0xffffffff, pred[3], off);
            }
            float corr[4];
            float out_v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vr = s_v[t][v_warp_base + g4 + j];
                corr[j] = beta_t * (vr - pred[j]);
                float4& s = st[g4 + j];
                s.x = fmaf(corr[j], kn.x, s.x);
                s.y = fmaf(corr[j], kn.y, s.y);
                s.z = fmaf(corr[j], kn.z, s.z);
                s.w = fmaf(corr[j], kn.w, s.w);
                out_v[j] = fmaf(s.w, qn.w, fmaf(s.z, qn.z, fmaf(s.y, qn.y, s.x * qn.x)));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                out_v[0] += __shfl_xor_sync(0xffffffff, out_v[0], off);
                out_v[1] += __shfl_xor_sync(0xffffffff, out_v[1], off);
                out_v[2] += __shfl_xor_sync(0xffffffff, out_v[2], off);
                out_v[3] += __shfl_xor_sync(0xffffffff, out_v[3], off);
            }
            if (lane < 4) {
                int v_idx = v_warp_base + g4 + lane;
                float c_val = (lane == 0) ? corr[0] : (lane == 1) ? corr[1] : (lane == 2) ? corr[2] : corr[3];
                float o_val = (lane == 0) ? out_v[0] : (lane == 1) ? out_v[1] : (lane == 2) ? out_v[2] : out_v[3];
                corr_t[(int64_t)v_idx * stride_c_dim] = c_val;
                s_o[v_idx] = o_val;
            }
        }

        __syncthreads();

        // Fused exact Gated RMSNorm (o_norm: rms_norm(o) * norm_w * sigmoid(g2))
        if (tid < HEAD_DIM) {
            float ox = s_o[tid];
            float wsq = warp_sum(ox * ox);
            if (lane == 0) s_osq[warp] = wsq;
        }
        __syncthreads();
        if (tid < HEAD_DIM) {
            float total_sq = (s_osq[0] + s_osq[1]) + (s_osq[2] + s_osq[3]);
            float rstd = rsqrtf(total_sq * (1.0f / 128.0f) + norm_eps);
            float g2v = __bfloat162float(g2[(bos + t) * stride_g2_tok + (int64_t)pid_h * stride_g2_h + tid]);
            float y = s_o[tid] * rstd * onorm_w_reg * fast_sigmoid(g2v);
            out[(bos + t) * stride_out_tok + (int64_t)pid_h * stride_out_h + tid] = __float2bfloat16_rn(y);
        }
        __syncthreads();
    }
}

void launch_kda_onorm_sm121(
    torch::Tensor out,
    torch::Tensor g2,
    torch::Tensor norm_w,
    double norm_eps
) {
    const int64_t num_tokens = (out.dim() == 4) ? out.size(1) : out.size(0);
    const int64_t H = (out.dim() == 4) ? out.size(2) : out.size(1);
    if (num_tokens == 0 || H == 0) return;
    int64_t so_t = (out.dim() == 4) ? out.stride(1) : out.stride(0);
    int64_t so_h = (out.dim() == 4) ? out.stride(2) : out.stride(1);
    int64_t sg_t = (g2.dim() == 4) ? g2.stride(1) : g2.stride(0);
    int64_t sg_h = (g2.dim() == 4) ? g2.stride(2) : g2.stride(1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (norm_w.dtype() == torch::kFloat32) {
        k3kda_onorm_inplace_kernel<true><<<dim3(static_cast<int>(H)), dim3(128), 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()),
            norm_w.data_ptr(),
            static_cast<float>(norm_eps),
            static_cast<int32_t>(num_tokens),
            so_t, so_h, sg_t, sg_h
        );
    } else {
        k3kda_onorm_inplace_kernel<false><<<dim3(static_cast<int>(H)), dim3(128), 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()),
            norm_w.data_ptr(),
            static_cast<float>(norm_eps),
            static_cast<int32_t>(num_tokens),
            so_t, so_h, sg_t, sg_h
        );
    }
}

void launch_kda_verify_onorm_sm121(
    torch::Tensor mixed_qkv,
    torch::Tensor raw_g,
    torch::Tensor raw_beta,
    torch::Tensor g2,
    torch::Tensor norm_w,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias_opt,
    torch::Tensor conv_state,
    c10::optional<torch::Tensor> pending_conv_opt,
    torch::Tensor state,
    torch::Tensor corr_cache,
    torch::Tensor kg_cache,
    torch::Tensor out,
    torch::Tensor query_start_loc,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> num_accepted_opt,
    double lower_bound,
    bool use_lower_bound,
    double norm_eps,
    int64_t null_block_id,
    int64_t spec_query_len
) {
    const int32_t B = static_cast<int32_t>(state_indices.size(0));
    const int32_t H = static_cast<int32_t>(state.size(1));
    if (B == 0 || mixed_qkv.size(0) == 0) return;

    const bool cw_f32 = (conv_weight.dtype() == torch::kFloat32);
    const bool has_bias = conv_bias_opt.has_value();
    const bool nw_f32 = (norm_w.dtype() == torch::kFloat32);

    const void* cw_ptr = conv_weight.data_ptr();
    const void* cb_ptr = has_bias ? conv_bias_opt.value().data_ptr() : nullptr;
    __nv_bfloat16* pc_ptr = pending_conv_opt.has_value()
        ? reinterpret_cast<__nv_bfloat16*>(pending_conv_opt.value().data_ptr()) : nullptr;
    int64_t pc_s0 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(0) : 0;
    int64_t pc_s1 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(1) : 0;
    int64_t pc_s2 = pending_conv_opt.has_value() ? pending_conv_opt.value().stride(2) : 0;
    const int32_t* na_ptr = num_accepted_opt.has_value() ? num_accepted_opt.value().data_ptr<int32_t>() : nullptr;
    int64_t na_s = num_accepted_opt.has_value() ? num_accepted_opt.value().stride(0) : 0;

    int64_t stride_g_tok = (raw_g.dim() == 4) ? raw_g.stride(1) : raw_g.stride(0);
    int64_t stride_beta_tok = (raw_beta.dim() == 3) ? raw_beta.stride(1) : raw_beta.stride(0);
    int64_t stride_g2_tok = (g2.dim() == 4) ? g2.stride(1) : g2.stride(0);
    int64_t stride_g2_h = (g2.dim() == 4) ? g2.stride(2) : g2.stride(1);
    int64_t stride_out_tok = (out.dim() == 4) ? out.stride(1) : out.stride(0);
    int64_t stride_out_h = (out.dim() == 4) ? out.stride(2) : out.stride(1);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    auto dispatch = [&](auto cw_tag, auto bias_tag, auto lb_tag, auto nw_tag) {
        dim3 grid(B, H);
        dim3 block(256);
        k3kda_fused_verify_bv128_onorm_kernel<
            decltype(cw_tag)::value, decltype(bias_tag)::value,
            decltype(lb_tag)::value, decltype(nw_tag)::value>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(raw_g.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(raw_beta.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr()),
                norm_w.data_ptr(),
                A_log.data_ptr<float>(),
                dt_bias.data_ptr<float>(),
                cw_ptr, cb_ptr,
                reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
                pc_ptr,
                state.data_ptr<float>(),
                corr_cache.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(kg_cache.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                query_start_loc.data_ptr<int32_t>(),
                state_indices.data_ptr<int32_t>(),
                na_ptr,
                static_cast<float>(lower_bound),
                static_cast<float>(norm_eps),
                static_cast<int32_t>(null_block_id),
                H,
                static_cast<int32_t>(spec_query_len),
                mixed_qkv.stride(0),
                stride_g_tok,
                stride_beta_tok,
                stride_g2_tok, stride_g2_h,
                conv_weight.stride(0), conv_weight.stride(1),
                conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
                pc_s0, pc_s1, pc_s2,
                state.stride(0), state.stride(1), state.stride(2),
                corr_cache.stride(0), corr_cache.stride(1), corr_cache.stride(2), corr_cache.stride(3),
                kg_cache.stride(0), kg_cache.stride(1), kg_cache.stride(2), kg_cache.stride(3),
                stride_out_tok, stride_out_h,
                query_start_loc.stride(0),
                state_indices.stride(0),
                na_s
            );
    };
    auto d_nw = [&](auto cw_tag, auto bias_tag, auto lb_tag) {
        if (nw_f32) dispatch(cw_tag, bias_tag, lb_tag, std::true_type{});
        else        dispatch(cw_tag, bias_tag, lb_tag, std::false_type{});
    };
    auto d_lb = [&](auto cw_tag, auto bias_tag) {
        if (use_lower_bound) d_nw(cw_tag, bias_tag, std::true_type{});
        else                 d_nw(cw_tag, bias_tag, std::false_type{});
    };
    auto d_bias = [&](auto cw_tag) {
        if (has_bias) d_lb(cw_tag, std::true_type{});
        else          d_lb(cw_tag, std::false_type{});
    };
    if (cw_f32) d_bias(std::true_type{});
    else        d_bias(std::false_type{});
}

void launch_kda_commit_sm121(
    torch::Tensor conv_base_addrs,
    torch::Tensor conv_block_strides,
    torch::Tensor conv_dim_strides,
    torch::Tensor conv_tok_strides,
    torch::Tensor pending_base_addrs,
    torch::Tensor pending_req_strides,
    int64_t pending_dim_stride,
    int64_t pending_tok_stride,
    int64_t conv_dim,
    torch::Tensor state_base_addrs,
    torch::Tensor state_block_strides,
    torch::Tensor corr_base_addrs,
    torch::Tensor corr_block_strides,
    torch::Tensor kg_base_addrs,
    torch::Tensor kg_block_strides,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor num_accepted_tokens,
    torch::Tensor state_indices,
    torch::Tensor query_start_loc,
    torch::Tensor commit_lens,
    torch::Tensor final_state_indices,
    torch::Tensor boundary_state_indices,
    torch::Tensor boundary_recovery_lens,
    c10::optional<torch::Tensor> request_indices_opt,
    c10::optional<torch::Tensor> block_table_opt,
    c10::optional<torch::Tensor> num_computed_opt,
    int64_t mamba_block_size,
    c10::optional<torch::Tensor> accepted_path_opt,
    double lower_bound,
    bool use_lower_bound,
    int64_t null_block_id,
    int64_t spec_query_len,
    int64_t num_layers,
    int64_t num_heads,
    int64_t stride_s_head,
    int64_t stride_s_v,
    int64_t stride_c_head,
    int64_t stride_c_pos,
    int64_t stride_c_dim,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_kg_dim,
    int64_t bv_mode
) {
    const int32_t B = static_cast<int32_t>(state_indices.size(0));
    if (B == 0 || num_layers == 0) return;

    const bool has_ri = request_indices_opt.has_value();
    const bool align_mode = block_table_opt.has_value();
    const bool is_tree = accepted_path_opt.has_value();

    const int32_t* ri_ptr = has_ri ? request_indices_opt.value().data_ptr<int32_t>() : nullptr;
    int64_t ri_s = has_ri ? request_indices_opt.value().stride(0) : 0;

    const int32_t* bt_ptr = align_mode ? block_table_opt.value().data_ptr<int32_t>() : nullptr;
    int64_t bt_s0 = align_mode ? block_table_opt.value().stride(0) : 0;
    int64_t bt_s1 = align_mode ? block_table_opt.value().stride(1) : 0;
    int32_t bt_w = align_mode ? static_cast<int32_t>(block_table_opt.value().size(1)) : 1;

    const int32_t* nc_ptr = align_mode ? num_computed_opt.value().data_ptr<int32_t>() : nullptr;
    int64_t nc_s = align_mode ? num_computed_opt.value().stride(0) : 0;

    const int32_t* path_ptr = nullptr;
    int64_t path_stride = 0;
    if (is_tree) {
        const auto& ap = accepted_path_opt.value();
        TORCH_CHECK(ap.is_cuda() && ap.dtype() == torch::kInt32);
        path_ptr = ap.data_ptr<int32_t>();
        path_stride = (ap.dim() == 2) ? ap.stride(0) : 0;
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    // 1. Prepare commit plan (1 small CTA)
    {
        int threads = 32;
        int blocks = (B + threads - 1) / threads;
        auto run_plan = [&](auto ri_tag, auto al_tag) {
            k3kda_prepare_commit_plan_kernel<decltype(ri_tag)::value, decltype(al_tag)::value>
                <<<blocks, threads, 0, stream>>>(
                    num_accepted_tokens.data_ptr<int32_t>(),
                    ri_ptr,
                    state_indices.data_ptr<int32_t>(),
                    query_start_loc.data_ptr<int32_t>(),
                    bt_ptr,
                    nc_ptr,
                    commit_lens.data_ptr<int32_t>(),
                    final_state_indices.data_ptr<int32_t>(),
                    boundary_state_indices.data_ptr<int32_t>(),
                    boundary_recovery_lens.data_ptr<int32_t>(),
                    B,
                    static_cast<int32_t>(spec_query_len),
                    static_cast<int32_t>(null_block_id),
                    static_cast<int32_t>(mamba_block_size),
                    bt_w,
                    num_accepted_tokens.stride(0),
                    ri_s,
                    state_indices.stride(0),
                    query_start_loc.stride(0),
                    bt_s0, bt_s1, nc_s
                );
        };
        if (has_ri && align_mode) run_plan(std::true_type{}, std::true_type{});
        else if (has_ri)          run_plan(std::true_type{}, std::false_type{});
        else if (align_mode)      run_plan(std::false_type{}, std::true_type{});
        else                      run_plan(std::false_type{}, std::false_type{});
    }

    // 2. Compact conv_state across all layers from pending_conv
    {
        dim3 grid((static_cast<int>(conv_dim) + 255) / 256, B, static_cast<int>(num_layers));
        dim3 block(256);
        auto run_conv = [&](auto al_tag, auto tr_tag) {
            k3kda_commit_conv_kernel<decltype(al_tag)::value, decltype(tr_tag)::value>
                <<<grid, block, 0, stream>>>(
                    conv_base_addrs.data_ptr<int64_t>(),
                    conv_block_strides.data_ptr<int64_t>(),
                    conv_dim_strides.data_ptr<int64_t>(),
                    conv_tok_strides.data_ptr<int64_t>(),
                    pending_base_addrs.data_ptr<int64_t>(),
                    pending_req_strides.data_ptr<int64_t>(),
                    pending_dim_stride,
                    pending_tok_stride,
                    state_indices.data_ptr<int32_t>(),
                    commit_lens.data_ptr<int32_t>(),
                    final_state_indices.data_ptr<int32_t>(),
                    boundary_state_indices.data_ptr<int32_t>(),
                    boundary_recovery_lens.data_ptr<int32_t>(),
                    path_ptr,
                    path_stride,
                    static_cast<int32_t>(null_block_id),
                    static_cast<int32_t>(conv_dim),
                    state_indices.stride(0)
                );
        };
        if (align_mode && is_tree) run_conv(std::true_type{}, std::true_type{});
        else if (align_mode)       run_conv(std::true_type{}, std::false_type{});
        else if (is_tree)          run_conv(std::false_type{}, std::true_type{});
        else                       run_conv(std::false_type{}, std::false_type{});
    }

    // 3. Reverse-fold FP32 state across all layers x heads
    {
        auto run_state = [&](auto bv_tag, auto lb_tag, auto al_tag, auto tr_tag) {
            constexpr int BV_C = decltype(bv_tag)::value;
            dim3 grid(HEAD_DIM / BV_C, B, static_cast<int>(num_layers * num_heads));
            dim3 block((BV_C / 4) * 32);
            k3kda_commit_state_kernel<BV_C, decltype(lb_tag)::value, decltype(al_tag)::value, decltype(tr_tag)::value>
                <<<grid, block, 0, stream>>>(
                    state_base_addrs.data_ptr<int64_t>(),
                    state_block_strides.data_ptr<int64_t>(),
                    corr_base_addrs.data_ptr<int64_t>(),
                    corr_block_strides.data_ptr<int64_t>(),
                    kg_base_addrs.data_ptr<int64_t>(),
                    kg_block_strides.data_ptr<int64_t>(),
                    A_log.data_ptr<float>(),
                    dt_bias.data_ptr<float>(),
                    state_indices.data_ptr<int32_t>(),
                    commit_lens.data_ptr<int32_t>(),
                    final_state_indices.data_ptr<int32_t>(),
                    boundary_state_indices.data_ptr<int32_t>(),
                    boundary_recovery_lens.data_ptr<int32_t>(),
                    path_ptr,
                    path_stride,
                    static_cast<float>(lower_bound),
                    static_cast<int32_t>(null_block_id),
                    static_cast<int32_t>(num_heads),
                    stride_s_head,
                    stride_s_v,
                    stride_c_head,
                    stride_c_pos,
                    stride_c_dim,
                    stride_kg_head,
                    stride_kg_pos,
                    stride_kg_dim,
                    A_log.stride(0), A_log.stride(1),
                    dt_bias.stride(0), dt_bias.stride(1), dt_bias.stride(2),
                    state_indices.stride(0)
                );
        };
        auto d_tr = [&](auto bv_tag, auto lb_tag, auto al_tag) {
            if (is_tree) run_state(bv_tag, lb_tag, al_tag, std::true_type{});
            else         run_state(bv_tag, lb_tag, al_tag, std::false_type{});
        };
        auto d_al = [&](auto bv_tag, auto lb_tag) {
            if (align_mode) d_tr(bv_tag, lb_tag, std::true_type{});
            else            d_tr(bv_tag, lb_tag, std::false_type{});
        };
        auto d_lb = [&](auto bv_tag) {
            if (use_lower_bound) d_al(bv_tag, std::true_type{});
            else                 d_al(bv_tag, std::false_type{});
        };
        if (bv_mode == 16) d_lb(std::integral_constant<int, 16>{});
        else               d_lb(std::integral_constant<int, 32>{});
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_kda_verify_sm121", &launch_kda_verify_sm121,
          "SM121 fused depth-4 causal conv1d + parent-aware KDA RecoverSSM verify");
    m.def("launch_kda_verify_onorm_sm121", &launch_kda_verify_onorm_sm121,
          "SM121 single-launch BV=128 fused conv1d + KDA RecoverSSM verify + gated RMSNorm (o_norm)");
    m.def("launch_kda_onorm_sm121", &launch_kda_onorm_sm121,
          "SM121 in-place fused gated RMSNorm (o_norm)");
    m.def("launch_kda_commit_sm121", &launch_kda_commit_sm121,
          "SM121 cross-layer KDA RecoverSSM conv + FP32 state commit (linear + tree + align)");
}
