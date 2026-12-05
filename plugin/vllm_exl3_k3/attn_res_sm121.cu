// SPDX-License-Identifier: Apache-2.0
// SM_121 (GB10) Kimi-K3 Block AttnRes Kernel (M = 1..16, H = 7168, nb = 0..8).
//
// Two complementary paths, both 100% bit-exact deterministic across repeated CUDA graph replays
// and enabled with SM_90+/SM_121 Programmatic Dependent Launch (PDL / griddepcontrol):
//  - C_SPLIT = 1 (default): Single-CTA 448-thread (14-warp) 100%-coalesced 16B uint4 kernel,
//    compile-time specialized for NB = 0..8 with zero register spills (<=6 blocks in registers,
//    overflow blocks 6..7 in alignas(16) shared memory), only 1 block sync for all <=9 sources,
//    zero global sync/atomics.
//  - C_SPLIT = 7 / 14 (multi-CTA): Spreads H = 7168 across C CTAs per row on GB10's 48 SMs,
//    16B/8B vectorized loads, batched 1-sync source loading into alignas(16) smem, coalesced
//    deterministic warp-reduce of per-CTA partials, ring-indexed RowSyncSlots
//    (&slots[slot_id * max_M + row]), and post-reset __threadfence().

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace {

static constexpr int H_DIM = 7168;
static constexpr int MAX_SRC = 9;       // num_blocks <= 8 -> at most 9 sources (8 blocks + prefix)
static constexpr int MAX_C_SPLIT = 16;  // supports C_SPLIT in {1, 7, 14}
static constexpr int RING_SLOTS = 256;  // > 187 calls/step -> each slot cleanly isolated per call
static constexpr int MAX_M_CAP = 16;

struct alignas(128) RowSyncSlot {
    float partial_sq[MAX_SRC][MAX_C_SPLIT];
    float partial_dot[MAX_SRC][MAX_C_SPLIT];
    float partial_out_sq[MAX_C_SPLIT];
    int arrived1;
    int arrived2;
    int finished;
};

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void st_cg_f32(float* ptr, float val) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_cg_i32(int* ptr, int val) {
    asm volatile("st.global.cg.b32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int atom_rel_gpu_add_i32(int* ptr, int val) {
    int old;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ int ld_acq_gpu_i32(const int* ptr) {
    int v;
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_128(float v, float* smem_w) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float out = (lane < 4) ? smem_w[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem_w[0] = out;
    }
    __syncthreads();
    return smem_w[0];
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float out[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    return u;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* ptr, float out[8]) {
    unpack_bf16x8(*reinterpret_cast<const uint4*>(ptr), out);
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const float in[8]) {
    *reinterpret_cast<uint4*>(ptr) = pack_bf16x8(in);
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* ptr, float out[4]) {
    uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, const float in[4]) {
    uint2 u;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
    b2[0] = __floats2bfloat162_rn(in[0], in[1]);
    b2[1] = __floats2bfloat162_rn(in[2], in[3]);
    *reinterpret_cast<uint2*>(ptr) = u;
}

// Single-CTA 14-warp (448-thread) 100%-coalesced 16B kernel, compile-time NB=0..8, 0 spills!
// Each warp covers 512 contiguous bf16 (2 passes of 32 lanes x 8 bf16 = 512B/pass, 4 cache lines).
template <int NB>
__global__ void __launch_bounds__(448) attn_res_sm121_c1_kernel(
    __nv_bfloat16* __restrict__ prefix,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ qk_w,
    const __nv_bfloat16* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ output,
    int64_t spm, int64_t sdm, int64_t sbm, int64_t sbr, int64_t som,
    int w_idx, float eps, float oeps, int has_d, int wr, int has_o
) {
    static constexpr int NW = 14;
    static constexpr int NTH = NW * 32;  // 448
    static constexpr int NV4 = 2;        // 16 bf16/thread -> 448 * 16 = 7168 exact
    static constexpr int NUM_SRC = NB + 1;
    static constexpr int REG_B = (NB <= 6) ? NB : 6;
    static constexpr int EXTRA_SLOTS = (NB > 6) ? ((NB - 6) * NTH * NV4) : 1;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int warp_base = wid * (NV4 * 256);

    __shared__ float s_sq[NUM_SRC][NW];
    __shared__ float s_dot[NUM_SRC][NW];
    __shared__ float s_w[NUM_SRC];
    __shared__ float s_ored[NW];
    __shared__ alignas(16) uint4 s_extra[EXTRA_SLOTS];

    pdl_wait();

    uint4 p_u[NV4];
    __nv_bfloat16* p_row = prefix + row * spm;
    #pragma unroll
    for (int v = 0; v < NV4; ++v) {
        int col = warp_base + v * 256 + lane * 8;
        p_u[v] = *reinterpret_cast<const uint4*>(p_row + col);
    }

    if (has_d) {
        const __nv_bfloat16* d_row = delta + row * sdm;
        #pragma unroll
        for (int v = 0; v < NV4; ++v) {
            int col = warp_base + v * 256 + lane * 8;
            float fp[8], fd[8];
            unpack_bf16x8(p_u[v], fp);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(d_row + col), fd);
            #pragma unroll
            for (int k = 0; k < 8; ++k) fp[k] += fd[k];
            p_u[v] = pack_bf16x8(fp);
            *reinterpret_cast<uint4*>(p_row + col) = p_u[v];
        }
    }
    if (wr) {
        __nv_bfloat16* b_row = blocks + row * sbm + w_idx * sbr;
        #pragma unroll
        for (int v = 0; v < NV4; ++v) {
            int col = warp_base + v * 256 + lane * 8;
            *reinterpret_cast<uint4*>(b_row + col) = p_u[v];
        }
    }

    float mixed[NV4 * 8];
    if constexpr (NB == 0) {
        #pragma unroll
        for (int v = 0; v < NV4; ++v) unpack_bf16x8(p_u[v], mixed + v * 8);
    } else {
        float qk[NV4 * 8];
        #pragma unroll
        for (int v = 0; v < NV4; ++v) {
            int col = warp_base + v * 256 + lane * 8;
            float fn[8], fq[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(norm_w + col), fn);
            unpack_bf16x8(*reinterpret_cast<const uint4*>(qk_w + col), fq);
            #pragma unroll
            for (int k = 0; k < 8; ++k) qk[v * 8 + k] = fn[k] * fq[k];
        }

        // Load first <=6 blocks into registers; blocks 6..7 into alignas(16) smem (0 register spills!)
        uint4 b_u[REG_B > 0 ? REG_B : 1][NV4];
        const __nv_bfloat16* b_row = blocks + row * sbm;
        #pragma unroll
        for (int s = 0; s < REG_B; ++s) {
            const __nv_bfloat16* sp = b_row + s * sbr;
            #pragma unroll
            for (int v = 0; v < NV4; ++v) {
                int col = warp_base + v * 256 + lane * 8;
                b_u[s][v] = *reinterpret_cast<const uint4*>(sp + col);
            }
        }
        if constexpr (NB > 6) {
            #pragma unroll
            for (int s = 6; s < NB; ++s) {
                const __nv_bfloat16* sp = b_row + s * sbr;
                float sq = 0.0f, dot = 0.0f;
                #pragma unroll
                for (int v = 0; v < NV4; ++v) {
                    int col = warp_base + v * 256 + lane * 8;
                    uint4 u = *reinterpret_cast<const uint4*>(sp + col);
                    s_extra[(s - 6) * (NTH * NV4) + tid * NV4 + v] = u;
                    float fv[8];
                    unpack_bf16x8(u, fv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        sq += fv[k] * fv[k];
                        dot += fv[k] * qk[v * 8 + k];
                    }
                }
                sq = warp_reduce_sum(sq);
                dot = warp_reduce_sum(dot);
                if (lane == 0) { s_sq[s][wid] = sq; s_dot[s][wid] = dot; }
            }
        }

        #pragma unroll
        for (int s = 0; s < REG_B; ++s) {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int v = 0; v < NV4; ++v) {
                float fv[8];
                unpack_bf16x8(b_u[s][v], fv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sq += fv[k] * fv[k];
                    dot += fv[k] * qk[v * 8 + k];
                }
            }
            sq = warp_reduce_sum(sq);
            dot = warp_reduce_sum(dot);
            if (lane == 0) { s_sq[s][wid] = sq; s_dot[s][wid] = dot; }
        }
        {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int v = 0; v < NV4; ++v) {
                float fv[8];
                unpack_bf16x8(p_u[v], fv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sq += fv[k] * fv[k];
                    dot += fv[k] * qk[v * 8 + k];
                }
            }
            sq = warp_reduce_sum(sq);
            dot = warp_reduce_sum(dot);
            if (lane == 0) { s_sq[NB][wid] = sq; s_dot[NB][wid] = dot; }
        }

        __syncthreads();  // ONE single block sync for ALL <= 9 sources!

        // Parallel cross-warp reduction: warps 0..NUM_SRC-1 reduce one source each simultaneously
        if (wid < NUM_SRC) {
            float xsq = (lane < NW) ? s_sq[wid][lane] : 0.0f;
            float xdt = (lane < NW) ? s_dot[wid][lane] : 0.0f;
            xsq = warp_reduce_sum(xsq);
            xdt = warp_reduce_sum(xdt);
            if (lane == 0) s_w[wid] = xdt * rsqrtf(xsq * (1.0f / H_DIM) + eps);
        }
        __syncthreads();

        float wl[NUM_SRC];
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < NUM_SRC; ++i) {
            wl[i] = s_w[i];
            if (wl[i] > mx) mx = wl[i];
        }
        float denom = 0.0f;
        #pragma unroll
        for (int i = 0; i < NUM_SRC; ++i) {
            wl[i] = expf(wl[i] - mx);
            denom += wl[i];
        }
        float inv_d = 1.0f / denom;
        #pragma unroll
        for (int i = 0; i < NUM_SRC; ++i) wl[i] *= inv_d;

        #pragma unroll
        for (int v = 0; v < NV4; ++v) {
            float fp[8];
            unpack_bf16x8(p_u[v], fp);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mixed[v * 8 + k] = wl[NB] * fp[k];
        }
        #pragma unroll
        for (int s = 0; s < REG_B; ++s) {
            float w = wl[s];
            #pragma unroll
            for (int v = 0; v < NV4; ++v) {
                float fv[8];
                unpack_bf16x8(b_u[s][v], fv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) mixed[v * 8 + k] += w * fv[k];
            }
        }
        if constexpr (NB > 6) {
            #pragma unroll
            for (int s = 6; s < NB; ++s) {
                float w = wl[s];
                #pragma unroll
                for (int v = 0; v < NV4; ++v) {
                    float fv[8];
                    unpack_bf16x8(s_extra[(s - 6) * (NTH * NV4) + tid * NV4 + v], fv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) mixed[v * 8 + k] += w * fv[k];
                }
            }
        }
    }

    pdl_launch_dependents();

    if (has_o) {
        float msq = 0.0f;
        #pragma unroll
        for (int k = 0; k < NV4 * 8; ++k) msq += mixed[k] * mixed[k];
        msq = warp_reduce_sum(msq);
        if (lane == 0) s_ored[wid] = msq;
        __syncthreads();
        if (wid == 0) {
            float x = (lane < NW) ? s_ored[lane] : 0.0f;
            x = warp_reduce_sum(x);
            if (lane == 0) s_ored[0] = rsqrtf(x * (1.0f / H_DIM) + oeps);
        }
        __syncthreads();
        float rstd = s_ored[0];
        #pragma unroll
        for (int v = 0; v < NV4; ++v) {
            int col = warp_base + v * 256 + lane * 8;
            float ow[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(out_norm_w + col), ow);
            #pragma unroll
            for (int k = 0; k < 8; ++k) mixed[v * 8 + k] *= rstd * ow[k];
        }
    }

    __nv_bfloat16* o_row = output + row * som;
    #pragma unroll
    for (int v = 0; v < NV4; ++v) {
        int col = warp_base + v * 256 + lane * 8;
        *reinterpret_cast<uint4*>(o_row + col) = pack_bf16x8(mixed + v * 8);
    }
}

// Multi-CTA kernel: C_SPLIT = 7 (COLS=1024, VEC=8, uint4) or C_SPLIT = 14 (COLS=512, VEC=4, uint2)
// Ring-indexed RowSyncSlots (&slots[slot_id * max_M + row]), coalesced warp-reduce, post-reset __threadfence()!
template <int C_SPLIT>
__global__ void __launch_bounds__(128) attn_res_sm121_kernel(
    __nv_bfloat16* __restrict__ prefix,
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ blocks,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ qk_w,
    const __nv_bfloat16* __restrict__ out_norm_w,
    __nv_bfloat16* __restrict__ output,
    RowSyncSlot* __restrict__ slots,     // [RING_SLOTS * max_M] pre-zeroed once; self-clearing!
    int64_t stride_pm, int64_t stride_dm, int64_t stride_bm, int64_t stride_br, int64_t stride_om,
    int num_blocks, int block_write_idx,
    float eps, float out_eps,
    int has_delta, int write_block, int apply_out_norm, int pre_fused_qk, int slot_id, int max_M
) {
    static constexpr int COLS = H_DIM / C_SPLIT;  // 512 (C=14) or 1024 (C=7)
    static constexpr int VEC = COLS / 128;        // 4 (C=14) or 8 (C=7)

    const int cid = blockIdx.x;   // 0 .. C_SPLIT-1
    const int row = blockIdx.y;   // 0 .. M-1
    const int tid = threadIdx.x;  // 0 .. 127
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int col0 = cid * COLS + tid * VEC;

    __shared__ float s_wsq[MAX_SRC][4];
    __shared__ float s_wdot[MAX_SRC][4];
    __shared__ float s_red0[4];
    __shared__ float s_w[MAX_SRC];
    __shared__ alignas(16) __nv_bfloat16 s_vals[MAX_SRC][COLS];

    // Ring-indexed self-resetting slot per (slot_id, row)
    RowSyncSlot* slot = &slots[static_cast<int64_t>(slot_id) * max_M + row];

    pdl_wait();

    float p_val[VEC];
    __nv_bfloat16* p_ptr = prefix + row * stride_pm + col0;
    if constexpr (VEC == 8) load_bf16x8(p_ptr, p_val);
    else load_bf16x4(p_ptr, p_val);

    if (has_delta) {
        float d_val[VEC];
        const __nv_bfloat16* d_ptr = delta + row * stride_dm + col0;
        if constexpr (VEC == 8) load_bf16x8(d_ptr, d_val);
        else load_bf16x4(d_ptr, d_val);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) p_val[k] += d_val[k];
        if constexpr (VEC == 8) {
            uint4 rp = pack_bf16x8(p_val);
            *reinterpret_cast<uint4*>(p_ptr) = rp;
            unpack_bf16x8(rp, p_val);
        } else {
            uint2 u;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                b2[i] = __floats2bfloat162_rn(p_val[2 * i], p_val[2 * i + 1]);
                float2 rf = __bfloat1622float2(b2[i]);
                p_val[2 * i] = rf.x; p_val[2 * i + 1] = rf.y;
            }
            *reinterpret_cast<uint2*>(p_ptr) = u;
        }
    }
    if (write_block) {
        __nv_bfloat16* b_ptr = blocks + row * stride_bm + block_write_idx * stride_br + col0;
        if constexpr (VEC == 8) store_bf16x8(b_ptr, p_val);
        else store_bf16x4(b_ptr, p_val);
    }

    float mixed[VEC];
    if (num_blocks == 0) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) mixed[k] = p_val[k];
    } else {
        float qk_eff[VEC];
        if (pre_fused_qk) {
            if constexpr (VEC == 8) load_bf16x8(qk_w + col0, qk_eff);
            else load_bf16x4(qk_w + col0, qk_eff);
        } else {
            float nw[VEC], qw[VEC];
            if constexpr (VEC == 8) {
                load_bf16x8(norm_w + col0, nw);
                load_bf16x8(qk_w + col0, qw);
            } else {
                load_bf16x4(norm_w + col0, nw);
                load_bf16x4(qk_w + col0, qw);
            }
            #pragma unroll
            for (int k = 0; k < VEC; ++k) qk_eff[k] = nw[k] * qw[k];
        }

        const int num_src = num_blocks + 1;
        for (int s_idx = 0; s_idx < num_blocks; ++s_idx) {
            const __nv_bfloat16* src_p = blocks + row * stride_bm + s_idx * stride_br + col0;
            float fv[VEC];
            if constexpr (VEC == 8) {
                uint4 u = *reinterpret_cast<const uint4*>(src_p);
                *reinterpret_cast<uint4*>(&s_vals[s_idx][tid * VEC]) = u;
                unpack_bf16x8(u, fv);
            } else {
                uint2 u = *reinterpret_cast<const uint2*>(src_p);
                *reinterpret_cast<uint2*>(&s_vals[s_idx][tid * VEC]) = u;
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                float2 f0 = __bfloat1622float2(b2[0]);
                float2 f1 = __bfloat1622float2(b2[1]);
                fv[0] = f0.x; fv[1] = f0.y; fv[2] = f1.x; fv[3] = f1.y;
            }
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                sq += fv[k] * fv[k];
                dot += fv[k] * qk_eff[k];
            }
            sq = warp_reduce_sum(sq);
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_wsq[s_idx][wid] = sq;
                s_wdot[s_idx][wid] = dot;
            }
        }
        {
            float sq = 0.0f, dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < VEC; ++k) {
                sq += p_val[k] * p_val[k];
                dot += p_val[k] * qk_eff[k];
            }
            if constexpr (VEC == 8) store_bf16x8(&s_vals[num_blocks][tid * VEC], p_val);
            else store_bf16x4(&s_vals[num_blocks][tid * VEC], p_val);
            sq = warp_reduce_sum(sq);
            dot = warp_reduce_sum(dot);
            if (lane == 0) {
                s_wsq[num_blocks][wid] = sq;
                s_wdot[num_blocks][wid] = dot;
            }
        }

        __syncthreads();

        if (tid < num_src) {
            float b_sq = s_wsq[tid][0] + s_wsq[tid][1] + s_wsq[tid][2] + s_wsq[tid][3];
            float b_dot = s_wdot[tid][0] + s_wdot[tid][1] + s_wdot[tid][2] + s_wdot[tid][3];
            st_cg_f32(&slot->partial_sq[tid][cid], b_sq);
            st_cg_f32(&slot->partial_dot[tid][cid], b_dot);
        }
        __syncthreads();

        if (tid == 0) {
            atom_rel_gpu_add_i32(&slot->arrived1, 1);
            while (ld_acq_gpu_i32(&slot->arrived1) < C_SPLIT) {}
        }
        __syncthreads();

        if (wid == 0) {
            float logits[MAX_SRC];
            float mx = -INFINITY;
            for (int i = 0; i < num_src; ++i) {
                float sq_c = (lane < C_SPLIT) ? ld_cg_f32(&slot->partial_sq[i][lane]) : 0.0f;
                float dot_c = (lane < C_SPLIT) ? ld_cg_f32(&slot->partial_dot[i][lane]) : 0.0f;
                float s_sq = warp_reduce_sum(sq_c);
                float s_dot = warp_reduce_sum(dot_c);
                if (lane == 0) {
                    float rstd = rsqrtf(s_sq * (1.0f / H_DIM) + eps);
                    float lg = s_dot * rstd;
                    logits[i] = lg;
                    if (lg > mx) mx = lg;
                }
            }
            if (lane == 0) {
                float denom = 0.0f;
                for (int i = 0; i < num_src; ++i) {
                    float e = expf(logits[i] - mx);
                    logits[i] = e;
                    denom += e;
                }
                float inv_d = 1.0f / denom;
                for (int i = 0; i < num_src; ++i) s_w[i] = logits[i] * inv_d;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < VEC; ++k) mixed[k] = 0.0f;
        for (int s_idx = 0; s_idx < num_src; ++s_idx) {
            float w = s_w[s_idx];
            float fv[VEC];
            if constexpr (VEC == 8) load_bf16x8(&s_vals[s_idx][tid * VEC], fv);
            else load_bf16x4(&s_vals[s_idx][tid * VEC], fv);
            #pragma unroll
            for (int k = 0; k < VEC; ++k) mixed[k] += w * fv[k];
        }
    }

    pdl_launch_dependents();

    if (apply_out_norm) {
        float msq = 0.0f;
        #pragma unroll
        for (int k = 0; k < VEC; ++k) msq += mixed[k] * mixed[k];
        float b_msq = block_reduce_sum_128(msq, s_red0);
        if (tid == 0) {
            st_cg_f32(&slot->partial_out_sq[cid], b_msq);
            atom_rel_gpu_add_i32(&slot->arrived2, 1);
            while (ld_acq_gpu_i32(&slot->arrived2) < C_SPLIT) {}
        }
        __syncthreads();
        if (wid == 0) {
            float x = (lane < C_SPLIT) ? ld_cg_f32(&slot->partial_out_sq[lane]) : 0.0f;
            x = warp_reduce_sum(x);
            if (lane == 0) s_red0[0] = rsqrtf(x * (1.0f / H_DIM) + out_eps);
        }
        __syncthreads();
        float rstd = s_red0[0];
        float ow[VEC];
        if constexpr (VEC == 8) load_bf16x8(out_norm_w + col0, ow);
        else load_bf16x4(out_norm_w + col0, ow);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) mixed[k] = mixed[k] * rstd * ow[k];
    }

    __nv_bfloat16* out_ptr = output + row * stride_om + col0;
    if constexpr (VEC == 8) store_bf16x8(out_ptr, mixed);
    else store_bf16x4(out_ptr, mixed);

    // Last CTA to finish resets sync counters + __threadfence() before next launch/replay
    if (num_blocks > 0 || apply_out_norm) {
        __syncthreads();
        if (tid == 0) {
            int done = atom_rel_gpu_add_i32(&slot->finished, 1);
            if (done == C_SPLIT - 1) {
                st_cg_i32(&slot->arrived1, 0);
                st_cg_i32(&slot->arrived2, 0);
                st_cg_i32(&slot->finished, 0);
                __threadfence();
            }
        }
    }
}

void launch_attn_res_sm121(
    torch::Tensor prefix,
    c10::optional<torch::Tensor> delta,
    torch::Tensor blocks,
    torch::Tensor norm_w,
    torch::Tensor qk_w,
    c10::optional<torch::Tensor> out_norm_w,
    torch::Tensor output,
    torch::Tensor scratch_bytes,
    int num_blocks, int block_write_idx,
    double eps, double out_eps,
    int pre_fused_qk, int slot_id, int c_split, int max_M
) {
    int M = static_cast<int>(prefix.size(0));
    TORCH_CHECK(M > 0 && M <= max_M, "M out of range for attn_res_sm121: M=", M, " max_M=", max_M);
    TORCH_CHECK(slot_id >= 0 && slot_id < RING_SLOTS, "slot_id out of range: ", slot_id);
    TORCH_CHECK(num_blocks >= 0 && num_blocks <= 8, "num_blocks out of range: ", num_blocks);

    auto* p_ptr = reinterpret_cast<__nv_bfloat16*>(prefix.data_ptr());
    const __nv_bfloat16* d_ptr = delta.has_value() ? reinterpret_cast<const __nv_bfloat16*>(delta->data_ptr()) : nullptr;
    int64_t stride_dm = delta.has_value() ? delta->stride(0) : 0;
    auto* b_ptr = reinterpret_cast<__nv_bfloat16*>(blocks.data_ptr());
    auto* nw_ptr = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
    auto* qw_ptr = reinterpret_cast<const __nv_bfloat16*>(qk_w.data_ptr());
    const __nv_bfloat16* ow_ptr = out_norm_w.has_value() ? reinterpret_cast<const __nv_bfloat16*>(out_norm_w->data_ptr()) : nullptr;
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;

    if (c_split == 1) {
        auto go_nb = [&](auto nb_tag) {
            constexpr int NB = decltype(nb_tag)::value;
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = dim3(M);
            cfg.blockDim = dim3(448);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cfg.attrs = attrs;
            cfg.numAttrs = 1;
            cudaError_t err = cudaLaunchKernelEx(
                &cfg, attn_res_sm121_c1_kernel<NB>,
                p_ptr, d_ptr, b_ptr, nw_ptr, qw_ptr, ow_ptr, o_ptr,
                prefix.stride(0), stride_dm, blocks.stride(0), blocks.stride(1), output.stride(0),
                block_write_idx, static_cast<float>(eps), static_cast<float>(out_eps),
                delta.has_value() ? 1 : 0, block_write_idx >= 0 ? 1 : 0,
                out_norm_w.has_value() ? 1 : 0
            );
            TORCH_CHECK(err == cudaSuccess, "attn_res_sm121_c1_kernel launch failed: ", cudaGetErrorString(err));
        };
        switch (num_blocks) {
            case 0: go_nb(std::integral_constant<int, 0>{}); break;
            case 1: go_nb(std::integral_constant<int, 1>{}); break;
            case 2: go_nb(std::integral_constant<int, 2>{}); break;
            case 3: go_nb(std::integral_constant<int, 3>{}); break;
            case 4: go_nb(std::integral_constant<int, 4>{}); break;
            case 5: go_nb(std::integral_constant<int, 5>{}); break;
            case 6: go_nb(std::integral_constant<int, 6>{}); break;
            case 7: go_nb(std::integral_constant<int, 7>{}); break;
            case 8: go_nb(std::integral_constant<int, 8>{}); break;
        }
        return;
    }

    int64_t need_bytes = static_cast<int64_t>(RING_SLOTS) * max_M * static_cast<int64_t>(sizeof(RowSyncSlot));
    TORCH_CHECK(
        scratch_bytes.numel() * scratch_bytes.element_size() >= need_bytes,
        "scratch_bytes too small: need ", need_bytes, " bytes"
    );
    auto* slots = reinterpret_cast<RowSyncSlot*>(scratch_bytes.data_ptr());

    auto run = [&](auto c_tag) {
        constexpr int CS = decltype(c_tag)::value;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(CS, M);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(
            &cfg, attn_res_sm121_kernel<CS>,
            p_ptr, d_ptr, b_ptr, nw_ptr, qw_ptr, ow_ptr, o_ptr, slots,
            prefix.stride(0), stride_dm, blocks.stride(0), blocks.stride(1), output.stride(0),
            num_blocks, block_write_idx,
            static_cast<float>(eps), static_cast<float>(out_eps),
            delta.has_value() ? 1 : 0, block_write_idx >= 0 ? 1 : 0,
            out_norm_w.has_value() ? 1 : 0, pre_fused_qk, slot_id, max_M
        );
        TORCH_CHECK(err == cudaSuccess, "attn_res_sm121_kernel launch failed: ", cudaGetErrorString(err));
    };
    if (c_split == 14) run(std::integral_constant<int, 14>{});
    else if (c_split == 7) run(std::integral_constant<int, 7>{});
    else TORCH_CHECK(false, "c_split must be 1, 7, or 14");
}

int slot_struct_bytes() { return static_cast<int>(sizeof(RowSyncSlot)); }
int ring_slots() { return RING_SLOTS; }
int default_max_m() { return MAX_M_CAP; }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_attn_res_sm121", &launch_attn_res_sm121, "SM_121 AttnRes (0-spill C=1 + multi-CTA C=7/14 + PDL)");
    m.def("slot_struct_bytes", &slot_struct_bytes, "RowSyncSlot bytes");
    m.def("ring_slots", &ring_slots, "RING_SLOTS constant");
    m.def("default_max_m", &default_max_m, "Default max_M constant");
}
