// Inkling 2 split-K flash decoding for decode steps and verify windows of 1 to 16 tokens.
//
// One launch per layer visit, grid (splits, n_kv_heads, n_tok), 256 threads. It replaces
// ink2_attn_kernel and does the same work: K and V short convs (dynamic taps on full layers),
// K clip, per-head V RMS norm, the f16 cache append of each window token, Q and R clips, tau on
// full layers, relative bias (zero past the layer's extent, the sink still applies), the sink as
// an extra zero logit, the sliding window mask, GQA and the sigmoid output gate.
//
// Splits. The keys of query position `pos` are positions lo..pos. They fall into blocks of B
// absolute positions, [b * B, (b + 1) * B), and CTA x = s works on block lo / B + s. B is the
// smallest multiple of 64 that keeps the block count within the grid width (ink2a_block_size).
// Both B and the grid width depend only on the query's key count and the layer, never on how
// many tokens share the launch.
//
// Inside a CTA, key r of the block (r = position - b * B) goes to slot r % n_slots and each slot
// walks its keys in increasing r with an online softmax. A slot is lpk = head_dim / 8 lanes, each
// owning 8 channels, so K and V rows load as one uint4 per lane. Slots merge in a fixed xor tree
// inside the warp, then warps merge in index order. The per-split result (max, sum, unnormalized
// output) goes to `part`. The last CTA of a (token, KV head), found with an atomic counter, merges
// the splits in block order, adds the sink, divides, applies the gate and resets the counter, so
// a captured CUDA graph can replay the launch.
//
// Bitwise rule. A query's result depends on its position, the cache rows before the window and
// the raw K and V of the window tokens. Keys inside the window come from shared memory, where
// the CTA recomputes them with the same code that writes the cache row, so they equal the cached
// f16 values a single-token step would read. Split boundaries, slot assignment and merge order
// depend only on the query, so a window reproduces single-token decode bit for bit.
//
// Built with --fmad=false like inkling2.cu: every fused multiply-add is an explicit fmaf.
// PDL: LOOPY_PDL_ENTRY first. Weights (q_clip, rel_clip, conv weights, rel_bias) load through
// ink2_ldw_a (ld.global.nc), everything an earlier kernel wrote through loopy_ld_act, and the
// split partials written by other CTAs of this launch through __ldcg after a fence.
#include "inkling2_attn_api.h"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <utility>

#define INK2A_THREADS 256u
#define INK2A_WARPS 8u

// Phase A keeps the conv outputs of a whole window, [INK2_MAX_TOK][2][hd] floats, in the Phase D
// scratch of [INK2A_WARPS][INK2_MAX_GQA][hd + 2] floats.
static_assert(INK2_MAX_TOK * 2u <= INK2A_WARPS * INK2_MAX_GQA, "Phase A conv scratch does not fit in ws");

template <typename T>
static __host__ __device__ __forceinline__ T* ink2a_p(uint64_t v) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(v));
}

// Weight and constant table load (ld.global.nc). The name keeps pdl_sass_scan.py's weight
// heuristic (ink2_ldw) matching.
template <typename T>
static __device__ __forceinline__ T ink2_ldw_a(const T* w_qs) {
    return __ldg(w_qs);
}

static __device__ __forceinline__ float ink2a_neg_inf() {
    return __int_as_float(0xff800000);
}

static __device__ __forceinline__ float ink2a_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

static __device__ __forceinline__ float ink2a_sigmoid(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
}

static __device__ __forceinline__ float ink2a_rms_inv(float ss, uint32_t n, float eps) {
    return __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ss, static_cast<float>(n)), eps)));
}

// Block size of a query with n_keys keys on a layer whose grid has n_splits splits: the smallest
// multiple of INK2A_MIN_BLOCK with ceil(n_keys / B) <= n_splits - 1. The keys of the query then
// span at most n_splits blocks. Mirrored by block_size() in crates/loopy-cuda/src/inkling2_attn.rs.
static __host__ __device__ __forceinline__ uint32_t ink2a_block_size(uint32_t n_keys, uint32_t n_splits) {
    const uint32_t per = (n_keys + n_splits - 2u) / (n_splits - 1u);
    const uint32_t b = ((per + INK2A_MIN_BLOCK - 1u) / INK2A_MIN_BLOCK) * INK2A_MIN_BLOCK;
    return b > INK2A_MIN_BLOCK ? b : INK2A_MIN_BLOCK;
}

static __device__ __forceinline__ void ink2a_h8(uint4 r, float* w) {
    w[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.x & 0xFFFFu)));
    w[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.x >> 16)));
    w[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.y & 0xFFFFu)));
    w[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.y >> 16)));
    w[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.z & 0xFFFFu)));
    w[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.z >> 16)));
    w[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.w & 0xFFFFu)));
    w[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(r.w >> 16)));
}

// Dot of 8 values with 8 query channels: two interleaved chains, then one add.
static __device__ __forceinline__ float ink2a_dot8(const float* w, const float* q) {
    float a = __fmul_rn(w[0], q[0]);
    float b = __fmul_rn(w[1], q[1]);
    a = fmaf(w[2], q[2], a);
    b = fmaf(w[3], q[3], b);
    a = fmaf(w[4], q[4], a);
    b = fmaf(w[5], q[5], b);
    a = fmaf(w[6], q[6], a);
    b = fmaf(w[7], q[7], b);
    return __fadd_rn(a, b);
}

// Short conv of channel c of window token tp, the same arithmetic as ink2_attn_conv. The lag
// loops run to INK2_MAX_CONV with a predicate so they unroll: every load issues before the first
// use, and xin stays in registers. The weight chain runs lag K-1 down to 0, which is weight
// index j = 0 up to K-1, the order of ink2_attn_conv. Inputs before the window come from the
// history row of position pos0 + tau, as ink2_conv_hist in inkling2.cu.
static __device__ __forceinline__ float ink2a_conv(
    const Ink2AttnArgs& a, const float* raw, uint32_t raw_stride, const float* conv_w, const float* taps,
    uint32_t off, uint32_t pos0, uint32_t tp, uint32_t c, uint32_t hk
) {
    const float* hist = ink2a_p<const float>(a.hist);
    const uint32_t K = a.conv_k;
    float xin[INK2_MAX_CONV];
#pragma unroll
    for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
        xin[lag] = 0.0f;
        if (lag < K) {
            const int tau = static_cast<int>(tp) - static_cast<int>(lag);
            const int64_t p = static_cast<int64_t>(pos0) + tau;
            if (tau >= 0) {
                xin[lag] = loopy_ld_act(raw + static_cast<size_t>(tau) * raw_stride + c);
            } else if (p >= 0) {
                const uint32_t row = static_cast<uint32_t>(p) % a.hist_rows;
                xin[lag] = loopy_ld_act(hist + static_cast<size_t>(row) * a.hist_stride + off + c);
            }
        }
    }
    float sacc = 0.0f;
#pragma unroll
    for (int lag = static_cast<int>(INK2_MAX_CONV) - 1; lag >= 0; --lag) {
        if (static_cast<uint32_t>(lag) < K) {
            const uint32_t j = K - 1u - static_cast<uint32_t>(lag);
            sacc = fmaf(ink2_ldw_a(conv_w + static_cast<size_t>(c) * K + j), xin[lag], sacc);
        }
    }
    if (taps != nullptr) {
        const float* tr = taps + static_cast<size_t>(tp) * (K * a.n_kv_heads) + K * hk;
#pragma unroll
        for (uint32_t lag = 0u; lag < INK2_MAX_CONV; ++lag) {
            if (lag < K) {
                sacc = fmaf(xin[lag], loopy_ld_act(tr + lag), sacc);
            }
        }
    }
    return __fmul_rn(__fadd_rn(xin[0], sacc), a.conv_scale);
}

// Online softmax state of one slot for one query head, 8 channels per lane.
struct Ink2aState {
    float m;
    float l;
    float acc[8];
};

// Merge of two states. lo comes from the lower slot or split. The result does not depend on
// which lane computes it: both operand orders give the same products and sums.
static __device__ __forceinline__ void ink2a_merge(Ink2aState& lo, const Ink2aState& hi) {
    const float m = fmaxf(lo.m, hi.m);
    if (m == ink2a_neg_inf()) {
        return;  // both empty
    }
    const float fl = lo.m == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(lo.m, m));
    const float fh = hi.m == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(hi.m, m));
    lo.l = __fadd_rn(__fmul_rn(lo.l, fl), __fmul_rn(hi.l, fh));
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        lo.acc[i] = __fadd_rn(__fmul_rn(lo.acc[i], fl), __fmul_rn(hi.acc[i], fh));
    }
    lo.m = m;
}

// Pulls a weight range into this SM's L1 before the PDL wait, one line per thread.
static __device__ __forceinline__ void ink2a_pf_l1(const void* p, uint32_t bytes) {
    if (p == nullptr) return;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(127);
    const uint32_t lines = static_cast<uint32_t>((reinterpret_cast<uintptr_t>(p) + bytes + 127u - a0) >> 7);
    for (uint32_t i = threadIdx.x; i < lines; i += blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(a0 + (static_cast<uintptr_t>(i) << 7)));
    }
}

// GQ = query heads per KV head. A compile-time GQ keeps the per-head register arrays exact.
template <uint32_t GQ, uint32_t HD = 0u>
__global__ void __launch_bounds__(INK2A_THREADS) ink2a_attn_split_kernel(Ink2AttnSplitArgs sa) {
    {
        // This KV head's conv weights and its query heads' clip vectors.
        const Ink2AttnArgs& w = sa.base;
        const uint32_t hk = blockIdx.y;
        const uint32_t ck = w.head_dim * w.conv_k;
        ink2a_pf_l1(ink2a_p<const float>(w.k_conv_w) + static_cast<size_t>(hk) * ck, ck * 4u);
        ink2a_pf_l1(ink2a_p<const float>(w.v_conv_w) + static_cast<size_t>(hk) * ck, ck * 4u);
        ink2a_pf_l1(ink2a_p<const float>(w.q_clip) + static_cast<size_t>(hk) * GQ * w.head_dim, GQ * w.head_dim * 4u);
        ink2a_pf_l1(ink2a_p<const float>(w.rel_clip) + static_cast<size_t>(hk) * GQ * w.rel_dim, GQ * w.rel_dim * 4u);
    }
    {
        // base.pad2 carries the PDL trigger mode from the launcher (LOOPY_INKLING2_ATTN_TRIG):
        // 0 trigger before the wait, 1 after it, 3 never.
        const uint32_t trig = __float_as_uint(sa.base.pad2);
        if (trig == 0u) loopy_pdl_trigger();
        loopy_pdl_wait();
        if (trig == 1u) loopy_pdl_trigger();
    }
    extern __shared__ float4 ink2a_smem[];
    const Ink2AttnArgs& a = sa.base;
    const uint32_t s = blockIdx.x;
    const uint32_t hk = blockIdx.y;
    const uint32_t t = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t hd = HD != 0u ? HD : a.head_dim;
    const uint32_t G = GQ;
    const uint32_t rel = a.rel_dim;
    const uint32_t kv_dim = a.n_kv_heads * hd;
    const uint32_t q_dim = a.n_heads * hd;
    const uint32_t S = gridDim.x;
    const Ink2Step* st = ink2a_p<const Ink2Step>(a.st);
    const uint32_t pos0 = loopy_ld_act(&st->pos0);
    const uint32_t pos = pos0 + t;

    const uint32_t n_keys = a.window != 0u ? min(pos + 1u, a.window) : pos + 1u;
    const uint32_t lo = pos + 1u - n_keys;
    // Sliding attention and short full contexts fit in minimum-size blocks.
    const bool small = n_keys <= (S - 1u) * INK2A_MIN_BLOCK;
    const uint32_t B = small ? INK2A_MIN_BLOCK : ink2a_block_size(n_keys, S);
    const uint32_t b_first = small ? lo / INK2A_MIN_BLOCK : lo / B;
    const uint32_t b_last = small ? pos / INK2A_MIN_BLOCK : pos / B;
    const uint32_t n_act = b_last - b_first + 1u;
    const uint32_t blk = b_first + s;
    const bool active = s < n_act;
    if (!active) return;

    // Shared memory, float4 units so every region is 16 byte aligned.
    const uint32_t win_f4 = (a.n_tok * hd) / 8u;   // f16 rows of one window buffer
    __half* kwin = reinterpret_cast<__half*>(ink2a_smem);
    __half* vwin = reinterpret_cast<__half*>(ink2a_smem + win_f4);
    float* qf = reinterpret_cast<float*>(ink2a_smem + 2u * win_f4);   // [G][hd]
    float* rf = qf + INK2_MAX_GQA * hd;                                // [G][16]
    float* s_sink = rf + INK2_MAX_GQA * 16u;                           // [G]
    uint32_t* s_flag = reinterpret_cast<uint32_t*>(s_sink + INK2_MAX_GQA);
    float* ws = s_sink + INK2_MAX_GQA + 4u;                            // [8 warps][G][hd + 2]
    const uint32_t ws_stride = hd + 2u;

    float* part = ink2a_p<float>(sa.part);
    const size_t part_head = static_cast<size_t>(INK2A_MAX_SPLITS) * ws_stride;

    if (active) {
        const uint32_t k_lo = max(lo, blk * B);
        const uint32_t k_hi = min(pos, blk * B + B - 1u);
        const float* k_raw = ink2a_p<const float>(a.k_raw);
        const float* v_raw = ink2a_p<const float>(a.v_raw);
        const float* k_taps = ink2a_p<const float>(a.k_taps);
        const float* v_taps = ink2a_p<const float>(a.v_taps);
        __half* kv_k = ink2a_p<__half>(a.kv_k);
        __half* kv_v = ink2a_p<__half>(a.kv_v);

        // Phase A: processed K and V of the window tokens inside this block. Step 1 runs the
        // convs with one thread per (token, K or V, channel) into ws, which Phase D only uses
        // after the barrier that ends Phase B. Step 2 is a warp per token and K or V: norms,
        // f16 rows, cache append. A single warp running every conv of a token took about 40k
        // cycles, most of the launch, because each lane waited on 8 convs of global loads in turn.
        if (k_hi >= pos0) {
            const uint32_t tp_lo = max(k_lo, pos0) - pos0;
            const uint32_t tp_hi = k_hi - pos0;
            float* conv_out = ws;  // [tp - tp_lo][K, V][hd]
            const uint32_t n_conv = (tp_hi - tp_lo + 1u) * 2u * hd;
            for (uint32_t idx = tid; idx < n_conv; idx += INK2A_THREADS) {
                const uint32_t i = idx % hd;
                const bool is_v = ((idx / hd) & 1u) != 0u;
                const uint32_t tp = tp_lo + idx / (2u * hd);
                const uint32_t c = hk * hd + i;
                conv_out[idx] = is_v
                    ? ink2a_conv(a, v_raw, kv_dim, ink2a_p<const float>(a.v_conv_w), v_taps, a.v_off, pos0, tp, c, hk)
                    : ink2a_conv(a, k_raw, kv_dim, ink2a_p<const float>(a.k_conv_w), k_taps, a.k_off, pos0, tp, c, hk);
            }
            __syncthreads();
            // Step 2 on the warps Phase B leaves free (G and up), in pairs: K on the even warp,
            // V on the odd one, while warps below G run Phase B. The per-element math and the
            // warp sums are those of one warp doing both, so the bits do not change.
            const uint32_t n_pair = (INK2A_WARPS - G) / 2u;
            if (warp >= G && warp < G + 2u * n_pair) {
                const uint32_t wi = warp - G;
                const bool do_v = (wi & 1u) != 0u;
                for (uint32_t tp = tp_lo + (wi >> 1); tp <= tp_hi; tp += n_pair) {
                    const float* src = conv_out + (tp - tp_lo) * 2u * hd + (do_v ? hd : 0u);
                    float xx[4];
                    float ss = 0.0f;
#pragma unroll
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        const uint32_t i = lane + 32u * m;
                        xx[m] = 0.0f;
                        if (i < hd) {
                            xx[m] = src[i];
                            ss = fmaf(xx[m], xx[m], ss);
                        }
                    }
                    ss = ink2a_warp_sum(ss);
                    const float kden = do_v ? 0.0f : fmaxf(sqrtf(ss), a.qk_clip);
                    const float vinv = do_v ? ink2a_rms_inv(ss, hd, a.eps) : 0.0f;
                    const uint32_t ptok = pos0 + tp;
                    __half* win = do_v ? vwin : kwin;
                    __half* cache = do_v ? kv_v : kv_k;
                    const float* raw = do_v ? v_raw : k_raw;
                    const uint32_t hoff = do_v ? a.v_off : a.k_off;
#pragma unroll
                    for (uint32_t m = 0u; m < 4u; ++m) {
                        const uint32_t i = lane + 32u * m;
                        if (i < hd) {
                            const uint32_t c = hk * hd + i;
                            const __half h = do_v ? __float2half_rn(__fmul_rn(xx[m], vinv))
                                                  : __float2half_rn(__fmul_rn(__fdiv_rn(xx[m], kden), a.qk_clip));
                            win[tp * hd + i] = h;
                            if (tp == t) {
                                // Only the CTA whose block holds this query's own position gets here.
                                cache[static_cast<size_t>(ptok % a.kv_cap) * kv_dim + c] = h;
                                float* hist = ink2a_p<float>(a.hist) + static_cast<size_t>(ptok % a.hist_rows) * a.hist_stride;
                                hist[hoff + c] = loopy_ld_act(raw + static_cast<size_t>(t) * kv_dim + c);
                            }
                        }
                    }
                }
            }
        }

        // Phase B: Q, R and the sink of the G query heads, warp per head.
        const float tau_s = a.is_full != 0u
            ? __fadd_rn(1.0f, __fmul_rn(a.log_alpha, logf(fmaxf(1.0f, __fmul_rn(static_cast<float>(pos + 1u), a.inv_log_floor)))))
            : 1.0f;
        if (warp < G) {
            const uint32_t g = warp;
            const uint32_t h = hk * G + g;
            const float* q_raw = ink2a_p<const float>(a.q_raw) + static_cast<size_t>(t) * q_dim + h * hd;
            const float* q_clip = ink2a_p<const float>(a.q_clip) + h * hd;
            float qv[4];
            float ss = 0.0f;
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                qv[m] = i < hd ? __fmul_rn(loopy_ld_act(q_raw + i), ink2_ldw_a(q_clip + i)) : 0.0f;
                ss = fmaf(qv[m], qv[m], ss);
            }
            ss = ink2a_warp_sum(ss);
            const float qden = fmaxf(sqrtf(ss), a.qk_clip);
#pragma unroll
            for (uint32_t m = 0u; m < 4u; ++m) {
                const uint32_t i = lane + 32u * m;
                if (i < hd) {
                    qf[g * hd + i] = __fmul_rn(__fmul_rn(__fdiv_rn(qv[m], qden), a.qk_clip), tau_s);
                }
            }
            const float* r_raw = ink2a_p<const float>(a.r_raw) + static_cast<size_t>(t) * a.n_heads * rel + h * rel;
            const float* r_clip = ink2a_p<const float>(a.rel_clip) + h * rel;
            const float rv = lane < rel ? __fmul_rn(loopy_ld_act(r_raw + lane), ink2_ldw_a(r_clip + lane)) : 0.0f;
            const float ssr = ink2a_warp_sum(__fmul_rn(rv, rv));
            const float rden = fmaxf(sqrtf(ssr), a.rel_clip_t);
            if (lane < 16u) {
                rf[g * 16u + lane] = lane < rel ? __fmul_rn(__fmul_rn(__fdiv_rn(rv, rden), a.rel_clip_t), tau_s) : 0.0f;
            }
            if (lane == 0u) {
                s_sink[g] = loopy_ld_act(ink2a_p<const float>(a.sink) + static_cast<size_t>(t) * a.n_heads + h);
            }
        }
        __syncthreads();

        // Phase C: online softmax per slot over the keys of this block.
        const uint32_t lpk = hd / 8u;                 // lanes per key
        const uint32_t sub = lane % lpk;
        const uint32_t n_slot_w = 32u / lpk;
        const uint32_t slot = warp * n_slot_w + lane / lpk;
        const uint32_t n_slots = INK2A_WARPS * n_slot_w;
        const uint32_t n_iter = (B + n_slots - 1u) / n_slots;

        float qreg[GQ][8];
        Ink2aState stt[GQ];
#pragma unroll
        for (uint32_t g = 0u; g < GQ; ++g) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                qreg[g][i] = qf[g * hd + 8u * sub + i];
                stt[g].acc[i] = 0.0f;
            }
            stt[g].m = ink2a_neg_inf();
            stt[g].l = 0.0f;
        }

        const float* rel_bias = ink2a_p<const float>(a.rel_bias);
        const __half* kv_kc = kv_k;
        const __half* kv_vc = kv_v;
        constexpr uint32_t CH = 4u;  // keys per load batch
        // With rel <= lpk a lane owns at most one bias feature (j = sub), so its bias load joins
        // the batch below instead of waiting inside the compute loop.
        const bool rel1 = rel <= lpk;
        for (uint32_t it0 = 0u; it0 < n_iter; it0 += CH) {
            uint4 kr[CH];
            uint4 vr[CH];
            bool valid[CH];
            uint32_t kpos[CH];
            float bpre[CH];
#pragma unroll
            for (uint32_t c = 0u; c < CH; ++c) {
                const uint32_t r = slot + (it0 + c) * n_slots;
                const uint32_t kp = blk * B + r;
                kpos[c] = kp;
                valid[c] = (it0 + c) < n_iter && r < B && kp >= k_lo && kp <= k_hi;
                kr[c] = make_uint4(0u, 0u, 0u, 0u);
                vr[c] = make_uint4(0u, 0u, 0u, 0u);
                bpre[c] = 0.0f;
                if (rel1 && valid[c] && pos - kp < a.extent && sub < rel) {
                    bpre[c] = ink2_ldw_a(rel_bias + static_cast<size_t>(pos - kp) * rel + sub);
                }
                if (valid[c]) {
                    if (kp >= pos0) {
                        kr[c] = reinterpret_cast<const uint4*>(kwin + (kp - pos0) * hd)[sub];
                        vr[c] = reinterpret_cast<const uint4*>(vwin + (kp - pos0) * hd)[sub];
                    } else {
                        const size_t row = static_cast<size_t>(kp % a.kv_cap) * kv_dim + hk * hd;
                        kr[c] = loopy_ld_act(reinterpret_cast<const uint4*>(kv_kc + row) + sub);
                        vr[c] = loopy_ld_act(reinterpret_cast<const uint4*>(kv_vc + row) + sub);
                    }
                }
            }
#pragma unroll
            for (uint32_t c = 0u; c < CH; ++c) {
                const uint32_t dist = pos - kpos[c];
                float w[8];
                ink2a_h8(kr[c], w);
                float dot[GQ];
                float bias[GQ];
#pragma unroll
                for (uint32_t g = 0u; g < GQ; ++g) {
                    dot[g] = ink2a_dot8(w, qreg[g]);
                    bias[g] = 0.0f;
                }
                // Relative bias: lane `sub` owns features sub, sub + lpk, ... (coalesced rows).
                if (rel1) {
                    if (valid[c] && dist < a.extent && sub < rel) {
#pragma unroll
                        for (uint32_t g = 0u; g < GQ; ++g) {
                            bias[g] = fmaf(bpre[c], rf[g * 16u + sub], bias[g]);
                        }
                    }
                } else if (valid[c] && dist < a.extent) {
                    const float* rb = rel_bias + static_cast<size_t>(dist) * rel;
                    for (uint32_t j = sub; j < rel; j += lpk) {
                        const float bj = ink2_ldw_a(rb + j);
#pragma unroll
                        for (uint32_t g = 0u; g < GQ; ++g) {
                            bias[g] = fmaf(bj, rf[g * 16u + j], bias[g]);
                        }
                    }
                }
                // Reduce over the lpk lanes of the slot (every lane of the warp takes part).
                for (uint32_t o = lpk >> 1; o > 0u; o >>= 1) {
#pragma unroll
                    for (uint32_t g = 0u; g < GQ; ++g) {
                        dot[g] = __fadd_rn(dot[g], __shfl_xor_sync(0xffffffffu, dot[g], o));
                        bias[g] = __fadd_rn(bias[g], __shfl_xor_sync(0xffffffffu, bias[g], o));
                    }
                }
                if (valid[c]) {
                    float v[8];
                    ink2a_h8(vr[c], v);
#pragma unroll
                    for (uint32_t g = 0u; g < GQ; ++g) {
                        if (g < G) {
                            const float l = __fadd_rn(__fmul_rn(dot[g], a.kq_scale), __fsub_rn(bias[g], s_sink[g]));
                            const float mn = fmaxf(stt[g].m, l);
                            const float sc = stt[g].m == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(stt[g].m, mn));
                            const float p = expf(__fsub_rn(l, mn));
                            stt[g].l = fmaf(stt[g].l, sc, p);
#pragma unroll
                            for (uint32_t i = 0u; i < 8u; ++i) {
                                stt[g].acc[i] = fmaf(p, v[i], __fmul_rn(stt[g].acc[i], sc));
                            }
                            stt[g].m = mn;
                        }
                    }
                }
            }
        }

        // Phase D: slots of a warp in a fixed xor tree (the lower slot is always the left
        // operand), then warps in index order.
        for (uint32_t o = lpk; o < 32u; o <<= 1) {
#pragma unroll
            for (uint32_t g = 0u; g < GQ; ++g) {
                Ink2aState other;
                other.m = __shfl_xor_sync(0xffffffffu, stt[g].m, o);
                other.l = __shfl_xor_sync(0xffffffffu, stt[g].l, o);
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    other.acc[i] = __shfl_xor_sync(0xffffffffu, stt[g].acc[i], o);
                }
                // Only the lower slot feeds the next round or writes the result.
                if ((lane & o) == 0u) ink2a_merge(stt[g], other);
            }
        }
        if (lane < lpk) {
#pragma unroll
            for (uint32_t g = 0u; g < GQ; ++g) {
                float* dst = ws + (warp * INK2_MAX_GQA + g) * ws_stride;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    dst[8u * sub + i] = stt[g].acc[i];
                }
                if (sub == 0u) {
                    dst[hd] = stt[g].m;
                    dst[hd + 1u] = stt[g].l;
                }
            }
        }
        __syncthreads();
        const float* gate_raw = ink2a_p<const float>(a.gate_raw) + static_cast<size_t>(t) * q_dim;
        float* out = ink2a_p<float>(a.out) + static_cast<size_t>(t) * q_dim;
        for (uint32_t idx = tid; idx < G * hd; idx += INK2A_THREADS) {
            const uint32_t g = idx / hd;
            const uint32_t i = idx % hd;
            float m = ws[g * ws_stride + hd];
            float l = ws[g * ws_stride + hd + 1u];
            float acc = ws[g * ws_stride + i];
            for (uint32_t w = 1u; w < INK2A_WARPS; ++w) {
                const float* src = ws + (w * INK2_MAX_GQA + g) * ws_stride;
                const float mw = src[hd];
                const float mn = fmaxf(m, mw);
                if (mn == ink2a_neg_inf()) continue;
                const float f0 = m == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(m, mn));
                const float f1 = mw == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(mw, mn));
                l = __fadd_rn(__fmul_rn(l, f0), __fmul_rn(src[hd + 1u], f1));
                acc = __fadd_rn(__fmul_rn(acc, f0), __fmul_rn(src[i], f1));
                m = mn;
            }
            const uint32_t h = hk * G + g;
            if (n_act == 1u) {
                const float mx = fmaxf(0.0f, m);
                const float f = m == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(m, mx));
                const float ll = __fadd_rn(fmaf(l, f, 0.0f), expf(__fsub_rn(0.0f, mx)));
                const float o = __fdiv_rn(fmaf(acc, f, 0.0f), ll);
                out[h * hd + i] = __fmul_rn(o, ink2a_sigmoid(loopy_ld_act(gate_raw + h * hd + i)));
            } else {
                float* dst = part + (static_cast<size_t>(t) * a.n_heads + h) * part_head + static_cast<size_t>(s) * ws_stride;
                dst[i] = acc;
                if (i == 0u) {
                    dst[hd] = m;
                    dst[hd + 1u] = l;
                }
            }
        }
    }
    if (n_act == 1u) {
        return;
    }

    // Last active CTA of this (token, KV head) merges the splits.
    __threadfence();
    __syncthreads();
    uint32_t* cnt = ink2a_p<uint32_t>(sa.counters) + t * a.n_kv_heads + hk;
    if (tid == 0u) {
        const uint32_t prev = atomicAdd(cnt, 1u);
        *s_flag = prev == n_act - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (*s_flag == 0u) {
        return;
    }
    __threadfence();
    const float* gate_raw = ink2a_p<const float>(a.gate_raw) + static_cast<size_t>(t) * q_dim;
    float* out = ink2a_p<float>(a.out) + static_cast<size_t>(t) * q_dim;
    for (uint32_t idx = tid; idx < G * hd; idx += INK2A_THREADS) {
        const uint32_t g = idx / hd;
        const uint32_t i = idx % hd;
        const uint32_t h = hk * G + g;
        const float* base = part + (static_cast<size_t>(t) * a.n_heads + h) * part_head;
        // The sink is one more key with logit zero.
        float mx = 0.0f;
        for (uint32_t sp = 0u; sp < n_act; ++sp) {
            mx = fmaxf(mx, __ldcg(base + static_cast<size_t>(sp) * ws_stride + hd));
        }
        float l = 0.0f;
        float acc = 0.0f;
        for (uint32_t sp = 0u; sp < n_act; ++sp) {
            const float* src = base + static_cast<size_t>(sp) * ws_stride;
            const float ms = __ldcg(src + hd);
            const float f = ms == ink2a_neg_inf() ? 0.0f : expf(__fsub_rn(ms, mx));
            l = fmaf(__ldcg(src + hd + 1u), f, l);
            acc = fmaf(__ldcg(src + i), f, acc);
        }
        l = __fadd_rn(l, expf(__fsub_rn(0.0f, mx)));
        const float o = __fdiv_rn(acc, l);
        out[h * hd + i] = __fmul_rn(o, ink2a_sigmoid(loopy_ld_act(gate_raw + h * hd + i)));
    }
    if (tid == 0u) {
        *cnt = 0u;  // ready for the next launch or graph replay
    }
}

// ---------------------------------------------------------------------------
// Launcher
// ---------------------------------------------------------------------------

static inline int ink2a_env_int(const char* name, int def) {
    const char* e = getenv(name);
    return (e != nullptr && e[0] != '\0') ? atoi(e) : def;
}

// PDL follows the decode kernels: LOOPY_INKLING2_PDL=0 turns it off, and windows wider than
// LOOPY_INKLING2_PDL_MAX_TOK tokens (default 4) launch in plain stream order, where Qwen4 found
// PDL stopped paying off.
static inline bool ink2a_pdl(uint32_t n_tok) {
    static const bool on = ink2a_env_int("LOOPY_INKLING2_PDL", 1) != 0;
    static const int max_tok = ink2a_env_int("LOOPY_INKLING2_PDL_MAX_TOK", 4);
    return on && static_cast<int>(n_tok) <= max_tok;
}

extern "C" uint32_t loopy_cuda_ink2a_n_splits(uint32_t window) {
    if (window == 0u) return INK2A_MAX_SPLITS;
    const uint32_t n = (window + INK2A_MIN_BLOCK - 1u) / INK2A_MIN_BLOCK + 1u;
    return n < INK2A_MAX_SPLITS ? n : INK2A_MAX_SPLITS;
}

static size_t ink2a_smem_bytes(uint32_t hd, uint32_t n_tok) {
    const size_t win = 2u * (n_tok * hd) * sizeof(__half);
    const size_t small = (INK2_MAX_GQA * hd + INK2_MAX_GQA * 16u + INK2_MAX_GQA + 4u) * sizeof(float);
    const size_t ws = static_cast<size_t>(INK2A_WARPS) * INK2_MAX_GQA * (hd + 2u) * sizeof(float);
    return win + small + ws;
}

extern "C" int32_t loopy_cuda_ink2a_attn_split(uint64_t stream, const Ink2AttnSplitArgs* args) {
    Ink2AttnSplitArgs sa = *args;
    static const int env_trig = ink2a_env_int("LOOPY_INKLING2_ATTN_TRIG", 0);
    const uint32_t trig = env_trig >= 0 && env_trig <= 3 ? static_cast<uint32_t>(env_trig) : 0u;
    memcpy(&sa.base.pad2, &trig, sizeof(trig));
    const Ink2AttnArgs& a = sa.base;
    const uint32_t hd = a.head_dim;
    const bool hd_ok = hd == 8u || hd == 16u || hd == 32u || hd == 64u || hd == 128u;
    if (!hd_ok || a.n_tok == 0u || a.n_tok > INK2_MAX_TOK || a.n_kv_heads == 0u
        || a.n_heads % a.n_kv_heads != 0u || a.n_heads / a.n_kv_heads > INK2_MAX_GQA
        || a.rel_dim > 16u || a.conv_k == 0u || a.conv_k > INK2_MAX_CONV
        || sa.part == 0u || sa.counters == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    const uint32_t n_splits = loopy_cuda_ink2a_n_splits(a.window);
    const dim3 grid(n_splits, a.n_kv_heads, a.n_tok);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream));
    const bool pdl = ink2a_pdl(a.n_tok);
    const size_t smem = ink2a_smem_bytes(hd, a.n_tok);
    cudaError_t e = cudaErrorInvalidValue;
    switch (a.n_heads / a.n_kv_heads) {
        case 1u: e = loopy_launch_pdl_if(pdl, ink2a_attn_split_kernel<1u>, grid, dim3(INK2A_THREADS), smem, st, sa); break;
        case 2u: e = loopy_launch_pdl_if(pdl, ink2a_attn_split_kernel<2u>, grid, dim3(INK2A_THREADS), smem, st, sa); break;
        case 3u:
            // Mini and Base both use 128 channels and three queries per KV head.
            if (hd == 128u) {
                e = loopy_launch_pdl_if(pdl, ink2a_attn_split_kernel<3u, 128u>, grid, dim3(INK2A_THREADS), smem, st, sa);
            } else {
                e = loopy_launch_pdl_if(pdl, ink2a_attn_split_kernel<3u>, grid, dim3(INK2A_THREADS), smem, st, sa);
            }
            break;
        case 4u: e = loopy_launch_pdl_if(pdl, ink2a_attn_split_kernel<4u>, grid, dim3(INK2A_THREADS), smem, st, sa); break;
        default: break;
    }
    return static_cast<int32_t>(e);
}
