#include "mv_qwen4_verify16.h"

// Q8_0 v4 projections in a packed target check. Each lane loads the two
// consecutive 32-value blocks once for all columns, including short final
// batches. Keep the same pair order, Fast::block math, waves and split-K
// partial layout as mv_fast_body. Limit the activation working set by
// scheduling four columns at a time.
template <int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE)))
k_mv_qwen4_verify_q8(const uint8_t * __restrict__ wm, const block_q8_1 * __restrict__ y, int64_t ys,
                     float * __restrict__ out, int64_t os, int n, int nsb, size_t rg_bytes, int64_t ps) {
    constexpr int bs = QT<GGML_TYPE_Q8_0>::bs, words = 2 * bs / 4;
    static_assert(bs == 34 && g_of(bs) == 2);
    const int waves = blockDim.x / 64, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const auto * base = wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int * y0 = (const CAS int *) y;
    float acc[NT] = {};
    for (int j = blockIdx.y * waves + wave; j < nsb; j += waves * gridDim.y) {
        uint32_t w[words];
        load_words<words, 0, words>(base + (size_t) j * words * 256, lane, w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const CAS int * a = y0 + (t * ys + 2 * j) * 9;
            acc[t] += Fast<GGML_TYPE_Q8_0>::block<0>(w, a, nullptr);
            acc[t] += Fast<GGML_TYPE_Q8_0>::block<bs>(w, a + 9, nullptr);
            if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
    extern __shared__ float red[];
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * waves + wave) * 64 + lane] = acc[t];
    __syncthreads();
    if (wave == 0) {
        const int row = blockIdx.x * 64 + lane;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float sum = 0.0f;
            for (int w = 0; w < waves; ++w) sum += red[(t * waves + w) * 64 + lane];
            if (row < n) out[blockIdx.y * ps + t * os + row] = sum;
        }
    }
}

#include "mv_qwen4_q8_verify_wide.inc"

template <int NT>
static bool mv_verify16_q8(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out,
                           int64_t os, hipStream_t s, int ks, int64_t ps) {
    if constexpr (NT < 16) {
        if (mv_qwen4_q8_verify_wide<NT>(W, m, y, ys, out, os, s, ks, ps)) return true;
    }
    // Keep the native panel path when the compiler had to spill accumulators.
    static const bool fits = [] {
        hipFuncAttributes a{};
        return hipFuncGetAttributes(&a, (const void *) k_mv_qwen4_verify_q8<NT>) == hipSuccess &&
               a.localSizeBytes == 0;
    }();
    const auto & L = W.L;
    if (fits) {
        const int waves = waves_for(L);
        k_mv_qwen4_verify_q8<NT><<<dim3((unsigned) L.n_rg, ks), 64 * waves,
                                      NT * waves * 64 * sizeof(float), s>>>(
            W.mat(m), y, ys, out, os, (int) L.N, (int) L.nsb_full, L.rg_bytes, ps);
    } else {
        constexpr int first = (NT + 1) / 2;
        mv_q8(W, m, y, ys, out, os, first, s, ks, ps);
        mv_q8(W, m, y + first * ys, ys, out + first * os, os, NT - first, s, ks, ps);
    }
    static const int logged = fprintf(stderr, "Qwen4 verify Q8_0 nt=%d: %s\n", NT, fits ? "single pass" : "two panels");
    (void) logged;
    return true;
}

static bool mv_qwen4_verify16(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys, float * out,
                              int64_t os, int nt, hipStream_t s, int ks, int64_t ps) {
    if (MvVerify16Scope::active_rows != nt || !g_wide || g_generic || W.L.n_mat != 1) return false;
    const auto & L = W.L;
    if (!L.row && L.type == GGML_TYPE_Q8_0 && !L.rem) {
        static const bool force_old = getenv("G9_V4_NT1") || getenv("G9_FASTN_OLD");
        if (force_old) return false;
#define Q8_VERIFY(N) case N: return mv_verify16_q8<N>(W, m, y, ys, out, os, s, ks, ps);
        switch (nt) {
            Q8_VERIFY(9) Q8_VERIFY(10) Q8_VERIFY(11) Q8_VERIFY(12)
            Q8_VERIFY(13) Q8_VERIFY(14) Q8_VERIFY(15) Q8_VERIFY(16)
            default: return false;
        }
#undef Q8_VERIFY
    }
    if (!L.row && L.type == GGML_TYPE_Q4_K) return mv_q4kn(W, m, y, ys, out, os, nt, s, ks, ps);
    if (!L.row || L.r4 || L.type != GGML_TYPE_Q6_K || L.K != 2048 || L.N != 248320 || ks != 1)
        return false;

    // ROW has a hard limit of eight chunks per thread. Prefer two 5/6
    // column panels over 4+4+tail. At 13..16 columns use two panels only
    // with the existing 7/8-column opt-in. mv_q8 honors G9_MV_NC6 too.
    const int panels = nt <= 12 || g_qwen4_q6_head8 ? 2 : 3;
    const int rows = nt;
    for (int left = panels; left; --left) {
        const int count = (nt + left - 1) / left;
        mv_q8(W, m, y, ys, out, os, count, s);
        nt -= count;
        if (nt) { y += count * ys; out += count * os; }
    }
    static const int logged = fprintf(stderr, "Qwen4 verify Q6_K ROW head: first nt=%d, %d panels\n", rows, panels);
    (void) logged;
    return true;
}
