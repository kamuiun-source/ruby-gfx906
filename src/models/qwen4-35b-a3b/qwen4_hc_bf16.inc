// Qwen4's BF16 mixer in three launches. Reuse residual update + RMSNorm,
// keep FP32 activations, and fold SiLU, inject, and mixing into the up kernel.
// The reference BF16 matvec uses eight down waves and four up waves for
// these shapes. Preserve each wave's FMA chain and the final reduction order.
constexpr int hc_bf16_width = Q4_E * Q4_HC;
constexpr int hc_bf16_sb = 64;
constexpr int hc_bf16_words = hc_bf16_sb / 2;
constexpr int hc_bf16_down_waves = 8;
constexpr int hc_bf16_up_waves = Q4_RK / hc_bf16_sb;
constexpr int hc_bf16_up_waves_per_stream = 2;
constexpr int hc_bf16_up_threads = 64 * Q4_HC * hc_bf16_up_waves_per_stream;

static __device__ __forceinline__ float q4_hc_bf16_weight(const uint32_t (&packed)[hc_bf16_words], int i) {
    const uint32_t bits = packed[i / 2];
    return __uint_as_float(i % 2 ? bits & 0xffff0000u : bits << 16);
}

// One workgroup per (output row group, reference wave). This distributes
// the narrow down matrix across more CUs and shares its weights across tokens.
template <int NT>
__global__ void __launch_bounds__(64) k_q4_hc_bf16_down(const uint8_t * __restrict__ weights, size_t rg_bytes,
        const float * __restrict__ normalized, float * __restrict__ partial, int rows) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 64 + lane;
    const int wave = blockIdx.y;
    const uint8_t * group = weights + size_t(blockIdx.x) * rg_bytes;
    float acc[NT] = {};
    for (int j = wave; j < hc_bf16_width / hc_bf16_sb; j += hc_bf16_down_waves) {
        uint32_t packed[hc_bf16_words];
        v4_words<hc_bf16_words>(group + size_t(j) * hc_bf16_words * 256, lane, packed);
#pragma unroll
        for (int i = 0; i < hc_bf16_sb; ++i) {
            const float w = q4_hc_bf16_weight(packed, i);
#pragma unroll
            for (int t = 0; t < NT; ++t)
                acc[t] = fmaf(w, normalized[t * hc_bf16_width + j * hc_bf16_sb + i], acc[t]);
        }
    }
    if (row < rows) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            partial[(wave * NT + t) * rows + row] = acc[t];
    }
}

__global__ void __launch_bounds__(hc_bf16_up_threads) k_q4_hc_bf16_up_mix(const uint8_t * __restrict__ weights, size_t rg_bytes,
        const float * __restrict__ partial, const float * __restrict__ normalized, int rows, float * __restrict__ inject,
        float * __restrict__ out, block_q8_1 * __restrict__ q8) {
    __shared__ float low[Q4_RK];
    __shared__ float up[Q4_HC][hc_bf16_up_waves][64];
    const int tid = threadIdx.x;
    const int token = blockIdx.y;
    const int stride = gridDim.y * rows;
    if (tid < Q4_RK || (inject && blockIdx.x == 0 && tid < rows)) {
        const float * p = partial + token * rows + tid;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < hc_bf16_down_waves; ++w) v += p[w * stride];
        v *= 1.0f / Q4_HC;
        if (tid < Q4_RK) low[tid] = v / (1.0f + expf(-v));
        else inject[token * Q4_HC + tid - Q4_RK] = v;
    }
    __syncthreads();

    const int lane = tid % 64;
    const int stream = tid / (64 * hc_bf16_up_waves_per_stream);
    const int first = tid / 64 % hc_bf16_up_waves_per_stream;
    const uint8_t * group = weights + size_t(stream * gridDim.x + blockIdx.x) * rg_bytes;
#pragma unroll
    for (int j = first; j < hc_bf16_up_waves; j += hc_bf16_up_waves_per_stream) {
        uint32_t packed[hc_bf16_words];
        v4_words<hc_bf16_words>(group + size_t(j) * hc_bf16_words * 256, lane, packed);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < hc_bf16_sb; ++i)
            dot = fmaf(q4_hc_bf16_weight(packed, i), low[j * hc_bf16_sb + i], dot);
        up[stream][j][lane] = dot;
    }
    __syncthreads();

    if (tid < 64) {
        const int col = blockIdx.x * 64 + lane;
        float mixed = 0.0f;
#pragma unroll
        for (int s = 0; s < Q4_HC; ++s) {
            float gate = 0.0f;
#pragma unroll
            for (int w = 0; w < hc_bf16_up_waves; ++w) gate += up[s][w][lane];
            const float x = normalized[token * hc_bf16_width + s * Q4_E + col];
            mixed += x * (1.0f / (1.0f + expf(-gate)));
        }
        mixed *= 1.0f / Q4_HC;
        out[token * Q4_E + col] = mixed;
        q8_1_store(mixed, q8 + token * (Q4_E / 32), col);
    }
}

#include "qwen4_hc_bf16_nt3.inc"
#include "qwen4_hc_bf16_nt6.inc"
#include "qwen4_hc_bf16_verify.inc"

// The fixed geometry uses the maximum reference wave count for each shape.
// Fall back if a tune entry or G9_WAVES lowered it.
static bool q4_hc_bf16_reference_waves(const V4Layout & L, int waves) {
    const int tuned = tune_get(TUNE_MV_S, L.type, L.N, L.K);
    if (tuned > 0) return tuned >= waves;
    static const int target = getenv("G9_WAVES") ? atoi(getenv("G9_WAVES")) : 960;
    return target > (waves - 1) * L.n_rg;
}

bool Qwen35::q4_hc_bf16(const std::string & p, const DevMat & Wd, const DevMat & Wu, float * R, int nt,
                       bool inject, const float * bo) {
    static const bool enabled = [] {
        const char * value = getenv("G9_HC_BF16_FUSE");
        return value && strcmp(value, "1") == 0;
    }();
    const bool verify5 = q4_hc_bf16_is_verify5(o_.dflash_verify, nt);
    if (!enabled || nt < 1 || nt > mv_cols_ || (nt > 4 && !verify5 && !q4_hc_bf16_nt6_enabled(nt)) || c_.n_embd != Q4_E ||
        c_.hc != Q4_HC || c_.hc_rank != Q4_RK) return false;
    const V4Layout & d = Wd.L, & u = Wu.L;
    const int rows = Q4_RK + (inject ? Q4_HC : 0);
    if (d.type != GGML_TYPE_BF16 || u.type != GGML_TYPE_BF16 || d.row || u.row || d.rem || u.rem ||
        d.n_mat != 1 || u.n_mat != 1 || d.K != hc_bf16_width || d.N != rows ||
        u.K != Q4_RK || u.N != hc_bf16_width ||
        !q4_hc_bf16_reference_waves(d, hc_bf16_down_waves) ||
        !q4_hc_bf16_reference_waves(u, hc_bf16_up_waves)) return false;

    float * inj = q4_inj();
    float * normalized = hxn_.as<float>();
    float * partial = hli_.as<float>();
    auto * q8 = static_cast<block_q8_1 *>(q8_.p);
    // The BF16 projections consume normalized FP32 values. The next layer
    // only needs the Q8_1 output from the final mix.
    k_hc_post_norm<256><<<dim3(Q4_HC, nt), 256, 0, st_>>>(
        R, bo, inj, Vv(p + "norm.weight"), normalized, nullptr, Q4_E, c_.eps);
    const dim3 down_grid(d.n_rg, hc_bf16_down_waves);
    if (nt > 4) {
        if (verify5) q4_hc_bf16_launch_verify5(Wd, Wu, normalized, partial, rows, inject ? inj : nullptr,
                                              xn_.as<float>(), q8, st_);
        else q4_hc_bf16_launch_nt6(Wd, Wu, normalized, partial, rows, inject ? inj : nullptr,
                                   xn_.as<float>(), q8, st_);
        q8_src_ = xn_.as<float>();
        return true;
    }
    switch (nt) {
        case 1: k_q4_hc_bf16_down<1><<<down_grid, 64, 0, st_>>>(Wd.mat(0), d.rg_bytes, normalized, partial, rows); break;
        case 2: k_q4_hc_bf16_down<2><<<down_grid, 64, 0, st_>>>(Wd.mat(0), d.rg_bytes, normalized, partial, rows); break;
        case 3: k_q4_hc_bf16_down<3><<<down_grid, 64, 0, st_>>>(Wd.mat(0), d.rg_bytes, normalized, partial, rows); break;
        case 4: k_q4_hc_bf16_down<4><<<down_grid, 64, 0, st_>>>(Wd.mat(0), d.rg_bytes, normalized, partial, rows); break;
    }
    if (!q4_hc_bf16_launch_verify4(o_.dflash_verify, nt, Wu, partial, normalized, rows,
                                   inject ? inj : nullptr, xn_.as<float>(), q8, st_) &&
        !q4_hc_bf16_launch_nt3(Wu.mat(0), u.rg_bytes, partial, normalized, rows, nt,
                              inject ? inj : nullptr, xn_.as<float>(), q8, st_)) {
        k_q4_hc_bf16_up_mix<<<dim3(Q4_E / 64, nt), hc_bf16_up_threads, 0, st_>>>(
            Wu.mat(0), u.rg_bytes, partial, normalized, rows, inject ? inj : nullptr, xn_.as<float>(), q8);
    }
    q8_src_ = xn_.as<float>();

    static const bool logged = [] {
        const char * value = getenv("G9_HC_BF16_FUSE_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "Qwen4 HC: launched fused BF16 mixer\n");
        return true;
    }();
    (void) logged;
    return true;
}
