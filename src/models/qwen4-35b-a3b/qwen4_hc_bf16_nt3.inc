// Use one workgroup per Q8_1 block of output columns so the shared-weight
// launch still distributes the up projection across the GPU.
constexpr int hc_bf16_nt3_tokens = 3;
constexpr int hc_bf16_nt3_cols = 32;
constexpr int hc_bf16_nt3_threads = Q4_HC * hc_bf16_up_waves_per_stream * hc_bf16_nt3_cols;
static_assert(hc_bf16_nt3_threads == Q4_RK);

__global__ void __launch_bounds__(hc_bf16_nt3_threads) k_q4_hc_bf16_up_mix_nt3(
        const uint8_t * __restrict__ weights, size_t rg_bytes, const float * __restrict__ partial,
        const float * __restrict__ normalized, int rows, float * __restrict__ inject,
        float * __restrict__ out, block_q8_1 * __restrict__ q8) {
    __shared__ float low[hc_bf16_nt3_tokens][Q4_RK];
    __shared__ float up[Q4_HC][hc_bf16_up_waves][hc_bf16_nt3_tokens][hc_bf16_nt3_cols];
    const int tid = threadIdx.x;
    const int stride = hc_bf16_nt3_tokens * rows;
#pragma unroll
    for (int token = 0; token < hc_bf16_nt3_tokens; ++token) {
        const float * p = partial + token * rows + tid;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < hc_bf16_down_waves; ++w) v += p[w * stride];
        v *= 1.0f / Q4_HC;
        low[token][tid] = v / (1.0f + expf(-v));
        if (inject && blockIdx.x == 0 && tid < Q4_HC) {
            const float * pi = partial + token * rows + Q4_RK + tid;
            float value = 0.0f;
#pragma unroll
            for (int w = 0; w < hc_bf16_down_waves; ++w) value += pi[w * stride];
            inject[token * Q4_HC + tid] = value * (1.0f / Q4_HC);
        }
    }
    __syncthreads();

    const int lane = tid % hc_bf16_nt3_cols;
    const int col = blockIdx.x * hc_bf16_nt3_cols + lane;
    const int stream = tid / (hc_bf16_nt3_cols * hc_bf16_up_waves_per_stream);
    const int first = tid / hc_bf16_nt3_cols % hc_bf16_up_waves_per_stream;
    const uint8_t * group = weights + size_t(stream * (Q4_E / 64) + col / 64) * rg_bytes;
#pragma unroll
    for (int j = first; j < hc_bf16_up_waves; j += hc_bf16_up_waves_per_stream) {
        uint32_t packed[hc_bf16_words];
        v4_words<hc_bf16_words>(group + size_t(j) * hc_bf16_words * 256, col % 64, packed);
        float dot[hc_bf16_nt3_tokens] = {};
#pragma unroll
        for (int i = 0; i < hc_bf16_sb; ++i) {
            const float w = q4_hc_bf16_weight(packed, i);
#pragma unroll
            for (int token = 0; token < hc_bf16_nt3_tokens; ++token)
                dot[token] = fmaf(w, low[token][j * hc_bf16_sb + i], dot[token]);
        }
#pragma unroll
        for (int token = 0; token < hc_bf16_nt3_tokens; ++token)
            up[stream][j][token][lane] = dot[token];
    }
    __syncthreads();

    const int token = tid / hc_bf16_nt3_cols;
    if (token < hc_bf16_nt3_tokens) {
        float mixed = 0.0f;
#pragma unroll
        for (int s = 0; s < Q4_HC; ++s) {
            float gate = 0.0f;
#pragma unroll
            for (int w = 0; w < hc_bf16_up_waves; ++w) gate += up[s][w][token][lane];
            const float x = normalized[token * hc_bf16_width + s * Q4_E + col];
            mixed += x * (1.0f / (1.0f + expf(-gate)));
        }
        mixed *= 1.0f / Q4_HC;
        out[token * Q4_E + col] = mixed;
        q8_1_store(mixed, q8 + token * (Q4_E / 32), col);
    }
}

static bool q4_hc_bf16_launch_nt3(const uint8_t * weights, size_t rg_bytes, const float * partial,
        const float * normalized, int rows, int nt, float * inject, float * out, block_q8_1 * q8,
        hipStream_t stream) {
    if (nt != hc_bf16_nt3_tokens) return false;
    static const bool enabled = [] {
        const char * value = getenv("G9_HC_BF16_FUSE_NT3");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled) return false;

    k_q4_hc_bf16_up_mix_nt3<<<Q4_E / hc_bf16_nt3_cols, hc_bf16_nt3_threads, 0, stream>>>(
        weights, rg_bytes, partial, normalized, rows, inject, out, q8);
    static const bool logged = [] {
        const char * value = getenv("G9_HC_BF16_FUSE_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "Qwen4 HC: launched fused BF16 mixer with 3-token up weight sharing\n");
        return true;
    }();
    (void) logged;
    return true;
}
