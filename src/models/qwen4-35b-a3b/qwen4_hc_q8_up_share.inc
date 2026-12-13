// Share the Q8_0 up weights across two verification tokens. Each token
// keeps the reference Q8_1 quantizer, split-K sum, and dot/mix order.
template <int KS>
__global__ void __launch_bounds__(256) k_q4_hcup_q8_pair(
        const uint8_t * __restrict__ weights, size_t rg_bytes, const float * __restrict__ part,
        int64_t ps, int nl, float * __restrict__ residual, const float * __restrict__ add,
        const float * __restrict__ inj_old, float * __restrict__ inj_new,
        const float * __restrict__ norm, const float * __restrict__ scale,
        float * __restrict__ output, block_q8_1 * __restrict__ output_q8) {
    constexpr int pair = 2;
    __shared__ block_q8_1 low[pair][Q4_RK / 32];
    __shared__ float mix[pair][Q4_HC][64];
    const int tid = threadIdx.x, lane = tid % 64, stream = tid / 64;
    const int column = blockIdx.x * 64 + lane;
    const int first = blockIdx.y * pair;
    const uint8_t * group = weights + size_t(stream * (Q4_E / 64) + blockIdx.x) * rg_bytes;

    uint32_t packed[Q4_RK / 64][17];
#pragma unroll
    for (int j = 0; j < Q4_RK / 64; ++j)
        q8v4_load(group + size_t(j) * 17 * 256, lane, packed[j]);

#pragma unroll
    for (int i = 0; i < pair; ++i) {
        const int token = first + i;
        const float * row = part + int64_t(token) * nl;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < KS; ++k) sum += row[k * ps + tid];
        const float v = sum * (1.0f / Q4_HC);
        q8_1_store(v / (1.0f + expf(-v)), low[i], tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float inject = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; ++k) inject += row[k * ps + Q4_RK + tid];
            inj_new[token * Q4_HC + tid] = inject * (1.0f / Q4_HC);
        }
    }
    __syncthreads();

    float gates[pair] = {};
#pragma unroll
    for (int j = 0; j < Q4_RK / 64; ++j) {
#pragma unroll
        for (int i = 0; i < pair; ++i)
            q8v4_dot(packed[j], reinterpret_cast<const int *>(low[i] + 2 * j), gates[i]);
    }
    const float w = norm[int64_t(stream) * Q4_E + column];
#pragma unroll
    for (int i = 0; i < pair; ++i) {
        const int token = first + i;
        float * row = residual + (int64_t(token) * Q4_HC + stream) * Q4_E + column;
        float x = *row;
        if (add) {
            const float inject = inj_old[token * Q4_HC + stream];
            const float weight = 2.0f * (1.0f / (1.0f + expf(-inject)));
            x += add[int64_t(token) * Q4_E + column] * weight;
            *row = x;
        }
        const float xn = scale[token * Q4_HC + stream] * x * w;
        mix[i][stream][lane] = xn * (1.0f / (1.0f + expf(-gates[i])));
    }
    __syncthreads();

    if (stream == 0) {
#pragma unroll
        for (int i = 0; i < pair; ++i) {
            const int token = first + i;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_HC; ++k) sum += mix[i][k][lane];
            sum *= 1.0f / Q4_HC;
            output[int64_t(token) * Q4_E + column] = sum;
            q8_1_store(sum, output_q8 + int64_t(token) * (Q4_E / 32), column);
        }
    }
}

template <int KS>
static bool try_q4_hc_q8_up_share(bool dflash_verify, int tokens, const DevMat & up,
        const float * part, int64_t ps, int nl, float * residual, const float * add,
        const float * inj_old, float * inj_new, const float * norm, const float * scale,
        float * output, block_q8_1 * output_q8, hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_HC_Q8_UP_SHARE");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || !dflash_verify || (tokens != 4 && tokens != 6)) return false;

    k_q4_hcup_q8_pair<KS><<<dim3(Q4_E / 64, tokens / 2), 256, 0, stream>>>(
        up.mat(0), up.L.rg_bytes, part, ps, nl, residual, add, inj_old, inj_new,
        norm, scale, output, output_q8);
    static const bool logged = [] {
        fprintf(stderr, "Qwen4 HC: launched Q8_0 up with pairwise weight sharing\n");
        return true;
    }();
    (void) logged;
    return true;
}
