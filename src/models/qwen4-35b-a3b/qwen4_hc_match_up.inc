// HC up + mix for the SLOW-compatible path. mv.hip is compiled with
// -ffp-contract=off. Preserve each Fast<Q8_0>::block result before the
// two blocks in a superblock are added, including for single-token MTP.
template<int Offset>
static __device__ __forceinline__ float q4_match_up_block(
        const uint32_t (&w)[17], const int *y) {
#pragma clang fp contract(off)
    const float dw = q8_h2f(q4rd16(w, Offset));
    const float dy = q8_h2f(uint32_t(y[0]) & 0xffffu);
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int dot = __builtin_amdgcn_sdot4(int(q4rd32(w, Offset + 2 + 8*h)), y[1 + 2*h], 0, false);
        dot = __builtin_amdgcn_sdot4(int(q4rd32(w, Offset + 6 + 8*h)), y[2 + 2*h], dot, false);
        sum += dw * dy * dot;
    }
    return sum;
}

// A CTA produces 32 channels, with 4 streams x 4 superblocks in parallel.
// Each half-wave owns one stream/superblock. Adjacent tokens reuse the
// weight registers. The only cross-wave data is the FP32 partial dots.
template<int C>
__global__ void __launch_bounds__(512) k_q4_hc_match_up(
        const uint8_t * __restrict__ weights, size_t rg_bytes,
        const block_q8_1 * __restrict__ low, const float * __restrict__ norm,
        float * __restrict__ xo, block_q8_1 * __restrict__ qo, int nt) {
    static_assert(Q4_RK == 256 && Q4_HC == 4 && Q4_E == 2048);
    __shared__ float partial[C][Q4_HC][4][32];
    const int tid = threadIdx.x, lane = tid % 32;
    const int s = tid / 32 % Q4_HC, j = tid / (32 * Q4_HC);
    const int ch = blockIdx.x * 32 + lane;
    const int first = blockIdx.y * C;
    const int group = s * (Q4_E / 64) + ch / 64;
    uint32_t w[17];
    q8v4_load(weights + size_t(group) * rg_bytes + j * 17 * 256, ch % 64, w);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        if (first + i < nt) {
            const int *y = reinterpret_cast<const int *>(low + (first + i) * (Q4_RK / 32) + 2*j);
            partial[i][s][j][lane] = q4_match_up_block<0>(w, y) + q4_match_up_block<34>(w, y + 9);
        }
    }
    __syncthreads();

    const int i = tid / 32, t = first + i;
    if (i >= C || t >= nt) return;
    float a = 0.0f;
#pragma unroll
    for (int stream = 0; stream < Q4_HC; ++stream) {
        float g = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) g += partial[i][stream][k][lane];
        // Match k_hc_mix in qwen4.inc. Keep the multiply in the add
        // expression so the same FP contraction applies to each stream.
        a += norm[(t * Q4_HC + stream) * Q4_E + ch] * (1.0f / (1.0f + expf(-g)));
    }
    a *= 1.0f / float(Q4_HC);
    xo[t * Q4_E + ch] = a;
    q8_1_store(a, qo + t * (Q4_E / 32), ch);
}

static bool try_q4_hc_match_up(const DevMat &Wu, const void *q8b, const float *norm,
                               float *xo, void *qo, int nt, hipStream_t st) {
    const auto &l = Wu.L;
    if (l.type != GGML_TYPE_Q8_0 || l.row || l.cut != 1 || l.n_mat != 1 ||
        l.K != Q4_RK || l.N != Q4_HC * Q4_E || l.nsb_full != 4 || l.rem || l.W != 17 ||
        nt < 1 || nt > 16) return false;
    // waves_for caps the built-in 960 / 128 target at 4 superblocks.
    // Respect generic paths and overrides that change the reduction tree.
    static const bool custom = getenv("G9_GENERIC") || getenv("G9_WAVES");
    if (custom) return false;
    const int tuned = tune_get(TUNE_MV_S, l.type, l.Nf(), l.K);
    if (tuned > 0 && tuned < 4) return false;

    static const bool announced = [] {
        fprintf(stderr, "Qwen4 HC: SLOW-order fused Q8_0 up + mix enabled\n");
        return true;
    }();
    (void) announced;
    const auto *low = static_cast<const block_q8_1 *>(q8b);
    auto *out = static_cast<block_q8_1 *>(qo);
    if (nt == 1)
        k_q4_hc_match_up<1><<<Q4_E / 32, 512, 0, st>>>(Wu.mat(0), l.rg_bytes, low, norm, xo, out, nt);
    else
        k_q4_hc_match_up<2><<<dim3(Q4_E / 32, (nt + 1) / 2), 512, 0, st>>>(Wu.mat(0), l.rg_bytes, low, norm, xo, out, nt);
    return true;
}
