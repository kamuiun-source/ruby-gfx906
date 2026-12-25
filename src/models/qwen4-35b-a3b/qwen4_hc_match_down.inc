// SLOW's v4 Q8_0 down matvec uses eight waves per 64 rows. Assign each
// wave's accumulation chain to a separate CTA, then let k_hc_lo2 add the
// eight FP32 partials in wave order. A conventional ks=8 split in mv_q8
// would instead change the superblock stride from 8 to 64.
template<int C>
__global__ void __launch_bounds__(512) k_q4_hc_match_down(
        const uint8_t * __restrict__ weights, size_t rg_bytes,
        const block_q8_1 * __restrict__ input, float * __restrict__ partial,
        int nl, int nt) {
    static_assert(Q4_E * Q4_HC == 8192 && (C == 1 || C == 2));
    constexpr int stride = Q4_E * Q4_HC / 32;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int row = blockIdx.x * 64 + lane, chain = blockIdx.y;
    const int first = blockIdx.z * C;
    const uint8_t *base = weights + size_t(blockIdx.x) * rg_bytes;
    __shared__ float4 dots[C][8][64];

    // Compute two consecutive superblocks of this chain per wave. Keep
    // each ggml block separate until the ordered reduction below.
    uint32_t a[17], b[17];
    const int j = chain + 16 * wave;
    q8v4_load(base + j * 17 * 256, lane, a);
    q8v4_load(base + (j + 8) * 17 * 256, lane, b);
#pragma unroll
    for (int i = 0; i < C; ++i) {
        if (first + i < nt) {
            const int *y = reinterpret_cast<const int *>(input + (first + i) * stride + 2*j);
            const int *z = y + 16 * 9;
            dots[i][wave][lane] = make_float4(
                q4_match_up_block<0>(a, y), q4_match_up_block<34>(a, y + 9),
                q4_match_up_block<0>(b, z), q4_match_up_block<34>(b, z + 9));
        }
    }
    __syncthreads();

    const int t = first + wave;
    if (wave >= C || t >= nt || row >= nl) return;
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float4 v = dots[wave][w][lane];
        acc += v.x;
        acc += v.y;
        acc += v.z;
        acc += v.w;
    }
    partial[(chain * nt + t) * nl + row] = acc;
}

static bool try_q4_hc_match_down(const DevMat &Wd, const void *q8, const DevBuf &scratch,
                                 int nt, hipStream_t st) {
    const auto &l = Wd.L;
    if (l.type != GGML_TYPE_Q8_0 || l.row || l.cut != 1 || l.n_mat != 1 ||
        l.K != Q4_E * Q4_HC || l.nsb_full != 128 || l.rem || l.W != 17 ||
        nt < 1 || nt > 16 || scratch.n < sizeof(float) * 8 * nt * l.N) return false;
    static const bool custom = getenv("G9_GENERIC") || getenv("G9_WAVES");
    if (custom) return false;
    const int tuned = tune_get(TUNE_MV_S, l.type, l.Nf(), l.K);
    if (tuned > 0 && tuned < 8) return false;

    static const bool announced = [] {
        fprintf(stderr, "Qwen4 HC: SLOW-order Q8_0 down with 8 independent chains enabled\n");
        return true;
    }();
    (void) announced;
    const auto *y = static_cast<const block_q8_1 *>(q8);
    const dim3 grid((unsigned)l.n_rg, 8, (nt + 1) / 2);
    if (nt == 1)
        k_q4_hc_match_down<1><<<grid, 512, 0, st>>>(Wd.mat(0), l.rg_bytes, y, scratch.as<float>(), l.N, nt);
    else
        k_q4_hc_match_down<2><<<grid, 512, 0, st>>>(Wd.mat(0), l.rg_bytes, y, scratch.as<float>(), l.N, nt);
    return true;
}
