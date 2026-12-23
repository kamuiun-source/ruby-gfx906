// Q8_0 packed verification on gfx906, 9..12 rows. With five down row
// groups and twelve split-K partials, the original grid has only 60 blocks.
// Pair adjacent blocks on the same weights and split their token columns
// evenly. Each block now needs at most six columns of LDS and registers.
// Keep the original superblock order and the 0+1+2+3 wave reduction.
__global__ void __launch_bounds__(256, 2) k_q4_hc_down_tile(
        const uint8_t * __restrict__ weights, size_t rg_bytes, const block_q8_1 * __restrict__ input,
        float * __restrict__ part, int64_t stride, int width, int rows) {
    constexpr int nsb = Q4_E / 64, splits = 3, step = 4 * splits, ni = (nsb + step - 1) / step;
    __shared__ float sums[6][4][64];
    const int group = blockIdx.x / 2, half_id = blockIdx.x % 2;
    const int first = half_id * ((rows + 1) / 2);
    const int count = (rows + 1 - half_id) / 2;
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int stream = blockIdx.y / splits, js0 = (blockIdx.y % splits) * 4 + wave;
    const uint8_t * base = weights + (size_t)group * rg_bytes;

    // Normal cacheable v4 loads: the neighbouring block consumes the same
    // sixty-four rows, unlike the one-pass nontemporal decoder load.
    uint32_t w[ni][17];
#pragma unroll
    for (int i = 0; i < ni; ++i) {
        const int js = js0 + i * step;
        if (js >= nsb) break;
        const uint8_t * sb = base + (size_t)(stream * nsb + js) * 17 * 256;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const q4u4 v = ((const q4u4 *)(sb + j * 1024))[lane];
            w[i][4*j] = v.x; w[i][4*j+1] = v.y; w[i][4*j+2] = v.z; w[i][4*j+3] = v.w;
        }
        w[i][16] = ((const uint32_t *)(sb + 4096))[lane];
    }
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        if (t >= count) break;
        const int * y = (const int *)(input + ((first + t) * Q4_HC + stream) * (Q4_E / 32));
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < ni; ++i) {
            const int js = js0 + i * step;
            if (js < nsb) q8v4_dot(w[i], y + 18 * js, acc);
        }
        sums[t][wave][lane] = acc;
    }
    __syncthreads();
    // One or two output columns per wave instead of serializing on wave 0.
    const int row = group * 64 + lane;
    if (row >= width) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = wave + 4 * i;
        if (t >= count) break;
        const float a = ((sums[t][0][lane] + sums[t][1][lane]) + sums[t][2][lane]) + sums[t][3][lane];
        part[blockIdx.y * stride + (first + t) * width + row] = a;
    }
}

// Startup option, default off. Called only from the packed Q8_0 down path
// with G9_HC_DM=3. Leave the final non-injecting mixer (4 groups) alone.
static bool try_q4_hc_down_tile(const DevMat &w, const block_q8_1 *input, float *part,
                                int64_t stride, int width, int rows, hipStream_t stream) {
    static const bool enabled = [] {
        const char *s = getenv("G9_QWEN4_VERIFY_HC");
        return s && !strcmp(s, "1");
    }();
    if (!enabled || !g_q4_slots || rows < 9 || rows > 12 ||
        w.L.n_rg != 5 || width != Q4_RK + Q4_HC) return false;
    static const int hit = fprintf(stderr, "Qwen4 verify HC down: first nt=%d, 120 blocks, up to six columns per block\n", rows);
    (void)hit;
    k_q4_hc_down_tile<<<dim3(10,12),256,0,stream>>>(w.mat(0), w.L.rg_bytes, input, part, stride, width, rows);
    return true;
}
