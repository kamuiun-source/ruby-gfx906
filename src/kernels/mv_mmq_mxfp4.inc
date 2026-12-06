// MXFP4 MoE prefill, included by mv.hip after the shared MMQ helpers.
// One wave handles 64 weight rows for one expert's tile of activations.
template <int NC>
__global__ void __launch_bounds__(64) __attribute__((amdgpu_waves_per_eu(G9_MMQ_WPE)))
k_mmq_mxfp4_items(const uint8_t * __restrict__ weights, size_t mat_bytes,
        const int2 * __restrict__ items, const block_q8_1 * __restrict__ y, int64_t ys,
        float * __restrict__ out, int64_t os, int rows, int nsb, size_t rg_bytes) {
    constexpr int block_bytes = sizeof(block_mxfp4);
    constexpr int blocks = g_of(block_bytes);
    constexpr int words = blocks * block_bytes / sizeof(uint32_t);
    static_assert(block_bytes == 17 && blocks == 4 && QK_MXFP4 == QK8_1);

    const int2 item = items[blockIdx.y];
    const int nr = item.x >> 16;
    if (!nr) return;   // filler item in device-built lists
    const int expert = item.x & 0xffff;
    const int first = item.y;
    const int lane = threadIdx.x;
    const uint8_t * group = weights + size_t(expert) * mat_bytes + size_t(blockIdx.x) * rg_bytes;
    const CAS int * activation = (const CAS int *) (y + int64_t(first) * ys);
    constexpr int q8_words = sizeof(block_q8_1) / sizeof(int);
    const int64_t stride = ys * q8_words;
    float acc[NC] = {};
    const uint32_t fp4[4] = {0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu};

    for (int j = 0; j < nsb; ++j) {
        uint32_t packed[words];
        mmq_load<words>(group + size_t(j) * words * 256, lane, packed);
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            // v4 interleaves aligned dwords across lanes. Within this lane each
            // GGUF block has one E8M0 byte followed by 16 packed FP4 bytes.
            const int offset = b * block_bytes;
            const float dw = ggml_cuda_e8m0_to_fp32(rd8_(packed, offset)) * 0.5f;
            int decoded[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t codes = rd32_(packed, offset + 1 + 4 * i);
                decoded[i] = tab16(codes & 0x0f0f0f0fu, fp4);
                decoded[4 + i] = tab16((codes >> 4) & 0x0f0f0f0fu, fp4);
            }

            const CAS int * q8 = activation + (j * blocks + b) * q8_words;
#pragma unroll
            for (int c = 0; c < NC; c += 8) {
                if (c >= nr) break;   // expert rows are padded to eight
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const CAS int * column = q8 + (c + t) * stride;
                    int sum = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        sum = __builtin_amdgcn_sdot4(decoded[i], column[1 + i], sum, false);
                    const float dy = h2f_bits(uint32_t(column[0]) & 0xffffu);
                    acc[c + t] = fmaf(dw * dy, float(sum), acc[c + t]);
                }
            }
        }
    }
    const int row = blockIdx.x * 64 + lane;
    if (row >= rows) return;
#pragma unroll
    for (int c = 0; c < NC; c += 8) {
        if (c >= nr) break;
#pragma unroll
        for (int t = 0; t < 8; ++t)
            out[(int64_t(first) + c + t) * os + row] = acc[c + t];
    }
}

static int mxfp4_mmq_cols(const V4Layout & L, int default_cols) {
    static const bool enabled = [] {
        const char * value = getenv("G9_MMQ_MXFP4");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || tune_get(TUNE_MMQ_ON, L.type, L.N, L.K) == 0) return 0;
    const int cols = tune_get(TUNE_MMQ_NC, L.type, L.N, L.K);
    if (cols == 8 || cols == 16 || cols == 32 || cols == 64) return cols;
    return default_cols == 8 || default_cols == 32 || default_cols == 64 ? default_cols : 16;
}

template <int NC>
static void launch_mxfp4_mmq(const DevMat & W, const int2 * items, int n,
        const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t stream) {
    const V4Layout & L = W.L;
    for (int first = 0; first < n; first += 65535) {
        const dim3 grid(unsigned(L.n_rg), unsigned(std::min(65535, n - first)));
        k_mmq_mxfp4_items<NC><<<grid, 64, 0, stream>>>(W.d, L.mat_bytes, items + first,
            y, ys, out, os, int(L.N), int(L.nsb_full), L.rg_bytes);
    }
}

static bool mxfp4_mmq_items(const DevMat & W, int nc, const int2 * items, int n,
        const block_q8_1 * y, int64_t ys, float * out, int64_t os, hipStream_t stream) {
    switch (nc) {
        case 8:  launch_mxfp4_mmq<8>(W, items, n, y, ys, out, os, stream); break;
        case 16: launch_mxfp4_mmq<16>(W, items, n, y, ys, out, os, stream); break;
        case 32: launch_mxfp4_mmq<32>(W, items, n, y, ys, out, os, stream); break;
        case 64: launch_mxfp4_mmq<64>(W, items, n, y, ys, out, os, stream); break;
        default: return false;
    }
    static const bool logged = [nc] {
        const char * value = getenv("G9_MMQ_MXFP4_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "MXFP4 MoE prefill: launched MMQ (first tile width %d)\n", nc);
        return true;
    }();
    (void) logged;
    return true;
}
