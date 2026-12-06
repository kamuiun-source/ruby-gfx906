// Opt-in grouped gate/up matvec for full MXFP4 v4 superblocks.
//
// Each wave handles 64 output rows and a slice of K. Keep the generic
// kernel's split-K reduction and its two scaled partial dots per FP4 block.
static __device__ __forceinline__ float mxfp4_gate_up_dot(
        const uint32_t * words, int offset, const CAS int * q8) {
    int first = 0;
    int second = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 lo = get_int_from_table_16(rd32_(words, offset + 1 + i * 4), kvalues_mxfp4);
        const int2 hi = get_int_from_table_16(rd32_(words, offset + 9 + i * 4), kvalues_mxfp4);
        first = __builtin_amdgcn_sdot4(lo.x, q8[1 + i], first, false);
        first = __builtin_amdgcn_sdot4(lo.y, q8[5 + i], first, false);
        second = __builtin_amdgcn_sdot4(hi.x, q8[3 + i], second, false);
        second = __builtin_amdgcn_sdot4(hi.y, q8[7 + i], second, false);
    }
    const float dy = h2f_bits(uint32_t(q8[0]) & 0xffffu);
    const float d = ggml_cuda_e8m0_to_fp32(rd8_(words, offset)) * 0.5f * dy;
    return d * float(first) + d * float(second);
}

__global__ void __launch_bounds__(512)
k_mv_mxfp4_gate_up(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
        size_t mat_bytes, const int * __restrict__ ids, int nz,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ gate_out,
        float * __restrict__ up_out, int64_t os, int rows, int nsb, size_t rg_bytes) {
    constexpr int block_bytes = sizeof(block_mxfp4);
    constexpr int blocks = g_of(block_bytes);
    constexpr int words = blocks * block_bytes / sizeof(uint32_t);
    constexpr int q8_words = sizeof(block_q8_1) / sizeof(int);
    static_assert(block_bytes == 17 && blocks == 4 && QK_MXFP4 == QK8_1);

    const bool is_up = blockIdx.z >= unsigned(nz);
    const int slot = blockIdx.z - (is_up ? nz : 0);
    const uint8_t * base = (is_up ? up : gate) + size_t(ids[slot]) * mat_bytes + blockIdx.x * rg_bytes;
    const CAS int * q8 = (const CAS int *) (y + slot * ys);
    const int lane = threadIdx.x % 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int waves = blockDim.x / 64;
    float acc = 0.0f;

    for (int j = wave; j < nsb; j += waves) {
        uint32_t packed[words];
        mmq_load<words>(base + size_t(j) * words * 256, lane, packed);
#pragma unroll
        for (int b = 0; b < blocks; ++b)
            acc += mxfp4_gate_up_dot(packed, b * block_bytes, q8 + (j * blocks + b) * q8_words);
    }

    extern __shared__ float partial[];
    partial[threadIdx.x] = acc;
    __syncthreads();
    const int row = blockIdx.x * 64 + lane;
    if (wave == 0 && row < rows) {
        float sum = 0.0f;
        for (int w = 0; w < waves; ++w) sum += partial[w * 64 + lane];
        (is_up ? up_out : gate_out)[slot * os + row] = sum;
    }
}

static bool mxfp4_gate_up(const DevMat & A, const DevMat & B, const int * ids, int nz,
        const block_q8_1 * y, int64_t ys, float * oa, float * ob, int64_t os, int waves,
        hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_MXFP4_GATE_UP");
        return value && strcmp(value, "1") == 0;
    }();
    const V4Layout & L = A.L;
    if (!enabled || g_generic || L.type != GGML_TYPE_MXFP4 || L.rem != 0 || B.L.rem != 0) return false;
    const dim3 grid(unsigned(L.n_rg), 1, unsigned(2 * nz));
    k_mv_mxfp4_gate_up<<<grid, 64 * waves, 64 * waves * sizeof(float), stream>>>(
        A.d, B.d, L.mat_bytes, ids, nz, y, ys, oa, ob, os, int(L.N), int(L.nsb_full), L.rg_bytes);

    static const bool logged = [] {
        const char * value = getenv("G9_MXFP4_GATE_UP_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "MXFP4 MoE: launched specialized gate/up\n");
        return true;
    }();
    (void) logged;
    return true;
}
