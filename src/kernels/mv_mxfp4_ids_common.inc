// Shared arithmetic for the grouped MXFP4 gate/up and down matvecs.
// Each wave handles 64 output rows and a slice of K. Keep the generic
// split-K reduction and its two scaled partial dots per FP4 block.
static __device__ __forceinline__ float mxfp4_ids_dot(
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

static __device__ __forceinline__ void mxfp4_ids_body(const uint8_t * base,
        const CAS int * q8, float * out, int rows, int nsb) {
    constexpr int block_bytes = sizeof(block_mxfp4);
    constexpr int blocks = g_of(block_bytes);
    constexpr int words = blocks * block_bytes / sizeof(uint32_t);
    constexpr int q8_words = sizeof(block_q8_1) / sizeof(int);
    static_assert(block_bytes == 17 && blocks == 4 && QK_MXFP4 == QK8_1);

    const int lane = threadIdx.x % 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int waves = blockDim.x / 64;
    float acc = 0.0f;

    for (int j = wave; j < nsb; j += waves) {
        uint32_t packed[words];
        mmq_load<words>(base + size_t(j) * words * 256, lane, packed);
#pragma unroll
        for (int b = 0; b < blocks; ++b)
            acc += mxfp4_ids_dot(packed, b * block_bytes, q8 + (j * blocks + b) * q8_words);
    }

    extern __shared__ float partial[];
    partial[threadIdx.x] = acc;
    __syncthreads();
    const int row = blockIdx.x * 64 + lane;
    if (wave == 0 && row < rows) {
        float sum = 0.0f;
        for (int w = 0; w < waves; ++w) sum += partial[w * 64 + lane];
        out[row] = sum;
    }
}
