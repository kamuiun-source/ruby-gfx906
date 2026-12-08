// Port the partial V4 loads and byte reads used in mv_fast.inc. Align each
// 210-byte block separately before handing it to the original Q6_K dot.
static __device__ __forceinline__ uint32_t qwen4_q6_v4_read32(const uint32_t * words, int offset) {
    return offset % 4 == 0 ? words[offset / 4]
        : __builtin_amdgcn_alignbyte(words[offset / 4 + 1], words[offset / 4], offset % 4);
}

template <int Block, size_t... Word>
static __device__ __forceinline__ float qwen4_q6_down_dot(const uint32_t * packed,
        const block_q8_1 * input, std::index_sequence<Word...>) {
    constexpr int bs = sizeof(block_q6_K);
    alignas(16) const uint32_t block[] = {qwen4_q6_v4_read32(packed, Block * bs + 4 * Word)...};
    return ordered_block<GGML_TYPE_Q6_K>(block, input);
}

template <int Block>
static __device__ __forceinline__ float qwen4_q6_down_block(const uint8_t * sb, const block_q8_1 * input, int lane) {
    constexpr int bs = sizeof(block_q6_K);
    constexpr int words = 2 * bs / sizeof(uint32_t);
    constexpr int lo = Block * bs / 4;
    constexpr int hi = ((Block + 1) * bs + 3) / 4;
    constexpr int quads = words / 4;
    using Quad = uint32_t __attribute__((ext_vector_type(4)));
    using GlobalQuad = Quad __attribute__((address_space(1)));
    using GlobalWord = uint32_t __attribute__((address_space(1)));
    uint32_t packed[words + 1];
#pragma unroll
    for (int q = lo / 4; q <= (hi - 1) / 4 && q < quads; ++q) {
        const auto v = __builtin_nontemporal_load((const GlobalQuad *) (sb + q * 1024) + lane);
        packed[4 * q + 0] = v.x; packed[4 * q + 1] = v.y;
        packed[4 * q + 2] = v.z; packed[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * quads > lo ? 4 * quads : lo; w < hi; ++w)
        packed[w] = __builtin_nontemporal_load((const GlobalWord *) (sb + quads * 1024 + (w - 4 * quads) * 256) + lane);
    if constexpr (hi == words) packed[words] = 0;
    return qwen4_q6_down_dot<Block>(packed, input + Block * (QK_K / QK8), std::make_index_sequence<(bs + 3) / 4>{});
}

static __device__ __forceinline__ float qwen4_q6_down_v4(const uint8_t * sb, const block_q8_1 * input, int lane) {
    float acc = 0.0f;
    acc += qwen4_q6_down_block<0>(sb, input, lane);
    acc += qwen4_q6_down_block<1>(sb, input, lane);
    return 0.0f + acc;
}
