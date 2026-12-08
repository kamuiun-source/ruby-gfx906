// Port the block-at-a-time V4 loads from mv_qwen4_k_down_v4.inc.
// Keep the original fused kernel's Q6_K block dot and FP32 sum order.
template <int Block>
static __device__ __forceinline__ float q4_moe_q6_block_v4(const uint8_t * base, int lane,
        const int * input, const int * sums) {
    constexpr int words = Q4K<GGML_TYPE_Q6_K>::W;
    constexpr int bytes = words * sizeof(uint32_t) / 2;
    constexpr int first = Block * bytes / 4;
    constexpr int end = ((Block + 1) * bytes + 3) / 4;
    constexpr int quads = words / 4;
    uint32_t packed[words];
#pragma unroll
    for (int q = first / 4; q < (end + 3) / 4 && q < quads; ++q) {
        const auto v = __builtin_nontemporal_load((const Q4G q4u4 *) (base + q * 1024) + lane);
        packed[4 * q] = v.x;
        packed[4 * q + 1] = v.y;
        packed[4 * q + 2] = v.z;
        packed[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int w = 4 * quads; w < end; ++w)
        packed[w] = __builtin_nontemporal_load((const Q4G uint32_t *) (base + quads * 1024 + (w - 4 * quads) * 256) + lane);

    return q6k_blk<words, Block * bytes>(packed, input, sums);
}

static __device__ __forceinline__ void q4_moe_q6_down_v4(const uint8_t * base, int lane,
        const int * input, const int * sums, float & result) {
    result += q4_moe_q6_block_v4<0>(base, lane, input, sums);
    result += q4_moe_q6_block_v4<1>(base, lane, input + 8 * 9, sums + 16);
}
