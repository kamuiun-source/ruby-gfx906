// V4 wave-uniform activation loads from mv_fast.inc. Keep the existing
// fused FFN's V4 weights and K-quant sub-block sums.
using Q4MoeScalarWord = int __attribute__((address_space(4)));

static __device__ __forceinline__ const Q4MoeScalarWord * q4_moe_scalar_input(
        const block_q8_1 * y) {
    return (const Q4MoeScalarWord *) y;
}

static __device__ __forceinline__ void q5k_sb_scalar(const uint8_t * weights, int lane,
        const Q4MoeScalarWord * input, const int * sums, float & out) {
    constexpr int words = Q4K<GGML_TYPE_Q5_K>::W;
    uint32_t packed[words];
    v4_words<words>(weights, lane, packed);
    out += q4k_blk<GGML_TYPE_Q5_K, words, 0>(packed, input, sums);
}
