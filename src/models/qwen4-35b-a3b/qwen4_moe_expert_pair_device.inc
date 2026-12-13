// Pair consecutive occurrences as in the MXFP4 gate/up kernel. A slot marked
// -2 is handled by the previous occurrence; -1 means it has no partner.
static __device__ __forceinline__ int moe_expert_pair(const int * ids, int slots, int slot) {
    const int lane = threadIdx.x % 64;
    const int expert = ids[slot];
    const unsigned long long matches = __ballot(lane < slots && ids[lane] == expert);
    const unsigned long long slot_bit = 1ULL << slot;
    if (__popcll(matches & (slot_bit - 1)) % 2 != 0) return -2;

    return __ffsll(matches & ~(slot_bit | (slot_bit - 1))) - 1;
}

// Each activation retains the same dot and split-K reduction as k_q4_gu.
template <ggml_type T>
static __device__ __forceinline__ void q4_moe_pair_gate_up(
        const uint8_t * gate, const uint8_t * up, size_t mat_bytes, size_t rg_bytes,
        int expert, int slot, int partner, int k, const block_q8_1 * input, block_q8_1 * hidden) {
    constexpr int blocks = Q4_E / 32, words = Q4K<T>::W;
    __shared__ int yi[2][blocks * 9], sums[2][blocks], half_sums[2][blocks * 2];
    __shared__ float partial[2][2][8][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const block_q8_1 * first = input + (slot / k) * blocks;
    const block_q8_1 * second = input + (partner / k) * blocks;
    q4_yload(first, blocks, yi[0], sums[0], half_sums[0]);
    q4_yload(second, blocks, yi[1], sums[1], half_sums[1]);
    const size_t base = size_t(expert) * mat_bytes + size_t(blockIdx.x) * rg_bytes;
    for (int projection = 0; projection < 2; ++projection) {
        float x = 0.0f, y = 0.0f;
        const uint8_t * weights = (projection == 0 ? gate : up) + base;
        for (int sb = wave; sb < Q4_E / 256; sb += 8) {
            uint32_t packed[words];
            v4_words<words>(weights + size_t(sb) * words * 256, lane, packed);
            if constexpr (T == GGML_TYPE_Q5_K) {
                const int part = __builtin_amdgcn_readfirstlane(sb);
                x += q4k_blk<T, words, 0>(packed, q4_moe_scalar_input(first + 8 * part), sums[0] + 8 * sb);
                y += q4k_blk<T, words, 0>(packed, q4_moe_scalar_input(second + 8 * part), sums[1] + 8 * sb);
            } else {
                x += q4k_blk<T, words, 0>(packed, yi[0] + 8 * 9 * sb, sums[0] + 8 * sb);
                y += q4k_blk<T, words, 0>(packed, yi[1] + 8 * 9 * sb, sums[1] + 8 * sb);
            }
        }
        partial[projection][0][wave][lane] = x;
        partial[projection][1][wave][lane] = y;
    }
    __syncthreads();
    if (wave < 2) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            g += partial[0][wave][i][lane];
            u += partial[1][wave][i][lane];
        }
        constexpr int hidden_blocks = 512 / 32;
        q8_1_store((g / (1.0f + expf(-g))) * u,
                hidden + (wave == 0 ? slot : partner) * hidden_blocks, blockIdx.x * 64 + lane);
    }
}
