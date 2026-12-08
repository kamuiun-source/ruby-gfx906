// Use the uniform Q8_1 scalar loads from mv_fast.inc with the existing
// Q4_K MMVQ dot, preserving the sub-block and split-K accumulation order.
using Qwen4ScalarWord = int __attribute__((address_space(4)));

static __device__ __forceinline__ float qwen4_q4_scalar_dot(
        const uint32_t * packed, const Qwen4ScalarWord * input) {
    half2 dm;
    __builtin_memcpy(&dm, packed, sizeof(dm));
    float acc = 0.0f;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint32_t low_scales = (packed[1] >> (16 * (pair % 2))) & 0xffffu;
        const uint32_t low_mins = (packed[2] >> (16 * (pair % 2))) & 0xffffu;
        const uint32_t high = (packed[3] >> (16 * (pair % 2))) & 0xffffu;
        const uint16_t aux[] = {
            uint16_t(pair < 2 ? low_scales & 0x3f3f : (high & 0x0f0f) | ((low_scales & 0xc0c0) >> 2)),
            uint16_t(pair < 2 ? low_mins & 0x3f3f : ((high >> 4) & 0x0f0f) | ((low_mins & 0xc0c0) >> 2)),
        };
        const auto * scales = reinterpret_cast<const uint8_t *>(aux);
        const auto * a = input + (2 * pair) * (sizeof(block_q8_1) / sizeof(int));
        const auto * b = a + sizeof(block_q8_1) / sizeof(int);
        const float d8[] = {qwen4_k_row::fk::h2f_lo(a[0]), qwen4_k_row::fk::h2f_lo(b[0])};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v[] = {int(packed[4 + 8 * pair + i]), int(packed[8 + 8 * pair + i])};
            const int u[] = {a[1 + i], a[5 + i], b[1 + i], b[5 + i]};
            acc += vec_dot_q4_K_q8_1_impl_vmmq(v, u, scales, scales + 2, dm, d8);
        }
    }
    return acc;
}

template <int K>
static __device__ __forceinline__ float qwen4_q4_scalar_partial(const uint8_t * base,
        const block_q8_1 * input, int first, int waves, int lane) {
    using Quad = uint32_t __attribute__((ext_vector_type(4)));
    using GlobalQuad = Quad __attribute__((address_space(1)));
    constexpr int words = sizeof(block_q4_K) / sizeof(uint32_t);
    const auto * y = (const Qwen4ScalarWord *)input;
    float acc = 0.0f;
    for (int j = first; j < K / QK_K; j += waves) {
        const auto * tile = base + j * words * 256;
        alignas(16) uint32_t packed[words];
#pragma unroll
        for (int q = 0; q < words / 4; ++q) {
            const auto data = __builtin_nontemporal_load((const GlobalQuad *)(tile + q * 1024) + lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) packed[q * 4 + i] = data[i];
        }
        acc += qwen4_q4_scalar_dot(packed, y + j * (QK_K / QK8) * (sizeof(block_q8_1) / sizeof(int)));
    }
    return acc;
}

static bool qwen4_q4_gate_scalar_enabled(int tokens) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_GATE_UP_SLOAD");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled && tokens == 6;
}
