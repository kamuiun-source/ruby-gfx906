// The packed verifier groups routed expert occurrences in the same order
// as qwen4_verify_groups_device.inc. Keep the K FFN reference dots in this
// translation unit (-ffp-contract=off); only the final weighted sum uses FMA.
namespace {

template<int Words>
static __device__ __forceinline__ void group_load(const uint8_t *tile, int lane, uint32_t *packed) {
    using Quad = uint32_t __attribute__((ext_vector_type(4)));
    using GlobalQuad = Quad __attribute__((address_space(1)));
    using GlobalWord = uint32_t __attribute__((address_space(1)));
#pragma unroll
    for (int j = 0; j < Words / 4; ++j) {
        const auto data = __builtin_nontemporal_load((const GlobalQuad *)(tile + j * 1024) + lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) packed[j * 4 + i] = data[i];
    }
#pragma unroll
    for (int i = Words / 4 * 4; i < Words; ++i)
        packed[i] = __builtin_nontemporal_load((const GlobalWord *)(tile + Words / 4 * 1024) + lane + (i % 4) * 64);
}

#include "mv_qwen4_k_gu_lds.inc"

// Three waves per matrix, exactly as fused_gate_up. Load each weight block
// once for all occurrences and accumulate one independent sum per token.
__global__ void __launch_bounds__(384) grouped_k_gate_up(
        const uint8_t *gate, const uint8_t *up, size_t matrix_bytes, size_t group_bytes,
        const Q4VerifyGroup *groups, const block_q8_1 *input, block_q8_1 *hidden) {
    const int slot = blockIdx.y, expert = groups[slot];
    Q4GroupRows group;
    if (!group.start(groups, 0, slot, expert)) return;
    constexpr int waves = 3, words = sizeof(block_q4_K) / 4;
    const int lane = threadIdx.x % wave_size, wave = threadIdx.x / wave_size;
    const auto *tile = (wave < waves ? gate : up) + expert * matrix_bytes + blockIdx.x * group_bytes;
    float acc[8] = {};
#pragma unroll 1
    for (int sb = wave % waves; sb < width / QK_K; sb += waves) {
        alignas(16) uint32_t packed[words];
        group_load<words>(tile + sb * words * 256, lane, packed);
        auto it = group;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!it.more()) break;
            const auto *y = input + (it.next() / picks) * (width / QK8) + sb * (QK_K / QK8);
            acc[i] += ordered_block<GGML_TYPE_Q4_K>(packed, y);
        }
    }
    __shared__ float partial[8][2 * waves][wave_size];
    auto it = group;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!it.more()) break;
        it.next();
        partial[i][wave][lane] = acc[i];
    }
    __syncthreads();
    // Spread the reductions over the six waves, one full wave per output tile.
    for (int i = 0; group.more(); ++i) {
        const int z = group.next();
        if (wave != i % (2 * waves)) continue;
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int w = 0; w < waves; ++w) {
            g += partial[i][w][lane];
            u += partial[i][waves + w][lane];
        }
        store_swiglu(g, u, hidden + z * (hidden_width / QK8) + blockIdx.x * 2, lane);
    }
}

template<ggml_type T>
__global__ void __launch_bounds__(64) grouped_k_down(
        const uint8_t *down, size_t matrix_bytes, size_t group_bytes,
        const Q4VerifyGroup *groups, const block_q8_1 *hidden, float *routed) {
    const int z = blockIdx.y, expert = groups[z], lane = threadIdx.x;
    Q4GroupRows group;
    if (!group.start(groups, 0, z, expert)) return;
    const auto *tile = down + expert * matrix_bytes + blockIdx.x * group_bytes;
    // Q4_K has two separately packed 256-element superblocks. Q6_K
    // interleaves two 210-byte blocks in one 105-word superblock.
    constexpr int words = T == GGML_TYPE_Q4_K ? 2 * sizeof(block_q4_K) / 4 : 2 * sizeof(block_q6_K) / 4;
    alignas(16) uint32_t packed[words + 1];
    group_load<words>(tile, lane, packed);
    packed[words] = 0;
#pragma unroll 1
    while (group.more()) {
        const int row = group.next();
        const auto *y = hidden + row * (hidden_width / QK8);
        float acc = 0.0f;
        if constexpr (T == GGML_TYPE_Q4_K) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                acc += 0.0f + ordered_block<T>(packed + i * words / 2, y + i * (QK_K / QK8));
        } else {
            using Index = std::make_index_sequence<(sizeof(block_q6_K) + 3) / 4>;
            acc += qwen4_q6_down_dot<0>(packed, y, Index{});
            acc += qwen4_q6_down_dot<1>(packed, y + (QK_K / QK8), Index{});
            acc = 0.0f + acc;
        }
        routed[row * width + blockIdx.x * wave_size + lane] = acc;
    }
}

// The shared expert is ROW, not v4. Use its original chunk reduction and
// combine routed partials by expert rank, independent of the group order.
template<ggml_type T>
__global__ void __launch_bounds__(512) grouped_k_sum(const float *routed, const float *weights,
        const float *shared_gate, const uint8_t *shared_down, size_t shared_bytes,
        const block_q8_1 *shared_hidden, float *out) {
    const int token = blockIdx.y, base = blockIdx.x * wave_size;
    const int lane = threadIdx.x % wave_size, rank = threadIdx.x / wave_size;
    __shared__ float shared[wave_size], partial[picks][wave_size];
    partial[rank][lane] = routed[(token * picks + rank) * width + base + lane];
    shared_down_tile<T>(shared_down + base * shared_bytes, shared_bytes,
                        shared_hidden + token * (hidden_width / QK8), shared);
    __syncthreads();
    if (rank == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < picks; ++k)
            sum = fmaf(weights[token * picks + k], partial[k][lane], sum);
        out[token * width + base + lane] = fmaf(shared[lane], shared_gate[token], sum);
    }
}

#include "mv_qwen4_k_down_groups.inc"

} // namespace

void qwen4_k_group_ffn(const DevMat &gate, const DevMat &up, const DevMat &down,
        const DevMat &sg, const DevMat &su, const DevMat &sd, const Q4VerifyGroup *groups, const int *ids,
        const float *weights, const float *shared_gate, const void *input, void *hidden,
        void *shared_hidden, float *routed, float *out, int nt, hipStream_t stream) {
    const auto *x = static_cast<const block_q8_1 *>(input);
    auto *hq = static_cast<block_q8_1 *>(hidden), *shq = static_cast<block_q8_1 *>(shared_hidden);
    if (!try_grouped_k_gu_lds(gate, up, sg, su, groups, x, hq, shq, nt, stream)) {
        grouped_k_gate_up<<<dim3(hidden_width / wave_size, nt * picks), 384, 0, stream>>>(
            gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, groups, x, hq);
        fused_shared_gate_up<<<dim3(hidden_width / 32, nt), 512, 0, stream>>>(
            sg.d, su.d, sg.L.row_bytes, x, shq);
    }
    if (try_qwen4_q4_group_down(down, sd, groups, ids, weights, shared_gate, hq, shq,
                                 routed, out, nt, stream)) return;
    const auto launch = [&](auto type) {
        constexpr auto T = decltype(type)::value;
        grouped_k_down<T><<<dim3(width / wave_size, nt * picks), wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, groups, hq, routed);
        grouped_k_sum<T><<<dim3(width / wave_size, nt), 512, 0, stream>>>(
            routed, weights, shared_gate, sd.d, sd.L.row_bytes, shq, out);
        static const int hit = fprintf(stderr, "Qwen4 K FFN: shared gate/up and down groups (ROW shared, Q%d_K down, nt=%d)\n",
                                       T == GGML_TYPE_Q4_K ? 4 : 6, nt);
        (void)hit;
    };
    if (down.L.type == GGML_TYPE_Q4_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
}
