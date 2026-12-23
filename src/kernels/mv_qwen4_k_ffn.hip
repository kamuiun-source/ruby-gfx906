#include "common.cuh"
#include "vecdotq.cuh"
#include "mv_qwen4_k_ffn.h"
#include "mv_qwen4_row_nt6.h"
#include "mv_qwen4_ssm_lora.h"

#include <cstdio>
#include <type_traits>
#include <utility>

namespace g9 {
namespace {

constexpr int width = 2048;
constexpr int hidden_width = 512;
constexpr int picks = 8;
constexpr int wave_size = 64;

template <ggml_type T>
static __device__ __forceinline__ float ordered_block(const void * weights, const block_q8_1 * y) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < ggml_cuda_type_traits<T>::qi; i += 2) {
        if constexpr (T == GGML_TYPE_Q4_K) acc += vec_dot_q4_K_q8_1(weights, y, 0, i);
        else acc += vec_dot_q6_K_q8_1(weights, y, 0, i);
    }
    return acc;
}

// Read the v4 layout and keep the same superblock partition and partial sums
// as mv_q8_body. This translation unit also uses -ffp-contract=off.
template <ggml_type T, int K>
static __device__ __forceinline__ float ordered_partial(const uint8_t * base, const block_q8_1 * y,
                                                         int first, int waves, int lane) {
    constexpr int bytes = T == GGML_TYPE_Q4_K ? sizeof(block_q4_K) : sizeof(block_q6_K);
    constexpr int group = T == GGML_TYPE_Q4_K ? 1 : 2;
    constexpr int words = group * bytes / sizeof(uint32_t);
    using quad = uint32_t __attribute__((ext_vector_type(4)));
    using global_quad = quad __attribute__((address_space(1)));
    using global_word = uint32_t __attribute__((address_space(1)));
    float acc = 0.0f;
    for (int j = first; j < K / (256 * group); j += waves) {
        const auto * sb = base + j * words * 256;
        alignas(16) uint32_t packed[words];
#pragma unroll
        for (int q = 0; q < words / 4; ++q) {
            const auto data = __builtin_nontemporal_load((const global_quad *)(sb + q * 1024) + lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) packed[q * 4 + i] = data[i];
        }
#pragma unroll
        for (int i = words / 4 * 4; i < words; ++i)
            packed[i] = __builtin_nontemporal_load((const global_word *)(sb + words / 4 * 1024) + lane + (i % 4) * 64);
#pragma unroll
        for (int b = 0; b < group; ++b)
            acc += ordered_block<T>((const uint8_t *)packed + b * bytes, y + (j * group + b) * 8);
    }
    return acc;
}

// Same Q8_1 rounding and half2 fields as q8_1_store in the reference SwiGLU.
static __device__ __forceinline__ void store_swiglu(float g, float u, block_q8_1 * out, int lane) {
    const float v = (g / (1.0f + expf(-g))) * u;
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
    int sum = q;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset, 32);
    out[lane / 32].qs[lane % 32] = q;
    if (lane % 32 == 0) out[lane / 32].ds = make_half2(d, d * sum);
}

#include "mv_qwen4_k_shared.inc"
#include "mv_qwen4_k_gate_up_sload.inc"

template <bool ScalarLoads = false>

__global__ void __launch_bounds__(512) fused_gate_up(const uint8_t * gate, const uint8_t * up, size_t matrix_bytes,
        size_t group_bytes, const int * ids, const block_q8_1 * input, block_q8_1 * hidden) {
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % wave_size;
    const int wave = threadIdx.x / wave_size;
    const int waves = blockDim.x / (2 * wave_size);
    const bool is_up = wave >= waves;
    const size_t offset = size_t(ids[slot]) * matrix_bytes + blockIdx.x * group_bytes;
    const auto * token_input = input + (slot / picks) * (width / QK8);
    const auto * tile = (is_up ? up : gate) + offset;
    const int first = wave - (is_up ? waves : 0);
    extern __shared__ float partial[];
    if constexpr (ScalarLoads) {
        partial[threadIdx.x] = qwen4_q4_scalar_partial<width>(tile, token_input, __builtin_amdgcn_readfirstlane(first), waves, lane);
    } else {
        const auto * y = reinterpret_cast<const uint32_t *>(token_input);
        __shared__ block_q8_1 local[width / QK8];
        auto * data = reinterpret_cast<uint32_t *>(local);
        for (int i = threadIdx.x; i < width / QK8 * sizeof(block_q8_1) / sizeof(uint32_t); i += blockDim.x)
            data[i] = y[i];
        __syncthreads();
        partial[threadIdx.x] = ordered_partial<GGML_TYPE_Q4_K, width>(tile, local, first, waves, lane);
    }
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
        for (int w = 0; w < waves; ++w) {
            g += partial[w * wave_size + lane];
            u += partial[(waves + w) * wave_size + lane];
        }
        store_swiglu(g, u, hidden + slot * (hidden_width / QK8) + blockIdx.x * 2, lane);
    }
}

#include "mv_qwen4_k_down_v4.inc"
#include "mv_qwen4_k_down_sload.inc"

template <ggml_type T, bool V4BlockLoads = false>
__global__ void __launch_bounds__(512) fused_down_sum(const uint8_t * down, size_t matrix_bytes,
        size_t group_bytes, const int * ids, const float * weights, const float * shared_gate,
        const block_q8_1 * hidden, const uint8_t * shared_down, size_t shared_bytes,
        const block_q8_1 * shared_hidden, int waves, float * out) {
    const int token = blockIdx.y, slot = threadIdx.x / wave_size;
    const int lane = threadIdx.x % wave_size, row = blockIdx.x * wave_size + lane;
    const int z = token * picks + slot;
    const auto * y = hidden + z * (hidden_width / QK8);
    const auto * w = down + size_t(ids[z]) * matrix_bytes + blockIdx.x * group_bytes;
    float acc = 0.0f;
    // One wave per expert. Add each reference split-K partial in the same
    // order even when the reference used multiple waves per expert.
    if constexpr (V4BlockLoads && T == GGML_TYPE_Q6_K) acc = qwen4_q6_down_v4(w, y, lane);
    else if constexpr (V4BlockLoads) acc = qwen4_q4_down_scalar(w, y, lane);
    else for (int k = 0; k < waves; ++k)
        acc += ordered_partial<T, hidden_width>(w, y, k, waves, lane);
    __shared__ float partial[picks][wave_size];
    __shared__ float shared[wave_size];
    partial[slot][lane] = acc;
    shared_down_tile<T>(shared_down + (row - lane) * shared_bytes, shared_bytes,
                        shared_hidden + token * (hidden_width / QK8), shared);
    __syncthreads();
    if (slot == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < picks; ++k)
            sum = fmaf(weights[token * picks + k], partial[k][lane], sum);
        out[token * width + row] = fmaf(shared[lane], shared_gate[token], sum);
    }
}

} // namespace

void qwen4_k_gate_up(const DevMat & gate, const DevMat & up, const int * ids,
                    const DevMat & shared_gate, const DevMat & shared_up, const void * input,
                    void * hidden, void * shared_hidden, int nt, int waves, hipStream_t stream) {
    const int threads = 2 * wave_size * waves;
    const dim3 grid(hidden_width / wave_size, nt * picks);
    if (qwen4_q4_gate_scalar_enabled(nt))
        fused_gate_up<true><<<grid, threads, threads * sizeof(float), stream>>>(
            gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, ids, static_cast<const block_q8_1 *>(input),
            static_cast<block_q8_1 *>(hidden));
    else
        fused_gate_up<><<<grid, threads, threads * sizeof(float), stream>>>(
            gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, ids, static_cast<const block_q8_1 *>(input),
            static_cast<block_q8_1 *>(hidden));
    fused_shared_gate_up<<<dim3(hidden_width / 32, nt), 512, 0, stream>>>(
        shared_gate.d, shared_up.d, shared_gate.L.row_bytes, static_cast<const block_q8_1 *>(input),
        static_cast<block_q8_1 *>(shared_hidden));
}

void qwen4_k_down_sum(const DevMat & down, const int * ids, const float * weights,
                      const float * shared_gate, const DevMat & shared_down, const void * hidden, const void * shared_hidden,
                      float * output, int nt, int waves, hipStream_t stream) {
    const dim3 grid(width / wave_size, nt);
    auto * y = static_cast<const block_q8_1 *>(hidden);
    auto * sy = static_cast<const block_q8_1 *>(shared_hidden);
    if (down.L.type == GGML_TYPE_Q4_K && qwen4_q4_down_scalar_enabled(nt, waves))
        fused_down_sum<GGML_TYPE_Q4_K, true><<<grid, picks * wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, weights, shared_gate, y, shared_down.d, shared_down.L.row_bytes, sy, waves, output);
    else if (down.L.type == GGML_TYPE_Q4_K)
        fused_down_sum<GGML_TYPE_Q4_K><<<grid, picks * wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, weights, shared_gate, y, shared_down.d, shared_down.L.row_bytes, sy, waves, output);
    else if (nt == 6 && waves == 1)
        fused_down_sum<GGML_TYPE_Q6_K, true><<<grid, picks * wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, weights, shared_gate, y, shared_down.d, shared_down.L.row_bytes, sy, waves, output);
    else
        fused_down_sum<GGML_TYPE_Q6_K><<<grid, picks * wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, weights, shared_gate, y, shared_down.d, shared_down.L.row_bytes, sy, waves, output);
}

#include "mv_qwen4_k_groups.inc"
#include "mv_qwen4_ssm_lora.inc"
#include "mv_qwen4_row_nt6.inc"

} // namespace g9
