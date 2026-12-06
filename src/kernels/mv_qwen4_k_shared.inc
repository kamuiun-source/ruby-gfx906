// Reuse the ROW matvec's chunk decoders and floating-point arithmetic.
namespace qwen4_k_row {
#include "mv_row.inc"
}
namespace row_ops = qwen4_k_row::fk;

template <ggml_type T>
static __device__ __forceinline__ float shared_row_chunk(const uint8_t * weights, int chunk,
                                                         const typename row_ops::kq<T>::Y & y) {
    using Q = row_ops::kq<T>;
    using Load = row_ops::kq2<T>;
    typename Load::Wr words;
    typename Q::W full;
    typename Q::S scale;
    Load::load(weights + (chunk / 8) * Q::BS, chunk % 8, words);
    Load::full(words, (threadIdx.x % 64) & ~7, chunk % 8, full);
    Q::prep(full, chunk % 8, scale);
    return Q::dot(full, scale, y, chunk % 8);
}

// The reference spreads a 2048-wide ROW projection across 64 lanes.
// Eight waves compute 32 output rows, then one half-wave packs the SwiGLU.
__global__ void __launch_bounds__(512) fused_shared_gate_up(const uint8_t * gate, const uint8_t * up,
        size_t row_bytes, const block_q8_1 * input, block_q8_1 * hidden) {
    constexpr int per_wave = 4, tile = 32;
    const int token = blockIdx.y, lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const auto * y = input + token * (width / QK8);
    row_ops::kq<GGML_TYPE_Q4_K>::Y act;
    row_ops::kq<GGML_TYPE_Q4_K>::load_y(y + (lane / 8) * 8, lane % 8, act);
    const int row = blockIdx.x * tile + wave * per_wave;
    float partial[2 * per_wave];
#pragma unroll
    for (int r = 0; r < per_wave; ++r) {
        const auto off = (row + r) * row_bytes;
        partial[r] = 0.0f + shared_row_chunk<GGML_TYPE_Q4_K>(gate + off, lane, act);
        partial[r + per_wave] = 0.0f + shared_row_chunk<GGML_TYPE_Q4_K>(up + off, lane, act);
    }
    int index = 0;
    row_ops::rs_red<2 * per_wave, 32>::go(partial, lane, index);
    __shared__ float gates[tile], ups[tile];
    if (lane % 8 == 0) {
        const int row_local = wave * per_wave + index % per_wave;
        if (index < per_wave) gates[row_local] = 0.0f + partial[0];
        else ups[row_local] = 0.0f + partial[0];
    }
    __syncthreads();
    if (threadIdx.x < tile)
        store_swiglu(gates[threadIdx.x], ups[threadIdx.x],
                     hidden + token * (hidden_width / QK8) + blockIdx.x, threadIdx.x);
}

template <ggml_type T>
static __device__ __forceinline__ void shared_down_tile(const uint8_t * weights, size_t row_bytes,
        const block_q8_1 * hidden, float * shared) {
    // A 512-wide ROW projection has 16 live chunks. The ROW kernel's 64-lane
    // reduction starts with two zero-padding adds before these four rounds.
    const int chunk = threadIdx.x % 16;
    const int r = threadIdx.x / 16;
    typename row_ops::kq<T>::Y act;
    row_ops::kq<T>::load_y(hidden + (chunk / 8) * 8, chunk % 8, act);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int i = r + half * 32;
        float a = 0.0f + shared_row_chunk<T>(weights + i * row_bytes, chunk, act);
        a = a + 0.0f;
        a = a + 0.0f;
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            a += __shfl_xor(a, offset, 16);
        if (chunk == 0) shared[i] = 0.0f + a;
    }
}
