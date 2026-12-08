#include "ruby-dflash2-q8-head.cuh"

#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP)
namespace {

constexpr int head_width = 2048;
constexpr int head_vocab = 248320;
constexpr int head_blocks = head_width / QK8_0;
constexpr int wave_size = 64;
constexpr int rows_per_pair = 2;
constexpr int pairs_per_group = 2;
constexpr size_t weight_blocks = size_t(head_vocab) * head_blocks;
constexpr size_t quants_bytes = weight_blocks * QK8_0;
constexpr size_t packed_bytes = quants_bytes + weight_blocks * sizeof(half);

bool enabled() {
    static const bool active = [] {
        const char * value = std::getenv("G9_DFLASH2_Q8_HEAD");
        return value && std::strcmp(value, "1") == 0;
    }();
    return active;
}

bool is_q8_head(const ggml_tensor * weights) {
    return weights->type == GGML_TYPE_Q8_0 && weights->ne[0] == head_width &&
           weights->ne[1] == head_vocab && ggml_is_matrix(weights) && ggml_is_contiguous(weights) &&
           std::strcmp(weights->name, "output.weight") == 0;
}

// Keep the quant bytes, but store their scales separately so every
// eight-byte pair of integer quads can be loaded at its natural alignment.
__global__ void pack_head(const block_q8_0 * __restrict__ source, int2 * __restrict__ quants,
                          half * __restrict__ scales) {
    constexpr int words_per_block = QK8_0 / sizeof(int2);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int block = i / words_per_block;
    const int word = i % words_per_block;
    if (block >= weight_blocks) return;
    const auto & w = source[block];
    quants[i] = make_int2(get_int_b2(w.qs, word * 2), get_int_b2(w.qs, word * 2 + 1));
    if (!word) scales[block] = w.d;
}

// A workgroup contains independent output pairs. Each pair retains
// MMVQ's lane-to-weight mapping and reduction order. Two integer quads
// and the FP16 scale of each weight block are reused across all tokens.
template <int NT, int Waves>
__global__ void __launch_bounds__(pairs_per_group * Waves * wave_size)
ruby_dflash2_q8_head(const int2 * __restrict__ quants, const half * __restrict__ scales,
                    const block_q8_1 * __restrict__ input, float * __restrict__ output) {
    constexpr int lanes_per_weight = QI8_0 / VDR_Q8_0_Q8_1_MMVQ;
    const int lane = threadIdx.x % wave_size;
    const int wave = threadIdx.x / wave_size % Waves;
    const int pair = threadIdx.x / (wave_size * Waves);
    const int row = (blockIdx.x * pairs_per_group + pair) * rows_per_pair;
    const int word = VDR_Q8_0_Q8_1_MMVQ * (lane % lanes_per_weight);
    float sum[NT][rows_per_pair] = {};

    for (int k = (wave * wave_size + lane) / lanes_per_weight; k < head_blocks;
         k += Waves * wave_size / lanes_per_weight) {
        int2 wq[rows_per_pair];
        float ws[rows_per_pair];
#pragma unroll
        for (int r = 0; r < rows_per_pair; ++r) {
            const int block = (row + r) * head_blocks + k;
            wq[r] = quants[block * lanes_per_weight + word / 2];
            ws[r] = scales[block];
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const block_q8_1 & y = input[t * head_blocks + k];
            const int lo = get_int_b4(y.qs, word), hi = get_int_b4(y.qs, word + 1);
            const float scale = __low2half(y.ds);
#pragma unroll
            for (int r = 0; r < rows_per_pair; ++r) {
                const int dot = ggml_cuda_dp4a(wq[r].y, hi, ggml_cuda_dp4a(wq[r].x, lo, 0));
                sum[t][r] += ws[r] * scale * float(dot);
            }
        }
    }

    if constexpr (Waves == 2) {
        __shared__ float upper[pairs_per_group][NT][rows_per_pair][wave_size];
        if (wave == 1) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int r = 0; r < rows_per_pair; ++r)
                    upper[pair][t][r][lane] = sum[t][r];
        }
        __syncthreads();
        if (wave == 1) return;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < rows_per_pair; ++r)
                sum[t][r] += upper[pair][t][r][lane];
    }

#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int r = 0; r < rows_per_pair; ++r) {
            const float value = warp_reduce_sum<wave_size>(sum[t][r]);
            if (lane == r) output[t * head_vocab + row + r] = value;
        }
}

template <int NT>
void launch_head(const ggml_tensor * weights, const block_q8_1 * input, ggml_tensor * output,
                 cudaStream_t stream) {
    // The gfx906 MMVQ reference uses two waves for 2–4 rows and one for 5–6.
    constexpr int waves = NT <= 4 ? 2 : 1;
    static_assert(head_vocab % (pairs_per_group * rows_per_pair) == 0);
    ruby_dflash2_q8_head<NT, waves><<<head_vocab / (pairs_per_group * rows_per_pair),
                                     pairs_per_group * waves * wave_size, 0, stream>>>(
        static_cast<const int2 *>(weights->extra),
        reinterpret_cast<const half *>(static_cast<const char *>(weights->extra) + quants_bytes),
        input, static_cast<float *>(output->data));
}

} // namespace
#endif

void * ruby_prepare_dflash2_q8_head(ggml_tensor * weights) {
#if defined(GGML_USE_HIP)
    if (!enabled() || !is_q8_head(weights) || weights->extra || !weights->buffer ||
        ggml_backend_buffer_is_host(weights->buffer) ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_VEGA20) return nullptr;

    void * packed = nullptr;
    if (cudaMalloc(&packed, packed_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "DFlash2: insufficient VRAM for packed Q8_0 output projection\n");
        return nullptr;
    }
    constexpr int threads = 256;
    constexpr size_t words = quants_bytes / sizeof(int2);
    pack_head<<<(words + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
        static_cast<const block_q8_0 *>(weights->data), static_cast<int2 *>(packed),
        reinterpret_cast<half *>(static_cast<char *>(packed) + quants_bytes));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    weights->extra = packed;
    return packed;
#else
    (void) weights;
    return nullptr;
#endif
}

bool ruby_try_dflash2_q8_head(ggml_backend_cuda_context & ctx, const ggml_tensor * weights,
                             const ggml_tensor * input, ggml_tensor * output) {
#if defined(GGML_USE_HIP)
    if (!enabled() || !is_q8_head(weights) || !weights->extra ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(weights) || !ggml_is_matrix(input) || !ggml_is_matrix(output) ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(input) || !ggml_is_contiguous(output) ||
        input->ne[1] < 2 || input->ne[1] > 6 ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_VEGA20) return false;

    const int tokens = int(input->ne[1]);
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> quantized(ctx.pool(), tokens * head_blocks);
    quantize_row_q8_1_cuda(static_cast<const float *>(input->data), quantized.get(), head_width,
                           input->nb[1] / sizeof(float), input->nb[2] / sizeof(float),
                           input->nb[3] / sizeof(float), head_width, tokens, 1, 1, stream);
    switch (tokens) {
        case 2: launch_head<2>(weights, quantized.get(), output, stream); break;
        case 3: launch_head<3>(weights, quantized.get(), output, stream); break;
        case 4: launch_head<4>(weights, quantized.get(), output, stream); break;
        case 5: launch_head<5>(weights, quantized.get(), output, stream); break;
        case 6: launch_head<6>(weights, quantized.get(), output, stream); break;
    }
    static const bool logged = [] {
        std::fprintf(stderr, "DFlash2: launched gfx906 Q8_0 output projection\n");
        return true;
    }();
    (void) logged;
    return true;
#else
    (void) ctx;
    (void) weights;
    (void) input;
    (void) output;
    return false;
#endif
}
