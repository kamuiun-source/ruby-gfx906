#include "ruby-dflash2-q6-head.cuh"

#include "common.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP)
namespace {

constexpr int width = 2048;
constexpr int vocab = 248320;
constexpr int blocks_per_row = width / QK_K;
constexpr int input_blocks = width / QK8_1;
constexpr int tokens = 6;
constexpr int wave_size = 64;
constexpr int rows_per_wave = 2;
constexpr int waves = 2;
constexpr int lanes_per_block = QI6_K / VDR_Q6_K_Q8_1_MMVQ;
constexpr int weight_blocks = vocab * blocks_per_row;

// Align the byte pairs as in the Q8_0 draft head. Q6_K's native 210-byte
// stride otherwise leaves alternate blocks only two-byte aligned.
struct alignas(8) PackedBlock {
    int2 low[QK_K / 2 / sizeof(int2)];
    int2 high[QK_K / 4 / sizeof(int2)];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(PackedBlock) == 216);
static_assert(sizeof(PackedBlock::low) == sizeof(block_q6_K::ql));
static_assert(sizeof(PackedBlock::high) == sizeof(block_q6_K::qh));

bool enabled() {
    static const bool value = [] {
        const char * setting = std::getenv("G9_DFLASH2_Q6_HEAD");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    return value;
}

bool is_q6_head(const ggml_tensor * weights) {
    return weights->type == GGML_TYPE_Q6_K && weights->ne[0] == width &&
           weights->ne[1] == vocab && ggml_is_matrix(weights) && ggml_is_contiguous(weights) &&
           std::strcmp(weights->name, "output.weight") == 0;
}

__global__ void pack_head(const block_q6_K * source, PackedBlock * packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= weight_blocks) return;
    const auto & src = source[i];
    auto & dst = packed[i];
#pragma unroll
    for (int j = 0; j < sizeof(dst.low) / sizeof(int2); ++j)
        dst.low[j] = make_int2(get_int_b2(src.ql, 2*j), get_int_b2(src.ql, 2*j+1));
#pragma unroll
    for (int j = 0; j < sizeof(dst.high) / sizeof(int2); ++j)
        dst.high[j] = make_int2(get_int_b2(src.qh, 2*j), get_int_b2(src.qh, 2*j+1));
#pragma unroll
    for (int j = 0; j < sizeof(dst.scales); ++j) dst.scales[j] = src.scales[j];
    dst.d = src.d;
}

// Each wave retains the one-wave, two-output-row GCN MMVQ mapping.
// Group independent waves as in the Q8_0 path, and reuse aligned
// weight loads for the six tokens. The inner float dot remains MMVQ.
__global__ void __launch_bounds__(waves * wave_size)
ruby_dflash2_q6_head(const PackedBlock * __restrict__ weights,
                    const block_q8_1 * __restrict__ input, float * __restrict__ output) {
    const int lane = threadIdx.x % wave_size;
    const int row = (blockIdx.x * waves + threadIdx.x / wave_size) * rows_per_wave;
    const int iqs = VDR_Q6_K_Q8_1_MMVQ * (lane % lanes_per_block);
    const int half_block = iqs / (QI6_K / 2);
    const int half_index = iqs % (QI6_K / 2);
    const int high_word = (QI6_K / 4) * half_block + iqs % (QI6_K / 4);
    const int high_shift = 2 * (half_index / (QI6_K / 4));
    const int y_start = 2 * QR6_K * half_block + half_index / (QI6_K / 4);
    const int scale_start = (QI6_K / 4) * half_block + half_index / (QI6_K / 8);
    float sum[tokens][rows_per_wave] = {};

    for (int k = lane / lanes_per_block; k < blocks_per_row; k += wave_size / lanes_per_block) {
        int2 lo[rows_per_wave], hi[rows_per_wave];
        const int8_t * scale[rows_per_wave];
        float d[rows_per_wave];
#pragma unroll
        for (int r = 0; r < rows_per_wave; ++r) {
            const auto & w = weights[(row + r) * blocks_per_row + k];
            lo[r] = w.low[iqs / 2];
            hi[r] = w.high[high_word / 2];
            scale[r] = w.scales + scale_start;
            d[r] = w.d;
        }
#pragma unroll
        for (int t = 0; t < tokens; ++t) {
            const auto * y = input + t * input_blocks + k * (QK_K / QK8_1) + y_start;
            int u[VDR_Q6_K_Q8_1_MMVQ * QR6_K];
            float d8[QR6_K];
#pragma unroll
            for (int i = 0; i < QR6_K; ++i) {
                u[2*i] = get_int_b4(y[2*i].qs, iqs % QI8_1);
                u[2*i+1] = get_int_b4(y[2*i].qs, iqs % QI8_1 + 1);
                d8[i] = __low2float(y[2*i].ds);
            }
#pragma unroll
            for (int r = 0; r < rows_per_wave; ++r) {
                const int vl[] = {lo[r].x, lo[r].y};
                const int vh[] = {hi[r].x >> high_shift, hi[r].y >> high_shift};
                sum[t][r] += vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scale[r], d[r], d8);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < tokens; ++t) {
#pragma unroll
        for (int r = 0; r < rows_per_wave; ++r) {
            const float value = warp_reduce_sum<wave_size>(sum[t][r]);
            if (lane == r) output[t * vocab + row + r] = value;
        }
    }
}

} // namespace
#endif

void * ruby_prepare_dflash2_q6_head(ggml_tensor * weights) {
#if defined(GGML_USE_HIP)
    if (!enabled() || !is_q6_head(weights) || weights->extra || !weights->buffer ||
        ggml_backend_buffer_is_host(weights->buffer) ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_VEGA20) return nullptr;
    PackedBlock * packed = nullptr;
    if (cudaMalloc(&packed, weight_blocks * sizeof(PackedBlock)) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "DFlash2: insufficient VRAM for packed Q6_K output projection\n");
        return nullptr;
    }
    constexpr int threads = 256;
    pack_head<<<(weight_blocks + threads - 1) / threads, threads, 0, cudaStreamPerThread>>>(
        static_cast<const block_q6_K *>(weights->data), packed);
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    weights->extra = packed;
    return packed;
#else
    (void) weights;
    return nullptr;
#endif
}

bool ruby_try_dflash2_q6_head(ggml_backend_cuda_context & ctx, const ggml_tensor * weights,
                             const ggml_tensor * input, ggml_tensor * output) {
#if defined(GGML_USE_HIP)
    if (!enabled() || !is_q6_head(weights) || !weights->extra ||
        input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(input) || !ggml_is_matrix(output) ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(output) ||
        input->ne[0] != width || input->ne[1] != tokens ||
        output->ne[0] != vocab || output->ne[1] != tokens ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_VEGA20) return false;

    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> quantized(ctx.pool(), tokens * input_blocks);
    quantize_row_q8_1_cuda(static_cast<const float *>(input->data), quantized.get(), width,
                           input->nb[1] / sizeof(float), input->nb[2] / sizeof(float),
                           input->nb[3] / sizeof(float), width, tokens, 1, 1, stream);
    static_assert(vocab % (waves * rows_per_wave) == 0);
    ruby_dflash2_q6_head<<<vocab / (waves * rows_per_wave), waves * wave_size, 0, stream>>>(
        static_cast<const PackedBlock *>(weights->extra), quantized.get(), static_cast<float *>(output->data));
    static const bool logged = [] {
        std::fprintf(stderr, "DFlash2: launched gfx906 Q6_K output projection\n");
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
