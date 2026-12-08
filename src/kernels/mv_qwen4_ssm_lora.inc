// Included in mv_qwen4_k_ffn.hip to reuse the ordered Q4_K dot and retain
// -ffp-contract=off for the base projection. LoRA uses explicit FMA.
namespace {

constexpr int ssm_width = 4096;
constexpr int ssm_waves = 8;
constexpr int ssm_rank = 16;

template <bool ApplyLora>
__global__ void __launch_bounds__(512) k_qwen4_ssm_out(
        const uint8_t * __restrict__ base, size_t group_bytes,
        const block_q8_1 * __restrict__ input, const float * __restrict__ b,
        const float * __restrict__ projected, float scale, float * __restrict__ output) {
    const int lane = threadIdx.x % wave_size;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / wave_size);
    const int token = blockIdx.y;
    const int row = blockIdx.x * wave_size + lane;

    float delta = 0.0f;
    if constexpr (ApplyLora) if (wave == 0) {
#pragma unroll
        for (int i = 0; i < ssm_rank; ++i)
            delta = fmaf(b[i * width + row], projected[token * ssm_rank + i], delta);
    }
    const float dot = ordered_partial<GGML_TYPE_Q4_K, ssm_width>(
        base + blockIdx.x * group_bytes, input + token * (ssm_width / QK8), wave, ssm_waves, lane);
    __shared__ float partial[ssm_waves][wave_size];
    partial[wave][lane] = dot;
    __syncthreads();
    if (wave != 0) return;

    float sum = 0.0f;
    for (int w = 0; w < ssm_waves; ++w) sum += partial[w][lane];
    if constexpr (ApplyLora) sum = fmaf(scale, delta, sum);
    output[token * width + row] = sum;
}

} // namespace

void qwen4_ssm_out_lora(const DevMat & base, const void * input, const float * b,
                       const float * projected, float scale, float * out,
                       int rows, hipStream_t stream) {
    // Each workgroup keeps the original split-K order. A single grid
    // handles all tokens without the register pressure of a wider dot.
    k_qwen4_ssm_out<true><<<dim3(width / wave_size, rows), ssm_waves * wave_size, 0, stream>>>(
        base.d, base.L.rg_bytes, static_cast<const block_q8_1 *>(input), b, projected, scale, out);
}

void qwen4_ssm_out_base(const DevMat & base, const void * input, float * out, int rows, hipStream_t stream) {
    k_qwen4_ssm_out<false><<<dim3(width / wave_size, rows), ssm_waves * wave_size, 0, stream>>>(
        base.d, base.L.rg_bytes, static_cast<const block_q8_1 *>(input), nullptr, nullptr, 0.0f, out);
}
