// Pair consecutive slots that selected the same expert. Each slot keeps its
// input, output position, split-K partition and reduction order.
__global__ void __launch_bounds__(512)
k_mv_mxfp4_gate_up_share(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
        size_t mat_bytes, const int * __restrict__ ids, int nz,
        const block_q8_1 * __restrict__ inputs, int64_t input_stride, float * __restrict__ gate_out,
        float * __restrict__ up_out, int64_t output_stride, int rows, int nsb, size_t rg_bytes) {
    const bool is_up = blockIdx.z >= unsigned(nz);
    const int slot = blockIdx.z - (is_up ? nz : 0);
    const int expert = ids[slot];
    const int lane = threadIdx.x % 64;
    const unsigned long long matches = __ballot(lane < nz && ids[lane] == expert);
    const unsigned long long slot_bit = 1ULL << slot;
    if (__popcll(matches & (slot_bit - 1)) % 2 != 0) return;

    const int partner = __ffsll(matches & ~(slot_bit | (slot_bit - 1))) - 1;
    const uint8_t * base = (is_up ? up : gate) + size_t(expert) * mat_bytes + blockIdx.x * rg_bytes;
    const CAS int * first = (const CAS int *) (inputs + slot * input_stride);
    float * output = is_up ? up_out : gate_out;
    if (partner < 0) {
        mxfp4_ids_body(base, first, output + slot * output_stride, rows, nsb);
        return;
    }

    constexpr int block_bytes = sizeof(block_mxfp4);
    constexpr int blocks = g_of(block_bytes);
    constexpr int words = blocks * block_bytes / sizeof(uint32_t);
    constexpr int q8_words = sizeof(block_q8_1) / sizeof(int);
    const CAS int * second = (const CAS int *) (inputs + partner * input_stride);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int waves = blockDim.x / 64;
    float first_sum = 0.0f;
    float second_sum = 0.0f;
    for (int j = wave; j < nsb; j += waves) {
        uint32_t packed[words];
        mmq_load<words>(base + size_t(j) * words * 256, lane, packed);
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            const int input_offset = (j * blocks + b) * q8_words;
            first_sum += mxfp4_ids_dot(packed, b * block_bytes, first + input_offset);
            second_sum += mxfp4_ids_dot(packed, b * block_bytes, second + input_offset);
        }
    }

    extern __shared__ float partial[];
    partial[threadIdx.x] = first_sum;
    partial[blockDim.x + threadIdx.x] = second_sum;
    __syncthreads();
    const int row = blockIdx.x * 64 + lane;
    if (wave == 0 && row < rows) {
        float first_result = 0.0f;
        float second_result = 0.0f;
        for (int w = 0; w < waves; ++w) {
            first_result += partial[w * 64 + lane];
            second_result += partial[blockDim.x + w * 64 + lane];
        }
        output[slot * output_stride + row] = first_result;
        output[partner * output_stride + row] = second_result;
    }
}

static bool try_mxfp4_gate_up_share(const DevMat & gate, const DevMat & up, const int * ids, int nz,
        const block_q8_1 * inputs, int64_t input_stride, float * gate_out, float * up_out,
        int64_t output_stride, int waves, hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_MXFP4_GATE_UP_SHARE");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || nz < 16 || nz > 64) return false;
    const V4Layout & layout = gate.L;
    const dim3 grid(unsigned(layout.n_rg), 1, unsigned(2 * nz));
    k_mv_mxfp4_gate_up_share<<<grid, 64 * waves, 2 * 64 * waves * sizeof(float), stream>>>(
        gate.d, up.d, layout.mat_bytes, ids, nz, inputs, input_stride, gate_out, up_out, output_stride,
        int(layout.N), int(layout.nsb_full), layout.rg_bytes);
    return true;
}
