// Q4_K down in the grouped ROW-shared verifier. Keep the original grouped
// implementation by default. Q6_K has its own interleaved superblock layout.
static int qwen4_q4_group_down_mode() {
    static const int mode = [] {
        const char *v = getenv("G9_QWEN4_K_DOWN_GROUPS");
        if (v && !strcmp(v, "1")) return 1;
        if (v && !strcmp(v, "2")) return 2;
        return 0;
    }();
    return mode;
}

// Port k_q4_down_verify8's activation staging and per-superblock v4 load.
// Each wave keeps only one Q4_K superblock live across all occurrences.
// Retain the ROW-shared path's ordered_block rounding and split-K sum.
__global__ void __launch_bounds__(128) grouped_q4_down_sb(
        const uint8_t *down, size_t matrix_bytes, size_t group_bytes,
        const Q4VerifyGroup *groups, const block_q8_1 *hidden, float *routed) {
    constexpr int words = sizeof(block_q4_K) / sizeof(uint32_t);
    constexpr int nb = hidden_width / QK8;
    static_assert(hidden_width == 2 * QK_K && wave_size == 64);
    const int z = blockIdx.y, expert = groups[z];
    Q4GroupRows rows;
    if (!rows.start(groups, 0, z, expert)) return;
    const int lane = threadIdx.x % wave_size, sb = threadIdx.x / wave_size;
    const auto *tile = down + expert * matrix_bytes + blockIdx.x * group_bytes;
    alignas(16) uint32_t packed[words];
    group_load<words>(tile + sb * words * wave_size * sizeof(uint32_t), lane, packed);
    __shared__ block_q8_1 y[nb];
    __shared__ float second[wave_size];
#pragma unroll 1
    while (rows.more()) {
        const int row = rows.next();
        const auto *src = reinterpret_cast<const int *>(hidden + row * nb);
        for (int i = threadIdx.x; i < int(nb * sizeof(block_q8_1) / sizeof(int)); i += 2 * wave_size)
            reinterpret_cast<int *>(y)[i] = src[i];
        __syncthreads();
        const float partial = 0.0f + ordered_block<GGML_TYPE_Q4_K>(packed, y + sb * (QK_K / QK8));
        if (sb == 1) second[lane] = partial;
        __syncthreads();
        if (sb == 0)
            routed[row * width + blockIdx.x * wave_size + lane] = (0.0f + partial) + second[lane];
        // The next iteration's first barrier precedes any overwrite of second.
    }
}

static bool try_qwen4_q4_group_down(const DevMat &down, const DevMat &sd,
        const Q4VerifyGroup *groups, const int *ids, const float *weights,
        const float *shared_gate, const block_q8_1 *hq, const block_q8_1 *shq,
        float *routed, float *out, int nt, hipStream_t stream) {
    if (down.L.type != GGML_TYPE_Q4_K) return false;
    const int mode = qwen4_q4_group_down_mode();
    if (!mode) return false;
    if (mode == 1) {
        qwen4_k_down_sum(down, ids, weights, shared_gate, sd, hq, shq, out,
                         nt, down.L.nsb_full, stream);
    } else {
        grouped_q4_down_sb<<<dim3(width / wave_size, nt * picks), 2 * wave_size, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, groups, hq, routed);
        grouped_k_sum<GGML_TYPE_Q4_K><<<dim3(width / wave_size, nt), picks * wave_size, 0, stream>>>(
            routed, weights, shared_gate, sd.d, sd.L.row_bytes, shq, out);
    }
    static const int hit = fprintf(stderr, "Qwen4 K FFN: grouped gate/up, Q4_K down %s (nt=%d)\n",
                                   mode == 1 ? "fused_down_sum" : "grouped_q4_down_sb", nt);
    (void)hit;
    return true;
}
