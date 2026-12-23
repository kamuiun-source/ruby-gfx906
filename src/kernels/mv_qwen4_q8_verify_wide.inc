// Startup opt-in for packed Qwen4 MTP only. The caller has checked the v4
// Q8_0 pair layout, shape and G9_MV_WIDE / generic-kernel overrides.
static const bool g_qwen4_q8_verify_wide = [] {
    const char *v = getenv("G9_QWEN4_Q8_VERIFY_WIDE");
    return v && strcmp(v, "1") == 0;
}();

// gfx906: load each pair of weight blocks once. Limit the scalar activation
// load window to two columns (36 dwords), keeping the weight tile and all
// live column accumulators in VGPRs. The memory clobber is a compiler fence,
// not a device barrier. Each wave can advance independently to its next pair.
template<int NT>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(G9_FASTN_WPE)))
k_mv_qwen4_q8_verify_wide(const uint8_t * __restrict__ wm, const block_q8_1 * __restrict__ y,
                         int64_t ys, float * __restrict__ out, int64_t os, int n,
                         int nsb, size_t rg_bytes, int64_t ps) {
    constexpr int bs = QT<GGML_TYPE_Q8_0>::bs, words = 2 * bs / 4;
    static_assert(bs == 34 && g_of(bs) == 2 && NT >= 9 && NT <= 15);
    const int waves = blockDim.x / 64, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const auto *base = wm + (size_t) blockIdx.x * rg_bytes;
    const CAS int *y0 = (const CAS int *) y;
    float acc[NT] = {};
#pragma unroll 1
    for (int j = blockIdx.y * waves + wave; j < nsb; j += waves * gridDim.y) {
        uint32_t w[words];
        load_words<words, 0, words>(base + (size_t) j * words * 256, lane, w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const CAS int *a = y0 + (t * ys + 2 * j) * 9;
            acc[t] += Fast<GGML_TYPE_Q8_0>::block<0>(w, a, nullptr);
            acc[t] += Fast<GGML_TYPE_Q8_0>::block<bs>(w, a + 9, nullptr);
            if (t & 1) {
                asm volatile("" : "+v"(acc[t-1]), "+v"(acc[t]) :: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }
    extern __shared__ float red[];
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(t * waves + wave) * 64 + lane] = acc[t];
    __syncthreads();
    // Distribute the columns among waves, but reduce the partials of each
    // column in exactly the same order as k_mv_qwen4_verify_q8.
    const int row = blockIdx.x * 64 + lane;
    for (int t = wave; t < NT; t += waves) {
        float sum = 0.0f;
        for (int w = 0; w < waves; ++w) sum += red[(t * waves + w) * 64 + lane];
        if (row < n) out[blockIdx.y * ps + t * os + row] = sum;
    }
}

template<int NT>
static bool mv_qwen4_q8_verify_wide(const DevMat &W, int64_t m, const block_q8_1 *y, int64_t ys,
                                   float *out, int64_t os, hipStream_t s, int ks, int64_t ps) {
    if (!g_qwen4_q8_verify_wide) return false;
    static const bool ready = [] {
        hipFuncAttributes attr{};
        const auto status = hipFuncGetAttributes(&attr, (const void *) k_mv_qwen4_q8_verify_wide<NT>);
        const bool ok = status == hipSuccess && attr.localSizeBytes == 0;
        fprintf(stderr, "Qwen4 wide Q8_0 nt=%d: %s (status=%d regs=%d local=%zu)\n",
                NT, ok ? "single pass" : "fallback", (int)status, attr.numRegs, (size_t)attr.localSizeBytes);
        return ok;
    }();
    if (!ready) return false;
    const auto &L = W.L;
    const int waves = waves_for(L);
    k_mv_qwen4_q8_verify_wide<NT><<<dim3((unsigned)L.n_rg, ks), 64 * waves, NT * waves * 64 * sizeof(float), s>>>(
        W.mat(m), y, ys, out, os, (int)L.N, (int)L.nsb_full, L.rg_bytes, ps);
    return true;
}
