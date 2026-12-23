// Each wave handles 64 output channels for up to eight occurrences. A
// second ballot spans routed rows 64..127 in wider verification batches.
// Write matches in original token/expert order for the same final reduction.
template <ggml_type TD, bool wide, typename Index = int>
__global__ void __launch_bounds__(64) k_q4_down_verify8(
        const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes,
        const Index * __restrict__ ids, const block_q8_1 * __restrict__ hq,
        const uint8_t * __restrict__ Sd, size_t srg_bytes, const block_q8_1 * __restrict__ shq,
        float * __restrict__ dn, float * __restrict__ sh, int nt) {
    constexpr int NB = 512 / 32;
    const int z = blockIdx.y, lane = threadIdx.x, c = blockIdx.x * 64 + lane;
    const int nz = wide ? nt * 8 : 64;
    if (z >= nz) {
        // One shared expert block per tile of up to eight rows. Keep their partial sums
        // in registers while walking the Q8_0 superblocks in ascending order.
        const int first = wide ? (z - nz) * 8 : 0;
        const int count = wide && nt - first < 8 ? nt - first : 8;
        __shared__ int y[8 * NB * 9];
        for (int i = lane; i < count * NB * 9; i += 64) y[i] = ((const int *) (shq + first * NB))[i];
        __syncthreads();
        float a[8] = {};
        const uint8_t * base = Sd + blockIdx.x * srg_bytes;
#pragma unroll 1
        for (int sb = 0; sb < NB / 2; ++sb) {
            uint32_t w[17];
            q8v4_load(base + sb * 17 * 256, lane, w);
#pragma unroll
            for (int t = 0; t < 8; ++t) if (t < count) q8v4_dot(w, y + (t * NB + sb * 2) * 9, a[t]);
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) if (t < count) sh[(first + t) * Q4_E + c] = a[t];
        return;
    }

    const int expert = ids[z];
    std::conditional_t<std::is_same_v<Index, Q4VerifyGroup>, Q4GroupRows, Q4VerifyMatches> matches{};
    if constexpr (wide) {
        if (!matches.start(ids, nz, z, expert)) return;
    } else {
        matches.lo = __ballot(ids[lane] == expert);
        if (__ffsll(matches.lo) != z + 1) return;
    }
    constexpr int W = Q4K<TD>::W, G = Q4K<TD>::G, NSB = 512 / (256 * G);
    const uint8_t * base = Wd + expert * mat_bytes + blockIdx.x * rg_bytes;
    uint32_t w[NSB][W];
#pragma unroll
    for (int sb = 0; sb < NSB; ++sb) v4_words<W>(base + sb * W * 256, lane, w[sb]);

    __shared__ int yi[NB * 9], sums[NB], halves[2 * NB];
    int remaining = 8;
    do {
        const int row = matches.next();
        q4_yload(hq + row * NB, NB, yi, sums, halves);
        float a = 0.0f;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            const int b = sb * 8 * G;
            kq_sbw<TD, W>(w[sb], yi + b * 9, sums + b, halves + 2 * b, a);
        }
        dn[row * Q4_E + c] = a;
        __syncthreads();
    } while (matches.more() && (!wide || --remaining));
}
