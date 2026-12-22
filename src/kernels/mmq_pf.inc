// G9_PF_MMQ (ruby): k_mmq<1, true, true> (Q8_0 v4 weights, SP 1) with the next k-slice's global loads in flight during
// this slice's dot4 loop. k_mmq issues a slice's loads only after the previous slice's compute and the barrier behind it,
// so at 2 waves a SIMD every 128-k step waits a full L2/HBM round trip with the SIMD idle. Here, per step:
//   barrier A (the slice's LDS tiles are complete) -> issue the loads of slice k + 128 into registers -> dot4 loop over
//   slice k -> barrier B (every wave is done reading the tiles) -> realign + store slice k + 128 into the same LDS tiles.
// The tiles, the LDS layout (30.7 KB, 2 blocks a CU), the thread layout (rows rg + 16 i, tokens tg + 16 j), the k range
// of a block (split-K included) and the dot4 loop are k_mmq's: each output gets the same products added in the same
// order, so the result is bit-identical. ~26 VGPRs (17 weight words, 2 int4 of activations, 1 scale) stay live across
// the dot4 loop; to fit them (123 VGPRs, no spills, 2 waves a SIMD as before) the 32-k blocks of a step are not unrolled,
// the weight / activation addresses are 32-bit offsets and the LDS store addresses are recomputed each step.
// No new buffers, no scratch. G9_PF_MMQ=0: k_mmq<1, true, true> as before.
// named members, no arrays: an int4-stored array went to scratch (promote-alloca), which waited on the loads
struct PfQ8 { int4 w0, w1, w2, w3; uint32_t wt; int4 rx0, rx1; float rd; };

// wb + wo: the row's superblock s of k 0, lane included (wb uniform: the block's matrix); ox0, ox1: the 2 activation
// offsets (32 bits: nt x K < 2^31, checked at launch); od: xd's
__device__ __forceinline__ PfQ8 pf_q8_load(const uint8_t * __restrict__ wb, uint32_t wo, int k0, const int8_t * __restrict__ xq,
                                           const float * __restrict__ xd, uint32_t ox0, uint32_t ox1, uint32_t od) {
    PfQ8 p;
    const uint8_t * sb = wb + (size_t) (k0 / 64) * (17 * 256) + wo;
    p.w0 = *(const int4 *) (sb);
    p.w1 = *(const int4 *) (sb + 1024);
    p.w2 = *(const int4 *) (sb + 2048);
    p.w3 = *(const int4 *) (sb + 3072);
    p.wt = *(const uint32_t *) (sb + 4096 - 12 * (int) __lane_id());   // the lane's tail word (wo has 16 x lane)
    p.rx0 = *(const int4 *) (xq + k0 + ox0);
    p.rx1 = *(const int4 *) (xq + k0 + ox1);
    p.rd = xd[k0 / 32 + od];
    return p;
}

template <int BN, int BT, int KS>
__device__ __forceinline__ void pf_q8_store(const PfQ8 & p, int4 (*lw)[KS / 16 + 1], int4 (*lx)[KS / 16 + 1], float (*lws)[BN],
                                            float (*lxd)[BT], int tid_) {
    constexpr int KB = KS / 32;
    // the LDS addresses from an opaque copy of tid: recomputed here (a few VALU ops a step) instead of 4 hoisted address
    // registers held through the dot4 loop (they cost the last spill)
    int tid;
    asm volatile("v_mov_b32 %0, %1" : "=v"(tid) : "v"(tid_));
    const int r = tid % BN, s = tid / BN;
    const uint32_t w[17] = {(uint32_t) p.w0.x, (uint32_t) p.w0.y, (uint32_t) p.w0.z, (uint32_t) p.w0.w, (uint32_t) p.w1.x, (uint32_t) p.w1.y,
                            (uint32_t) p.w1.z, (uint32_t) p.w1.w, (uint32_t) p.w2.x, (uint32_t) p.w2.y, (uint32_t) p.w2.z, (uint32_t) p.w2.w,
                            (uint32_t) p.w3.x, (uint32_t) p.w3.y, (uint32_t) p.w3.z, (uint32_t) p.w3.w, p.wt};
#define PF_Q(i) ((int) __builtin_amdgcn_alignbyte(w[(i) + 1], w[i], 2))
    __half_raw h0, h1; h0.x = (uint16_t) (w[0] & 0xFFFFu); h1.x = (uint16_t) (w[8] >> 16);
    lw[r][4 * s] = make_int4(PF_Q(0), PF_Q(1), PF_Q(2), PF_Q(3));
    lw[r][4 * s + 1] = make_int4(PF_Q(4), PF_Q(5), PF_Q(6), PF_Q(7));
#undef PF_Q
    lw[r][4 * s + 2] = make_int4((int) w[9], (int) w[10], (int) w[11], (int) w[12]);
    lw[r][4 * s + 3] = make_int4((int) w[13], (int) w[14], (int) w[15], (int) w[16]);
    lws[2 * s][r] = __half2float(__half(h0));
    lws[2 * s + 1][r] = __half2float(__half(h1));
    lx[tid / (KS / 16)][tid % (KS / 16)] = p.rx0;
    lx[(tid + 256) / (KS / 16)][tid % (KS / 16)] = p.rx1;
    lxd[tid % KB][tid / KB] = p.rd;
}

__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2), amdgpu_num_vgpr(128)))
k_mmq_pf(const int8_t * __restrict__ xq, const float * __restrict__ xd, SplitOut so, int N, int K, int T, int swz, int kc,
         float * __restrict__ part, Q8Src q8) {
    constexpr int BN = 128, BT = 64, KS = 128, KB = KS / 32;
    static_assert(BT * KS / 16 / 256 == 2 && BN * 2 == 256, "k_mmq_pf tiles");
    __shared__ int4 lw[BN][KS / 16 + 1];
    __shared__ int4 lx[BT][KS / 16 + 1];
    __shared__ float lws[KB][BN], lxd[KB][BT];
    const int tid = threadIdx.x, gy = (T + BT - 1) / BT;
    const int n0 = (swz ? blockIdx.x / gy : blockIdx.x) * BN, t0 = (swz ? blockIdx.x % gy : blockIdx.y) * BT;
    const int rg = tid % 16, tg = tid / 16;
    // the loading unit: row tid % BN, superblock tid / BN of a k step (2 x 64 k); its row's base address is fixed
    const int r = tid % BN, s = tid / BN;
    // the block's matrix, found from n0 so it is uniform (SGPRs). The launch requires every matrix start c0 % 128 == 0,
    // so all 128 rows of the block (the clamped ones too) are in the matrix k_mmq's per-row search finds.
    const uint8_t * wb = q8.base[0];
    size_t rgb = q8.rg_bytes[0];
    int64_t c0 = 0;
#pragma unroll
    for (int m = 1; m < 4; ++m)
        if (m < q8.n && n0 >= q8.c0[m]) { wb = q8.base[m]; rgb = q8.rg_bytes[m]; c0 = q8.c0[m]; }
    // lane: the row's lane in its 64-row group, = the thread's lane (n0, c0 % 128 == 0). A clamped row (n0 + r >= N) reads
    // its lane of the last group instead of row N - 1 (k_mmq): in bounds (groups hold 64 lanes), and such rows only feed
    // outputs n >= N, which are not written.
    const int nr = (int) (min(n0 + r, N - 1) - c0), lane = tid % 64;
    const uint32_t wo = (uint32_t) ((size_t) (nr / 64) * rgb + (size_t) s * (17 * 256) + 16 * lane);   // < 4 GiB: checked at launch
    const uint32_t ox0 = (uint32_t) (min(t0 + tid / (KS / 16), T - 1) * K + tid % (KS / 16) * 16);
    const uint32_t ox1 = (uint32_t) (min(t0 + (tid + 256) / (KS / 16), T - 1) * K + tid % (KS / 16) * 16);
    const uint32_t od = (uint32_t) (min(t0 + tid / KB, T - 1) * (K / 32) + tid % KB);
    float acc[8][4] = {};
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    PfQ8 p = pf_q8_load(wb, wo, kb, xq, xd, ox0, ox1, od);
    pf_q8_store<BN, BT, KS>(p, lw, lx, lws, lxd, tid);
    for (int k0 = kb; k0 < ke; k0 += KS) {
        __syncthreads();
        // the next slice; on the last step this slice again (unused): an unconditional load keeps p in registers (a
        // conditional one made it a phi that went to scratch, waiting on the loads)
        const bool more = k0 + KS < ke;
        p = pf_q8_load(wb, wo, more ? k0 + KS : k0, xq, xd, ox0, ox1, od);
#pragma unroll 1   // one 32-k block at a time: the prefetch registers fit beside it without spills
        for (int b = 0; b < KB; ++b) {
            int4 x[4][2];
            float d[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) { x[j][0] = lx[tg + 16 * j][2 * b]; x[j][1] = lx[tg + 16 * j][2 * b + 1]; d[j] = lxd[b][tg + 16 * j]; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int4 w0 = lw[rg + 16 * i][2 * b], w1 = lw[rg + 16 * i][2 * b + 1];
                const float sa = lws[b][rg + 16 * i];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int s0 = 0;
                    s0 = __builtin_amdgcn_sdot4(w0.x, x[j][0].x, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w0.y, x[j][0].y, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w0.z, x[j][0].z, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w0.w, x[j][0].w, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w1.x, x[j][1].x, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w1.y, x[j][1].y, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w1.z, x[j][1].z, s0, false);
                    s0 = __builtin_amdgcn_sdot4(w1.w, x[j][1].w, s0, false);
                    acc[i][j] = fmaf(sa * d[j], (float) s0, acc[i][j]);
                }
            }
        }
        __syncthreads();
        if (more) pf_q8_store<BN, BT, KS>(p, lw, lx, lws, lxd, tid);
    }
    if (part) {
        float * pz = part + (size_t) blockIdx.z * T * N;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int n = n0 + rg + 16 * i;
            if (n >= N) continue;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = t0 + tg + 16 * j;
                if (t < T) pz[(int64_t) t * N + n] = acc[i][j];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = n0 + rg + 16 * i;
        if (n >= N) continue;
        float * yb = so.y[0];   // the output of row n, as k_mmq's while loop finds it, with constant indices
        int64_t c0 = 0, c1 = so.c0[1];
#pragma unroll
        for (int m = 1; m < 4; ++m)
            if (m < so.n && n >= so.c0[m]) { yb = so.y[m]; c0 = so.c0[m]; c1 = so.c0[m + 1]; }
        const int64_t w = c1 - c0;
        float * y = yb + (n - c0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = t0 + tg + 16 * j;
            if (t < T) y[(int64_t) t * w] = acc[i][j];
        }
    }
}
