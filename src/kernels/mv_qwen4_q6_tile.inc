// Qwen4 packed target only. Each wave decodes four vocabulary rows once
// and streams small activation tiles through them. One lane per 32 weights,
// same Q6_K chunk mapping and reduction order as fk::mmvq1_kernel.
namespace fk {
static __device__ __forceinline__ uint32_t q6_center(uint32_t q) {
    // Insert a guard bit in every byte so subtracting 32 never borrows
    // from a neighbour. The final XOR gives signed bytes in [-32,31].
    return ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

template<int R, int C>
__global__ void __launch_bounds__(64) q6_verify_tile(const uint8_t *weights, size_t stride,
        const block_q8_1 *y, int64_t ys, float *dst, int64_t os, int nt) {
    using Q = kq<GGML_TYPE_Q6_K>;
    using P = kq2<GGML_TYPE_Q6_K>;
    const int lane = threadIdx.x, chunk = lane & 7, sb = lane >> 3;
    const int first = blockIdx.x * R;
    typename P::Wr packed[R];
    typename Q::S scales[R];
    uint32_t a[R][4], b[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
        P::load(weights + (first + r) * stride + sb * Q::BS, chunk, packed[r]);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        typename Q::W w;
        P::full(packed[r], lane & ~7, chunk, w);
        Q::prep(w, chunk, scales[r]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t h = w.qh[k] >> scales[r].sh;
            a[r][k] = q6_center((w.q[k] & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4));
            b[r][k] = q6_center(((w.q[k] >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u));
        }
    }
#pragma unroll 1
    for (int base = 0; base < nt; base += C) {
        float v[R*C];
#pragma unroll
        for (int j = 0; j < C; ++j) {
            typename Q::Y x;
            Q::load_y(y + min(base+j, nt-1)*ys + sb*8, chunk, x);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int ia = 0, ib = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ia = dot4(a[r][k], x.a[k], ia);
                    ib = dot4(b[r][k], x.b[k], ib);
                }
                v[j*R+r] = x.da * scales[r].fa * (float)ia + x.db * scales[r].fb * (float)ib;
            }
        }
        int idx = 0;
        rs_red<R*C,32>::go(v, lane, idx);
        if ((lane & (64/(R*C)-1)) == 0 && base + idx/R < nt)
            dst[(base + idx/R)*os + first + idx%R] = v[0];
    }
}
} // namespace fk

static bool mv_qwen4_q6_tile(const DevMat &W, int64_t m, const block_q8_1 *y, int64_t ys,
                             float *out, int64_t os, int nt, hipStream_t s, int ks) {
    static const bool on = [] {
        const char *value = getenv("G9_QWEN4_Q6_VERIFY_TILE");
        return value && !strcmp(value,"1") && !getenv("G9_ROW_PERSIST") && !getenv("G9_ROW_RNC");
    }();
    const auto &l = W.L;
    if (!on || !g_wide || g_generic || nt < 8 || nt > 16 || MvVerify16Scope::active_rows != nt ||
        !l.row || l.r4 || l.type != GGML_TYPE_Q6_K || l.K != 2048 || (l.N != 248320 && l.N != 12288) ||
        l.n_mat != 1 || ks != 1) return false;
    constexpr int rows = 4;
    fk::q6_verify_tile<rows,2><<<l.N/rows,64,0,s>>>(W.mat(m),l.row_bytes,y,ys,out,os,nt);
    static const int hit = fprintf(stderr, "Qwen4 Q6_K verify tile: first nt=%d, 4x2, one weight pass\n",nt);
    (void)hit;
    return true;
}
