// Packed Qwen4 HC with ROW K-quants. Reuse the standard row matvec's
// chunk decoder, dot and reduce-scatter so no v4 repack or scale changes
// are required. Only the current verification's token columns participate.
namespace fk {

// HC up has one 256-value superblock per output. mmvq1_kernel uses eight
// productive lanes and 56 zero lanes here. Place eight outputs in a wave,
// and keep the weights across four-column tiles of the packed batch.
__global__ void __launch_bounds__(64) q4_hc_row_up(
        const uint8_t * __restrict__ weights, size_t stride, const block_q8_1 * __restrict__ y,
        int64_t ys, float * __restrict__ out, int64_t os, int nt) {
    using Q = kq<GGML_TYPE_Q4_K>;
    using P = kq2<GGML_TYPE_Q4_K>;
    const int lane = threadIdx.x, chunk = lane & 7, row = blockIdx.x * 8 + (lane >> 3);
    P::Wr packed;
    Q::W w;
    Q::S sc;
    P::load(weights + row * stride, chunk, packed);
    P::full(packed, lane & ~7, chunk, w);
    Q::prep(w, chunk, sc);
#pragma unroll 1
    for (int first = 0; first < nt; first += 4) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            Q::Y x;
            Q::load_y(y + min(first + j, nt - 1) * ys, chunk, x);
            v[j] = Q::dot(w, sc, x, chunk);
        }
        // XOR 32/16/8 in the generic kernel only add padding zeros.
        // Start at XOR 4 to stay inside this output's eight lanes.
        int col = 0;
        rs_red<4, 4>::go(v, lane, col);
        if (!(chunk & 1) && first + col < nt)
            out[(first + col) * os + row] = v[0];
    }
}

// HC down K=8192 takes exactly four waves per output. A single output
// per CTA instead of four keeps 256/260 CTAs available even for short
// batches. Split 9..16 columns into two balanced panels, as in HC Q8_0.
template<ggml_type T>
__global__ void __launch_bounds__(256) q4_hc_row_down(
        const uint8_t * __restrict__ weights, size_t stride, const block_q8_1 * __restrict__ y,
        int64_t ys, float * __restrict__ out, int64_t os, int nt) {
    using Q = kq<T>;
    using P = kq2<T>;
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int chunk = lane & 7, sb = tid >> 3, row = blockIdx.x;
    const int panel = nt > 8 ? (nt + 1) / 2 : nt;
    const int first = blockIdx.y * panel, count = min(panel, nt - first);
    typename P::Wr packed;
    typename Q::W w;
    typename Q::S sc;
    P::load(weights + row * stride + sb * Q::BS, chunk, packed);
    P::full(packed, lane & ~7, chunk, w);
    Q::prep(w, chunk, sc);
    float v[8] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < count) {
            typename Q::Y x;
            Q::load_y(y + (first + j) * ys + sb * 8, chunk, x);
            v[j] = Q::dot(w, sc, x, chunk);
        }
    }
    int col = 0;
    rs_red<8, 32>::go(v, lane, col);
    __shared__ float part[4][8];
    if (!(lane & 7)) part[wave][col] = v[0];
    __syncthreads();
    if (tid < count) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) a += part[i][tid];
        out[(first + tid) * os + row] = a;
    }
}
} // namespace fk

static bool mv_qwen4_verify_hc_row(const DevMat &W, int64_t m, const block_q8_1 *y, int64_t ys,
                                    float *out, int64_t os, int nt, hipStream_t s, int ks) {
    const auto &l = W.L;
    if (MvVerify16Scope::active_rows != nt || nt < 4 || nt > 16 || !l.row || l.r4 ||
        m || l.n_mat != 1 || ks != 1 || !g_wide || g_generic) return false;
    static const bool on = [] {
        const char *v = getenv("G9_QWEN4_VERIFY_HC");
        return v && !strcmp(v, "1") && !getenv("G9_ROW_PERSIST") && !getenv("G9_ROW_RNC");
    }();
    if (!on) return false;
    if (l.K == 256 && l.N == 8192 && l.type == GGML_TYPE_Q4_K) {
        fk::q4_hc_row_up<<<1024, 64, 0, s>>>(W.mat(0), l.row_bytes, y, ys, out, os, nt);
        static const int hit = fprintf(stderr, "Qwen4 verify HC ROW up: Q4_K first nt=%d\n", nt);
        (void)hit;
        return true;
    }
    if (l.K != 8192 || (l.N != 260 && l.N != 256)) return false;
    const dim3 grid((unsigned)l.N, nt > 8 ? 2 : 1);
    const auto launch = [&](auto type) {
        fk::q4_hc_row_down<decltype(type)::value><<<grid, 256, 0, s>>>(W.mat(0), l.row_bytes, y, ys, out, os, nt);
        static const int hit = fprintf(stderr, "Qwen4 verify HC ROW down: %s first nt=%d\n", ggml_type_name(l.type), nt);
        (void)hit;
    };
    if (l.type == GGML_TYPE_Q4_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else if (l.type == GGML_TYPE_Q6_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    else return false;
    return true;
}
