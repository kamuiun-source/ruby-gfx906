// qwen4exp decode kernels (wt-qwen4-dec): fused launches for the one-token step and forward_n (nt <= mv_cols_), included
// at the end of qwen4.inc. decode() and forward_n() take the same kernels with the same per-column arithmetic, so check-n
// and the MTP identity hold by construction. Every fused path keeps its old one behind an env switch for the A/B.

// ---------------------------------------------------------------- Q8_0 v4 helpers
// v4 Q8_0 (repack.h): a superblock is 2 ggml blocks (68 bytes, W = 17 words); for row group rg and superblock j the 64
// lanes' words are 4 quads (lane-major, 16 B a lane, 1 KiB a quad) then word 16 (lane-major, 4 B a lane).
// Block A: d @0, qs @2..33; block B: d @34, qs @36..67.
typedef uint32_t q4u4 __attribute__((ext_vector_type(4)));
#define Q4G __attribute__((address_space(1)))
// the W words of one v4 superblock of lane `lane` (weights are read once: nontemporal, as mv_fast's load_words)
template <int W>
static __device__ __forceinline__ void v4_words(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[W]) {
    constexpr int Q = W / 4;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const q4u4 v = __builtin_nontemporal_load((const Q4G q4u4 *) (sb + q * 1024) + lane);
        w[4 * q] = v.x; w[4 * q + 1] = v.y; w[4 * q + 2] = v.z; w[4 * q + 3] = v.w;
    }
#pragma unroll
    for (int k = 4 * Q; k < W; ++k) w[k] = __builtin_nontemporal_load((const Q4G uint32_t *) (sb + Q * 1024 + (k - 4 * Q) * 256) + lane);
}
static __device__ __forceinline__ void q8v4_load(const uint8_t * __restrict__ sb, int lane, uint32_t (&w)[17]) { v4_words<17>(sb, lane, w); }

// bytes of a superblock held in registers, offsets compile-time after unrolling
template <int W> static __device__ __forceinline__ uint32_t q4rd32(const uint32_t (&w)[W], int B) {
    return B % 4 == 0 ? w[B / 4] : __builtin_amdgcn_alignbyte(w[B / 4 + 1], w[B / 4], B % 4);
}
template <int W> static __device__ __forceinline__ uint32_t q4rd8(const uint32_t (&w)[W], int B) { return (w[B / 4] >> (8 * (B % 4))) & 0xFFu; }
template <int W> static __device__ __forceinline__ uint32_t q4rd16(const uint32_t (&w)[W], int B) {
    return B % 4 == 3 ? (q4rd8(w, B) | q4rd8(w, B + 1) << 8) : (w[B / 4] >> (8 * (B % 4))) & 0xFFFFu;
}

static __device__ __forceinline__ float q8_h2f(uint32_t h) { __half_raw r; r.x = (uint16_t) h; return __half2float(__half(r)); }

// one superblock (2 q8_0 blocks) . 2 q8_1 blocks (yb: 9 ints a block, ds then 32 qs), accumulated into acc in the
// fast kernel's order (per 8 values: sumi of 2 dot4, then acc += dw dy sumi)
template <typename Word>
static __device__ __forceinline__ void q8v4_dot(const uint32_t (&w)[17], const Word * __restrict__ yb, float & acc) {
    {
        const float dw = q8_h2f(w[0] & 0xFFFFu), dy = q8_h2f((uint32_t) yb[0] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const int a0 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 1], w[2 * h], 2);
            const int a1 = (int) __builtin_amdgcn_alignbyte(w[2 * h + 2], w[2 * h + 1], 2);
            int sumi = __builtin_amdgcn_sdot4(a0, yb[1 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4(a1, yb[2 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
    {
        const float dw = q8_h2f(w[8] >> 16), dy = q8_h2f((uint32_t) yb[9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int sumi = __builtin_amdgcn_sdot4((int) w[9 + 2 * h], yb[10 + 2 * h], 0, false);
            sumi = __builtin_amdgcn_sdot4((int) w[10 + 2 * h], yb[11 + 2 * h], sumi, false);
            acc += dw * dy * sumi;
        }
    }
}

// ---------------------------------------------------------------- hyper-connection mixer in 2 launches (was 5)
// E = 2048, hc = 4, rank 256, Q8_0 v4 down_inject (NL = 260 or 256 rows, v4-padded to 320 / 256) and up (256 -> 8192).
//
// k_q4_hcdown, grid (down row groups, 4 m, nt), block 256: block (rg, s m + p) normalises stream s of token t itself
// (k_hc_post_norm's math: x = R + bo 2 sigmoid(inj_old), sc = rsqrt(mean x^2 + eps), q8_1 of sc x w into LDS; R is NOT
// written here: other blocks read it), then sums superblocks p, p + m, .. of the stream's 32 into split-K partial
// s m + p (the hli_ layout of k_hc_lo2: part[(s m + p) ps + t NL + row]). sc of (t, s) -> scb[t hc + s].
constexpr int Q4_E = 2048, Q4_HC = 4, Q4_RK = 256;

// q8_1 of 8 consecutive values y = elements 8 g .. 8 g + 7 of row (g: the thread's group; the 4 lanes 4 b .. 4 b + 3 of a
// wave hold block b). q8_1_store's formula (d = amax / 127, q = round(y / d), ds = (d, d sum q)) with 2 + 2 lane
// shuffles a thread instead of 10 a value (q8_1_store's 5-step butterflies were 2 / 3 of k_q4_hcdown's time).
static __device__ __forceinline__ void q8_1_store8(const float (&y)[8], block_q8_1 * __restrict__ row, int g) {
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
    const float d = amax / 127.0f;
    uint32_t pk[2] = {0u, 0u};
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t q = amax == 0.0f ? 0 : roundf(y[k] / d);
        sum += q;
        pk[k / 4] |= (uint32_t) (uint8_t) q << (8 * (k % 4));
    }
    sum += __shfl_xor(sum, 1, 64);
    sum += __shfl_xor(sum, 2, 64);
    block_q8_1 * b = row + g / 4;
    uint32_t * qw = (uint32_t *) b->qs + (g % 4) * 2;
    qw[0] = pk[0]; qw[1] = pk[1];
    if (g % 4 == 0) b->ds = make_half2(d, d * sum);
}

// The wave's weight superblocks are loaded first (before the norm), so their latency hides behind it.
template <int m>
__global__ void __launch_bounds__(256) k_q4_hcdown(const uint8_t * __restrict__ Wd, size_t rg_bytes, const float * __restrict__ R,
        const float * __restrict__ bo, const float * __restrict__ inj, const float * __restrict__ w, float * __restrict__ part, int64_t ps,
        int NL, float * __restrict__ scb, float eps) {
    __shared__ float sh[4];
    constexpr int NSB = Q4_E / 64, NI = (NSB + 4 * m - 1) / (4 * m);   // superblocks of one stream; a wave's count (max)
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    uint32_t wv[NI][17];
    {
        const int s_ = blockIdx.y / m, p_ = blockIdx.y % m;
        const uint8_t * base = Wd + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int i = 0; i < NI; ++i) {
            const int js = p_ * 4 + wave + i * 4 * m;
            if (js < NSB) q8v4_load(base + (size_t) (s_ * NSB + js) * 17 * 256, lane, wv[i]);
        }
    }
    __shared__ block_q8_1 yq[Q4_E / 32];
    __shared__ float red[4][64];
    const int t = blockIdx.z, s = blockIdx.y / m, p = blockIdx.y % m, tid = threadIdx.x;
    const float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E, * wr = w + (int64_t) s * Q4_E;
    const float wi = bo ? 2.0f * (1.0f / (1.0f + expf(-inj[t * Q4_HC + s]))) : 0.0f;
    // thread tid: elements 8 tid .. 8 tid + 7 (x, bo and w all loaded before the reduction)
    static_assert(Q4_E == 8 * 256, "k_q4_hcdown: 8 values a thread");
    const float4 * x4 = (const float4 *) xr + 2 * tid, * w4 = (const float4 *) wr + 2 * tid;
    const float4 xa = x4[0], xb = x4[1], wa = w4[0], wb = w4[1];
    float v[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const float wv8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    if (bo) {
        const float4 * b4 = (const float4 *) (bo + (int64_t) t * Q4_E) + 2 * tid;
        const float4 ba = b4[0], bb = b4[1];
        const float bv[8] = {ba.x, ba.y, ba.z, ba.w, bb.x, bb.y, bb.z, bb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += bv[k] * wi;
    }
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / Q4_E + eps);
    if (blockIdx.x == 0 && p == 0 && tid == 0) scb[t * Q4_HC + s] = sc;
    {
        float y[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) y[k] = sc * v[k] * wv8[k];
        q8_1_store8(y, yq, tid);
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
        const int js = p * 4 + wave + i * 4 * m;
        if (js < NSB) q8v4_dot(wv[i], (const int *) (yq + 2 * js), acc);
    }
    red[wave][lane] = acc;
    __syncthreads();
    if (wave == 0) {
        const float a = ((red[0][lane] + red[1][lane]) + red[2][lane]) + red[3][lane];
        const int row = blockIdx.x * 64 + lane;
        if (row < NL) part[blockIdx.y * ps + (int64_t) t * NL + row] = a;
    }
}

// k_q4_hcup, grid (E / 64, nt), block 256 (wave s = stream s): lo = (the ks partials summed in order) / hc -> silu -> q8_1
// (k_hc_lo2's math, every block for itself; block 0 also writes the new inject to inj_new, a different buffer from
// inj_old); wave s: gate rows s E + c0 .. + 63 (up, K = rank); then R[t][s][c] += bo 2 sigmoid(inj_old) (the combine the
// down kernel left), xn = sc x w, and the block input x = (sum over s in order of xn sigmoid(gate)) / hc (k_hc_mix's
// math), fp32 and q8_1.
// All global loads (weights, the column's R / bo / w, the ks partials) are issued before the first sum.
template <int ks>
__global__ void __launch_bounds__(256) k_q4_hcup(const uint8_t * __restrict__ Wu, size_t rg_bytes, const float * __restrict__ part,
        int64_t ps, int NL, float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj_old, float * __restrict__ inj_new,
        const float * __restrict__ w, const float * __restrict__ scb, float * __restrict__ xo, block_q8_1 * __restrict__ qo) {
    __shared__ block_q8_1 yl[Q4_RK / 32];
    __shared__ float gs[Q4_HC][64];
    const int t = blockIdx.y, tid = threadIdx.x;
    const int s = tid / 64, lane = tid % 64, c = blockIdx.x * 64 + lane;
    uint32_t wv[Q4_RK / 64][17];
    {
        const uint8_t * base = Wu + (size_t) (s * (Q4_E / 64) + blockIdx.x) * rg_bytes;
#pragma unroll
        for (int j = 0; j < Q4_RK / 64; ++j) q8v4_load(base + (size_t) j * 17 * 256, lane, wv[j]);
    }
    float * xr = R + ((int64_t) t * Q4_HC + s) * Q4_E + c;
    float x = *xr;
    const float bov = bo ? bo[(int64_t) t * Q4_E + c] : 0.0f, wc = w[(int64_t) s * Q4_E + c];
    {
        const float * b = part + (int64_t) t * NL;
        float pv[ks];
#pragma unroll
        for (int q = 0; q < ks; ++q) pv[q] = b[q * ps + tid];
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < ks; ++q) a += pv[q];
        const float v = a * (1.0f / (float) Q4_HC);
        q8_1_store(v / (1.0f + expf(-v)), yl, tid);
        if (inj_new && blockIdx.x == 0 && tid < Q4_HC) {
            float ci = 0.0f;
#pragma unroll
            for (int q = 0; q < ks; ++q) ci += b[q * ps + Q4_RK + tid];
            inj_new[t * Q4_HC + tid] = ci * (1.0f / (float) Q4_HC);
        }
    }
    __syncthreads();
    float g = 0.0f;
#pragma unroll
    for (int j = 0; j < Q4_RK / 64; ++j) q8v4_dot(wv[j], (const int *) (yl + 2 * j), g);
    if (bo) {
        const float wi = 2.0f * (1.0f / (1.0f + expf(-inj_old[t * Q4_HC + s])));
        x += bov * wi;
        *xr = x;
    }
    const float xn = scb[t * Q4_HC + s] * x * wc;
    gs[s][lane] = xn * (1.0f / (1.0f + expf(-g)));
    __syncthreads();
    if (s == 0) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_HC; ++k) a += gs[k][lane];
        a *= 1.0f / (float) Q4_HC;
        xo[(int64_t) t * Q4_E + c] = a;
        q8_1_store(a, qo + (int64_t) t * (Q4_E / 32), c);
    }
}

// ---------------------------------------------------------------- MoE in 2 launches for the experts + shared expert
// (was ids2 / swiglu / ids / pair / swiglu / down / moe_out: 7). K-quant experts in the v4 layout (Q4_K / Q5_K gate and up,
// Q5_K / Q6_K down), Q8_0 v4 shared expert. Activations: q8_1 blocks in LDS as 9 ints (ds, 32 qs) plus their integer sums
// (whole block and the two 16-halves) for the min / offset terms.

// one K-quant superblock (256 G values from byte BO of the registers) . its q8_1 blocks yb (9 ints each), ysum / ys16
template <ggml_type T> struct Q4K;
template <> struct Q4K<GGML_TYPE_Q4_K> { static constexpr int W = 36, G = 1; };
template <> struct Q4K<GGML_TYPE_Q5_K> { static constexpr int W = 44, G = 1; };
template <> struct Q4K<GGML_TYPE_Q6_K> { static constexpr int W = 105, G = 2; };

// Q4_K / Q5_K (ggml dequant: d sc q - dmin m; q5 = low nibble | qh bit ib << 4): d sum_ib d8 sc dot - dmin sum_ib d8 m ysum
template <ggml_type T, int W, int BO, typename Word>
static __device__ __forceinline__ float q4k_blk(const uint32_t (&w)[W], const Word * __restrict__ yb, const int * __restrict__ ysum) {
    constexpr bool q5 = T == GGML_TYPE_Q5_K;
    constexpr int QS = BO + (q5 ? 48 : 16), SC = BO + 4;
    const float d = q8_h2f(q4rd16(w, BO)), dmin = q8_h2f(q4rd16(w, BO + 2));
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int j = ib / 2, sub = ib % 2;
        int sc, m;
        if (ib < 4) { sc = q4rd8(w, SC + ib) & 63; m = q4rd8(w, SC + ib + 4) & 63; }
        else {
            sc = (q4rd8(w, SC + ib + 4) & 0xF) | ((q4rd8(w, SC + ib - 4) >> 6) << 4);
            m = (q4rd8(w, SC + ib + 4) >> 4) | ((q4rd8(w, SC + ib) >> 6) << 4);
        }
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q = (q4rd32(w, QS + 32 * j + 4 * k) >> (4 * sub)) & 0x0F0F0F0Fu;
            if constexpr (q5) q |= ((q4rd32(w, BO + 16 + 4 * k) >> ib) & 0x01010101u) << 4;
            dot = __builtin_amdgcn_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
        }
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
        sd += d8 * (float) (dot * sc);
        sm += d8 * (float) (ysum[ib] * m);
    }
    return d * sd - dmin * sm;
}

// Q6_K (ql @0, qh @128, int8 scales @192, d @208; value d sc (q - 32)): d sum d8 sc (dot(q, y) - 32 ysum16), per 16 values
template <int W, int BO>
static __device__ __forceinline__ float q6k_blk(const uint32_t (&w)[W], const int * __restrict__ yb, const int * __restrict__ ys16) {
    const float d = q8_h2f(q4rd16(w, BO + 208));
    float sf = 0.0f;
#pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const int n = ib / 4, g = ib % 4;
        const int QL = BO + 64 * n + (g & 1) * 32, QH = BO + 128 + 32 * n;
        const float d8 = q8_h2f((uint32_t) yb[ib * 9] & 0xFFFFu);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dot = 0;
#pragma unroll
            for (int k = 4 * h; k < 4 * h + 4; ++k) {
                const uint32_t q = ((q4rd32(w, QL + 4 * k) >> ((g >> 1) * 4)) & 0x0F0F0F0Fu) | (((q4rd32(w, QH + 4 * k) >> (2 * g)) & 0x03030303u) << 4);
                dot = __builtin_amdgcn_sdot4((int) q, yb[ib * 9 + 1 + k], dot, false);
            }
            const int sc = (int) (int8_t) q4rd8(w, BO + 192 + 8 * n + 2 * g + h);
            sf += d8 * (float) ((dot - 32 * ys16[2 * ib + h]) * sc);
        }
    }
    return d * sf;
}

// one v4 superblock (256 G values) of type T . y (8 G q8_1 blocks from yb), accumulated into acc
template <ggml_type T>
static __device__ __forceinline__ void kq_sb(const uint8_t * __restrict__ sb, int lane, const int * __restrict__ yb, const int * __restrict__ ysum,
                                             const int * __restrict__ ys16, float & acc) {
    constexpr int W = Q4K<T>::W;
    uint32_t w[W];
    v4_words<W>(sb, lane, w);
    if constexpr (T == GGML_TYPE_Q6_K) {
        acc += q6k_blk<W, 0>(w, yb, ys16);
        acc += q6k_blk<W, 210>(w, yb + 8 * 9, ys16 + 16);
    } else acc += q4k_blk<T, W, 0>(w, yb, ysum);
}

// nb q8_1 blocks from global (9 ints each) into LDS, then their sums; all threads of the block call it
static __device__ __forceinline__ void q4_yload(const block_q8_1 * __restrict__ src, int nb, int * yi, int * ysum, int * ys16) {
    const int * s = (const int *) src;
    for (int i = threadIdx.x; i < nb * 9; i += blockDim.x) yi[i] = s[i];
    __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        int lo = 0, hi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo = __builtin_amdgcn_sdot4(0x01010101, yi[b * 9 + 1 + k], lo, false);
            hi = __builtin_amdgcn_sdot4(0x01010101, yi[b * 9 + 5 + k], hi, false);
        }
        ysum[b] = lo + hi; ys16[2 * b] = lo; ys16[2 * b + 1] = hi;
    }
    __syncthreads();
}

#include "qwen4_moe_v4_sload_device.inc"
#include "qwen4_moe_q6_down_v4.inc"
#include "qwen4_moe_expert_pair_device.inc"

// gate + up + SwiGLU -> q8_1, experts and the shared expert in one launch. Grid (F / 64, nz + nt), block 512 (8 waves).
// Row z < nz: expert ids[z] of token z / K (TG: the gate / up type, K-quant), else the shared expert (Q8_0) of token
// z - nz. h = silu(g) u (k_swiglu_q8's formula) -> hq row z (F / 32 blocks) or shq row t.
// TS: the shared expert's type, Q8_0 (v4 Q8_0, 4 superblocks a wave) or a K-quant (blk.40's Q5_K: one a wave).
template <ggml_type TG, ggml_type TS, bool Scalar = false, bool Share = false>
__global__ void __launch_bounds__(512) k_q4_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, size_t mat_bytes, size_t rg_bytes,
        const int * __restrict__ ids, int nz, int K, const block_q8_1 * __restrict__ y, const uint8_t * __restrict__ Sg, const uint8_t * __restrict__ Su,
        size_t srg_bytes, int F, block_q8_1 * __restrict__ hq, block_q8_1 * __restrict__ shq) {
    __shared__ int yi[Q4_E / 32 * 9], ysum[Q4_E / 32], ys16[Q4_E / 16];
    __shared__ float rg[8][64], ru[8][64];
    const int z = blockIdx.y, tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const bool shx = z >= nz;
    if constexpr (Share) {
        if (!shx) {
            const int partner = moe_expert_pair(ids, nz, z);
            if (partner == -2) return;
            if (partner >= 0) {
                q4_moe_pair_gate_up<TG>(Wg, Wu, mat_bytes, rg_bytes, ids[z], z, partner, K, y, hq);
                return;
            }
        }
    }
    const int t = shx ? z - nz : z / K;
    const auto * input = y + (int64_t) t * (Q4_E / 32);
    if (!Scalar || !shx) q4_yload(input, Q4_E / 32, yi, ysum, ys16);
    float ag = 0.0f, au = 0.0f;
    if (!shx) {
        constexpr int G = Q4K<TG>::G, W = Q4K<TG>::W, NSB = Q4_E / (256 * G);
        const size_t off = (size_t) ids[z] * mat_bytes + (size_t) blockIdx.x * rg_bytes;
        for (int sb = wave; sb < NSB; sb += 8) {
            if constexpr (Scalar && TG == GGML_TYPE_Q5_K) {
                const int part = __builtin_amdgcn_readfirstlane(sb);
                const auto * act = q4_moe_scalar_input(input + part * 8);
                q5k_sb_scalar(Wg + off + (size_t) sb * W * 256, lane, act, ysum + sb * 8, ag);
                q5k_sb_scalar(Wu + off + (size_t) sb * W * 256, lane, act, ysum + sb * 8, au);
            } else {
                kq_sb<TG>(Wg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, ag);
                kq_sb<TG>(Wu + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, au);
            }
        }
    } else if constexpr (TS != GGML_TYPE_Q8_0) {
        constexpr int G = Q4K<TS>::G, W = Q4K<TS>::W, NSB = Q4_E / (256 * G);
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < NSB; sb += 8) {
            kq_sb<TS>(Sg + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, ag);
            kq_sb<TS>(Su + off + (size_t) sb * W * 256, lane, yi + sb * 8 * G * 9, ysum + sb * 8 * G, ys16 + sb * 16 * G, au);
        }
    } else {
        const size_t off = (size_t) blockIdx.x * srg_bytes;
        for (int sb = wave; sb < Q4_E / 64; sb += 8) {
            uint32_t wv[17];
            q8v4_load(Sg + off + (size_t) sb * 17 * 256, lane, wv);
            if constexpr (Scalar) q8v4_dot(wv, q4_moe_scalar_input(input + 2 * __builtin_amdgcn_readfirstlane(sb)), ag);
            else q8v4_dot(wv, yi + sb * 2 * 9, ag);
            q8v4_load(Su + off + (size_t) sb * 17 * 256, lane, wv);
            if constexpr (Scalar) q8v4_dot(wv, q4_moe_scalar_input(input + 2 * __builtin_amdgcn_readfirstlane(sb)), au);
            else q8v4_dot(wv, yi + sb * 2 * 9, au);
        }
    }
    rg[wave][lane] = ag; ru[wave][lane] = au;
    __syncthreads();
    if (wave == 0) {
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) { g += rg[k][lane]; u += ru[k][lane]; }
        q8_1_store((g / (1.0f + expf(-g))) * u, shx ? shq + (int64_t) t * (F / 32) : hq + (int64_t) z * (F / 32), blockIdx.x * 64 + lane);
    }
}

// down of the K experts and the shared expert + the weighted sum (k_moe_out's math). Grid (E / 64, nt), block 64 (K + 1):
// wave k < K expert ids[t K + k] (TD: Q5_K / Q6_K), wave K the shared expert (Q8_0); out[t] = sum_k w dn_k + sh sg[t].
template <ggml_type TD, ggml_type TS, bool Scalar = false, bool Q6PartialLoads = false>
__global__ void __launch_bounds__(576) k_q4_down(const uint8_t * __restrict__ Wd, size_t mat_bytes, size_t rg_bytes, const int * __restrict__ ids,
        const float * __restrict__ wts, const float * __restrict__ sg, int K, int F, const block_q8_1 * __restrict__ hq, const uint8_t * __restrict__ Sd,
        size_t srg_bytes, const block_q8_1 * __restrict__ shq, float * __restrict__ out) {
    constexpr int NB = 512 / 32;   // q8_1 blocks of one F = 512 row
    __shared__ int yi[9 * NB * 9], ysum[9 * NB], ys16[9 * NB * 2];
    __shared__ float dn[9][64];
    const int t = blockIdx.y, tid = threadIdx.x, k = tid / 64, lane = tid % 64;
    {   // the K expert rows of token t are consecutive in hq; the shared row after them in LDS
        const int * s0 = (const int *) (hq + (int64_t) t * K * NB), * s1 = (const int *) (shq + (int64_t) t * NB);
        for (int i = tid; i < (K + 1) * NB * 9; i += blockDim.x) yi[i] = i < K * NB * 9 ? s0[i] : s1[i - K * NB * 9];
        __syncthreads();
        for (int b = tid; b < (K + 1) * NB; b += blockDim.x) {
            int lo = 0, hi = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                lo = __builtin_amdgcn_sdot4(0x01010101, yi[b * 9 + 1 + q], lo, false);
                hi = __builtin_amdgcn_sdot4(0x01010101, yi[b * 9 + 5 + q], hi, false);
            }
            ysum[b] = lo + hi; ys16[2 * b] = lo; ys16[2 * b + 1] = hi;
        }
        __syncthreads();
    }
    float a = 0.0f;
    const int * yb = yi + k * NB * 9;
    if (k < K) {
        constexpr int G = Q4K<TD>::G, W = Q4K<TD>::W, NSB = 512 / (256 * G);
        const uint8_t * base = Wd + (size_t) ids[t * K + k] * mat_bytes + (size_t) blockIdx.x * rg_bytes;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb) {
            if constexpr (Scalar && TD == GGML_TYPE_Q5_K) {
                const int slot = __builtin_amdgcn_readfirstlane(k);
                const auto * act = q4_moe_scalar_input(hq + (int64_t(t) * K + slot) * NB + sb * 8);
                q5k_sb_scalar(base + (size_t) sb * W * 256, lane, act, ysum + k * NB + sb * 8, a);
            } else if constexpr (Q6PartialLoads && TD == GGML_TYPE_Q6_K) {
                q4_moe_q6_down_v4(base, lane, yb, ys16 + 2 * k * NB, a);
            } else {
                kq_sb<TD>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * G * 9, ysum + k * NB + sb * 8 * G, ys16 + 2 * k * NB + sb * 16 * G, a);
            }
        }
    } else if constexpr (TS != GGML_TYPE_Q8_0) {
        constexpr int G = Q4K<TS>::G, W = Q4K<TS>::W, NSB = 512 / (256 * G);
        const uint8_t * base = Sd + (size_t) blockIdx.x * srg_bytes;
#pragma unroll
        for (int sb = 0; sb < NSB; ++sb)
            kq_sb<TS>(base + (size_t) sb * W * 256, lane, yb + sb * 8 * G * 9, ysum + k * NB + sb * 8 * G, ys16 + 2 * k * NB + sb * 16 * G, a);
    } else {
        const uint8_t * base = Sd + (size_t) blockIdx.x * srg_bytes;
#pragma unroll
        for (int sb = 0; sb < 512 / 64; ++sb) {
            uint32_t wv[17];
            q8v4_load(base + (size_t) sb * 17 * 256, lane, wv);
            if constexpr (Scalar) q8v4_dot(wv, q4_moe_scalar_input(shq + int64_t(t) * NB + sb * 2), a);
            else q8v4_dot(wv, yb + sb * 2 * 9, a);
        }
    }
    dn[k][lane] = a;
    __syncthreads();
    if (k == 0) {
        float s = 0.0f;
        for (int j = 0; j < K; ++j) s += wts[t * K + j] * dn[j][lane];
        const int c = blockIdx.x * 64 + lane;
        out[(int64_t) t * Q4_E + c] = s + dn[K][lane] * sg[t];
    }
}

// ---------------------------------------------------------------- router + route in one launch
// k_router_f32's blocks (4 rows a block, a wave a row, same sums), then the last block of token t to finish (a counter
// per token, reset by that block) runs k_moe_route2's selection on the logits (read at agent scope: other CUs wrote them).
__device__ unsigned int q4_route_cnt[64];

// rows: a wave a row, E = Q4_E, all 8 float4 loads of the row and of x issued before the sums (the loop with a runtime
// bound waited one memory round trip an iteration); row N (when ws) is the shared-expert gate: sg[t] = sigmoid(ws . x).
// Grid ((N + (ws ? 1 : 0) + 3) / 4, nt).
__global__ void __launch_bounds__(256) k_q4_router(const float * __restrict__ W, const float * __restrict__ x, int N, float * lg, int K,
        float scale, const float * __restrict__ ws, int * __restrict__ ids, float * __restrict__ wts, float * __restrict__ sg) {
    const int t = blockIdx.y;
    {
        const int n = blockIdx.x * 4 + threadIdx.x / 64, l = threadIdx.x % 64;
        const float * wr = n < N ? W + (int64_t) n * Q4_E : (n == N ? ws : nullptr);
        if (wr) {
            const float4 * w4 = (const float4 *) wr, * x4 = (const float4 *) (x + (int64_t) t * Q4_E);
            float4 a4[Q4_E / 256], b4[Q4_E / 256];
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a4[k] = w4[k * 64 + l]; b4[k] = x4[k * 64 + l]; }
            float a = 0.0f;
#pragma unroll
            for (int k = 0; k < Q4_E / 256; ++k) { a += a4[k].x * b4[k].x; a += a4[k].y * b4[k].y; a += a4[k].z * b4[k].z; a += a4[k].w * b4[k].w; }
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) a += __shfl_xor(a, o, 64);
            if (l == 0) {
                if (n < N) lg[(int64_t) t * N + n] = a;
                else sg[t] = 1.0f / (1.0f + expf(-a));
            }
        }
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&q4_route_cnt[t], 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x == 0) q4_route_cnt[t] = 0;
    // k_moe_route2's body (n = N experts, block 256)
    __shared__ float sh[4];
    const int e = threadIdx.x;
    const float * lgt = lg + (int64_t) t * N;
    ids += t * K; wts += t * K;
    const float l = e < N ? __hip_atomic_load(lgt + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float mx = block_max<256>(l, sh);
    const float ex = e < N ? expf(l - mx) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, sh));
    // top-K in wave 0 alone (no block barriers): lane l holds experts l, l + 64, l + 128, l + 192; the same pick as
    // k_moe_route2 (largest p, the lower index on ties), the weights normalised by their sum in pick order.
    __shared__ float pv[256];
    pv[e] = e < N ? p : -INFINITY;
    __syncthreads();
    if (e < 64) {
        float kv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = pv[e + 64 * j];
        int myid = 0; float myw = 0.0f, s = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = kv[0]; int bj = 0;
#pragma unroll
            for (int j = 1; j < 4; ++j) if (kv[j] > bv) { bv = kv[j]; bj = j; }
            int bi = bv == -INFINITY ? 0x7fffffff : e + 64 * bj;
#pragma unroll
            for (int o = 32; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) if (bi == e + 64 * j) kv[j] = -INFINITY;
            if (e == k) { myid = bi; myw = bv; }
            s += bv;
        }
        if (e < K) { ids[e] = myid; wts[e] = myw / fmaxf(s, 6.103515625e-5f) * scale; }
    }
}
