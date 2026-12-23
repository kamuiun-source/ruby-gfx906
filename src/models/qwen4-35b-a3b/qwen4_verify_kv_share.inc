// G9_QWEN4_VERIFY_KV_SHARE=1 (startup, default off), dense Q8_0 packed trunk verification.
// Nonnegative entries encode pairs, ~b an unpaired row. No device allocation.
struct Q4VerifyKVGroups { int row[VerifyBatch::max_rows]; };

template<bool AllPairs>
__global__ void __launch_bounds__(256) k_q4_verify_kv_share(AttnBTab tab, Q4VerifyKVGroups groups,
        const float * __restrict__ queries, float * __restrict__ partials, int64_t query_stride, int64_t part_stride,
        int n_head_kv, float scale, int n_head) {
    const int entry = groups.row[blockIdx.z];
    if constexpr (!AllPairs) {
        if (entry < 0) {
            const int b = ~entry;
            const auto & a = tab.c[b];
            if (blockIdx.y < a.nch)
                attn_split_q8_body<8>(queries + b * query_stride, (const uint8_t *)a.K, (const uint8_t *)a.V,
                        partials + b * part_stride, a.n_kv, n_head_kv, a.CH, scale, n_head, a.nch);
            return;
        }
    }
    const auto & a = tab.c[entry];
    if (blockIdx.y >= a.nch) return;
    const float * q = queries + entry * query_stride;
    float * part = partials + entry * part_stride;
    const uint8_t * K = (const uint8_t *)a.K, * V = (const uint8_t *)a.V;
    const int n_kv0 = a.n_kv, CH = a.CH;

    // Port of qwen35.hip k_attn_splitq_q8<8,2>. K scales follow 16-element
    // partial sums. V scales are applied before the weighted accumulation.
    constexpr int G = 8, NQ = 2;
    constexpr int HD = 256, RB = 16 + HD, GR = G * NQ;
    __shared__ float qs[GR][HD], sc[GR][32], cr[GR], ml[GR][2];
    const int kvh = blockIdx.x, ch = blockIdx.y, t = threadIdx.x, key = t >> 3, part8 = t & 7;
    for (int i = t; i < GR * HD; i += 256) {
        const int r = i / HD, j = r / G, h = r % G;
        qs[r][i % HD] = q[((int64_t) j * n_head + kvh * G + h) * HD + i % HD];
    }
    if (t < GR) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    float acc[GR];
#pragma unroll
    for (int r = 0; r < GR; ++r) acc[r] = 0.0f;
    const int n_kv = n_kv0 + NQ - 1;
    const int p0 = ch * CH, p1 = min(n_kv, p0 + CH);
    const int64_t rs = (int64_t) n_head_kv * RB;
    __syncthreads();
    for (int pb = p0; pb < p1; pb += 32) {
        const int p = pb + key;
        float s[GR];
#pragma unroll
        for (int r = 0; r < GR; ++r) s[r] = 0.0f;
        const uint8_t * kr = K + (int64_t) min(p, p1 - 1) * rs + kvh * RB;
        const uint4 * kq = (const uint4 *) (kr + 16);
        uint4 kw[2];
        kw[0] = kq[part8]; kw[1] = kq[part8 + 8];
        const __half * ks = (const __half *) kr;
        const float dd[2] = {__half2float(ks[part8 >> 1]), __half2float(ks[(part8 + 8) >> 1])};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int8_t * qv = (const int8_t *) &kw[u];
            float ps[GR];
#pragma unroll
            for (int r = 0; r < GR; ++r) ps[r] = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float f = (float) qv[e];
                const int i = 16 * (part8 + 8 * u) + e;
#pragma unroll
                for (int r = 0; r < GR; ++r) ps[r] += qs[r][i] * f;
            }
#pragma unroll
            for (int r = 0; r < GR; ++r) s[r] += ps[r] * dd[u];
        }
#pragma unroll
        for (int r = 0; r < GR; ++r) {
            s[r] += __shfl_xor(s[r], 1, 64); s[r] += __shfl_xor(s[r], 2, 64); s[r] += __shfl_xor(s[r], 4, 64);
        }
        if (part8 == 0)
#pragma unroll
            for (int r = 0; r < GR; ++r) sc[r][key] = p < p1 && p < n_kv0 + r / G ? s[r] * scale : -INFINITY;
        __syncthreads();
        for (int r0 = 0; r0 < GR; r0 += 8) {
            const int r = r0 + (t >> 5), k = t & 31;
            if (r < GR) {
                const float x = sc[r][k];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[r][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[r][k] = e;
                if (k == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[r] = c; ml[r][0] = mn; ml[r][1] = ml[r][1] * c + sum; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < GR; ++r) acc[r] *= cr[r];
        int8_t vq[32]; __half vs[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint8_t * vr = V + (int64_t) min(pb + k, p1 - 1) * rs + kvh * RB;
            vq[k] = (int8_t) vr[16 + t]; vs[k] = ((const __half *) vr)[t >> 5];
        }
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float v = __half2float(vs[k]) * (float) vq[k];
#pragma unroll
            for (int r = 0; r < GR; ++r) acc[r] += sc[r][k] * v;
        }
        __syncthreads();
    }
    // Store into the original per-row layout for k_attn_combine_b.
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
        float * pa = part + j * part_stride + (int64_t) ch * n_head * HD;
        float * pm = part + j * part_stride + (int64_t) a.nch * n_head * HD + (int64_t) ch * n_head * 2;
#pragma unroll
        for (int h = 0; h < G; ++h) pa[(kvh * G + h) * HD + t] = acc[j * G + h];
        if (t < G) {
            pm[(kvh * G + t) * 2] = ml[j * G + t][0];
            pm[(kvh * G + t) * 2 + 1] = ml[j * G + t][1];
        }
    }
}

static bool q4_verify_kv_share(const AttnBTab & tab, const int * slots, int B, const float * q, float * part,
        int64_t qs, int64_t ps, int nkv, float scale, int nh, int ncm, hipStream_t st) {
    static const bool enabled = [] {
        const char * e = getenv("G9_QWEN4_VERIFY_KV_SHARE");
        return e && !strcmp(e, "1");
    }();
    if (!enabled || B < 2 || B > VerifyBatch::max_rows || nh != 8 * nkv || qs != (int64_t)nh * 256) return false;
    Q4VerifyKVGroups groups{};
    int n = 0, pairs = 0;
    for (int b = 0; b < B;) {
        const auto & a = tab.c[b];
        // Never give the earlier query an extra all-masked softmax tile.
        if (b + 1 < B && slots[b] == slots[b + 1] && a.n_kv % 32 != 0) {
            const auto & next = tab.c[b + 1];
            if (a.K == next.K && a.V == next.V && a.CH == next.CH && a.nch == next.nch &&
                    next.n_kv == a.n_kv + 1 && next.pos == a.pos + 1) {
                groups.row[n++] = b;
                ++pairs;
                b += 2;
                continue;
            }
        }
        groups.row[n++] = ~b;
        ++b;
    }
    if (!pairs) return false;
    static const int logged = fprintf(stderr, "G9_QWEN4_VERIFY_KV_SHARE hit rows=%d pairs=%d singles=%d\n",
                                      B, pairs, n - pairs);
    (void)logged;
    auto split = n == pairs ? k_q4_verify_kv_share<true> : k_q4_verify_kv_share<false>;
    split<<<dim3(nkv, ncm, n), 256, 0, st>>>(tab, groups, q, part, qs, ps, nkv, scale, nh);
    return true;
}
