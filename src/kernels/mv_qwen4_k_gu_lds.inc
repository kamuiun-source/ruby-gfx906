// Enpitsu's activation staging adapted to the K FFN. The ROW model's
// MMVQ reference applies the min correction to two words at a time, so
// a single sum per 32 values (as in q4_yload) would change rounding.
template<bool scaled>
struct KGuAct {
    float d;
    int q[8];
    std::conditional_t<scaled, float, int> sum[4];
};

template<bool scaled>
static __device__ __forceinline__ float k_gu_dot(const uint32_t *p, const KGuAct<scaled> *y) {
    half2 dm;
    __builtin_memcpy(&dm, p, sizeof(dm));
    const auto scale = __half22float2(dm);
    float acc = 0.0f;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int shift = 16 * (pair & 1);
        const unsigned a = p[1] >> shift, b = p[2] >> shift, c = p[3] >> shift;
        const unsigned sc = pair < 2 ? a & 0x3f3f : (c & 0x0f0f) | ((a & 0xc0c0) >> 2);
        const unsigned mn = pair < 2 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b & 0xc0c0) >> 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sd = 0.0f, sm = 0.0f;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const auto &act = y[2 * pair + sub];
                const int lo = (p[4 + 8 * pair + i] >> (4 * sub)) & 0x0f0f0f0f;
                const int hi = (p[8 + 8 * pair + i] >> (4 * sub)) & 0x0f0f0f0f;
                const int dot = ggml_cuda_dp4a(hi, act.q[i+4], ggml_cuda_dp4a(lo, act.q[i], 0));
                const int ds = (sc >> (8 * sub)) & 255, ms = (mn >> (8 * sub)) & 255;
                if constexpr (scaled) {
                    // d is FP16, ds is 6 bits and the 8-byte sum fits in 11 bits.
                    // Both prescaled products are exact in FP32. The reference
                    // integer products also fit in 24 bits. Round only at the
                    // final multiply and retain the reference accumulation order.
                    sd += (act.d * ds) * float(dot);
                    sm += act.sum[i] * ms;
                } else {
                    sd += act.d * (dot * ds);
                    sm += act.d * (int(act.sum[i]) * ms);
                }
            }
            acc += scale.x * sd - scale.y * sm;
        }
    }
    return acc;
}

// Three waves run gate then up. A six-wave workgroup limits VGPRs
// per wave on gfx906 and spills the unpacked activations to scratch.
template<int cols, bool scaled>
__global__ void __launch_bounds__(192) grouped_k_gu_lds(
        const uint8_t *gate, const uint8_t *up, size_t matrix_bytes, size_t group_bytes,
        const Q4VerifyGroup *groups, const block_q8_1 *input, block_q8_1 *hidden) {
    constexpr int waves = 3, nb = width / QK8, words = sizeof(block_q4_K) / 4;
    const int slot = blockIdx.y, expert = groups[slot];
    Q4GroupRows group;
    if (!group.start(groups, 0, slot, expert)) return;
    const int t = threadIdx.x, lane = t % wave_size, wave = t / wave_size;
    const auto base = expert * matrix_bytes + blockIdx.x * group_bytes;
    __shared__ KGuAct<scaled> y[cols][nb];
    __shared__ float part[cols][2 * waves][wave_size];
    while (group.more()) {
        const auto rows = group.rows;
        int n = 0;
        while (n < cols && group.more()) { group.next(); ++n; }
        for (int index = t; index < n * nb; index += waves * wave_size) {
            const int j = index / nb, b = index % nb;
            const int z = int((rows >> (8 * j)) & 255) - 1;
            const auto &src = input[(z / picks) * nb + b];
            auto &act = y[j][b];
            act.d = __low2float(src.ds);
            const auto *q = reinterpret_cast<const int *>(src.qs);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int a = q[i], b4 = q[i+4];
                act.q[i] = a;
                act.q[i+4] = b4;
                const int sum = ggml_cuda_dp4a(0x01010101, b4, ggml_cuda_dp4a(0x01010101, a, 0));
                if constexpr (scaled) act.sum[i] = act.d * sum;
                else act.sum[i] = sum;
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int matrix = 0; matrix < 2; ++matrix) {
            const auto *tile = matrix ? up : gate;
#pragma unroll 1
            for (int sb = wave; sb < width / QK_K; sb += waves) {
                alignas(16) uint32_t packed[words];
                group_load<words>(tile + base + sb * words * 256, lane, packed);
#pragma unroll 1
                for (int j = 0; j < n; ++j) {
                    float acc = sb < waves ? 0.0f : part[j][matrix * waves + wave][lane];
                    part[j][matrix * waves + wave][lane] = acc + k_gu_dot<scaled>(packed, y[j] + sb * (QK_K / QK8));
                }
            }
        }
        __syncthreads();
        for (int j = wave; j < n; j += waves) {
            const int z = int((rows >> (8 * j)) & 255) - 1;
            float g = 0.0f, u = 0.0f;
#pragma unroll
            for (int w = 0; w < waves; ++w) {
                g += part[j][w][lane];
                u += part[j][waves + w][lane];
            }
            store_swiglu(g, u, hidden + z * (hidden_width / QK8) + blockIdx.x * 2, lane);
        }
        if (group.more()) __syncthreads();
    }
}

// Keep the ROW decoder and reduce-scatter order, but issue one weight
// load and scale unpack per pair of tokens, like G9_GU_G=2 on v4.
__global__ void __launch_bounds__(256) shared_k_gu_pair(const uint8_t *gate, const uint8_t *up,
        size_t row_bytes, const block_q8_1 *input, block_q8_1 *hidden, int nt) {
    using Q = row_ops::kq<GGML_TYPE_Q4_K>;
    using Load = row_ops::kq2<GGML_TYPE_Q4_K>;
    constexpr int per_wave = 4, tile = 32;
    const int token = 2 * blockIdx.y, lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    Q::Y act[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int src = token + j < nt ? token + j : token;
        Q::load_y(input + src * (width / QK8) + (lane / 8) * 8, lane % 8, act[j]);
    }
    __shared__ float gates[2][tile], ups[2][tile];
#pragma unroll 1
    for (int widx = wave; widx < 8; widx += 4) {
        const int row = blockIdx.x * tile + widx * per_wave;
        float partial[2][2 * per_wave];
#pragma unroll
        for (int r = 0; r < 2 * per_wave; ++r) {
            const auto *w = (r < per_wave ? gate : up) + (row + r % per_wave) * row_bytes;
            Load::Wr words;
            Q::W full;
            Q::S scale;
            Load::load(w + (lane / 8) * Q::BS, lane % 8, words);
            Load::full(words, lane & ~7, lane % 8, full);
            Q::prep(full, lane % 8, scale);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                partial[j][r] = 0.0f + Q::dot(full, scale, act[j], lane % 8);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int index = 0;
            row_ops::rs_red<2 * per_wave, 32>::go(partial[j], lane, index);
            if (lane % 8 == 0) {
                const int i = widx * per_wave + index % per_wave;
                if (index < per_wave) gates[j][i] = 0.0f + partial[j][0];
                else ups[j][i] = 0.0f + partial[j][0];
            }
        }
    }
    __syncthreads();
    const int dst = token + wave;
    if (wave < 2 && dst < nt && lane < tile)
        store_swiglu(gates[wave][lane], ups[wave][lane],
                     hidden + dst * (hidden_width / QK8) + blockIdx.x, lane);
}

static bool try_grouped_k_gu_lds(const DevMat &gate, const DevMat &up, const DevMat &sg, const DevMat &su,
        const Q4VerifyGroup *groups, const block_q8_1 *x, block_q8_1 *hq, block_q8_1 *shq,
        int nt, hipStream_t stream) {
    static const int mode = [] {
        const char *v = getenv("G9_QWEN4_K_GU_LDS");
        return v && v[0] >= '1' && v[0] <= '4' && !v[1] ? v[0] - '0' : 0;
    }();
    if (!mode) return false;
    static const int sh = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : 2;
    const auto launch = [&](auto choice) {
        constexpr int m = decltype(choice)::value;
        grouped_k_gu_lds<(m == 2 || m == 4) ? 8 : 3, (m >= 3)>
            <<<dim3(hidden_width / wave_size, nt * picks), 192, 0, stream>>>(
                gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, groups, x, hq);
    };
    switch (mode) {
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: launch(std::integral_constant<int, 1>{}); break;
    }
    if (sh == 2)
        shared_k_gu_pair<<<dim3(hidden_width / 32, (nt + 1) / 2), 256, 0, stream>>>(
            sg.d, su.d, sg.L.row_bytes, x, shq, nt);
    else
        fused_shared_gate_up<<<dim3(hidden_width / 32, nt), 512, 0, stream>>>(
            sg.d, su.d, sg.L.row_bytes, x, shq);
    return true;
}
