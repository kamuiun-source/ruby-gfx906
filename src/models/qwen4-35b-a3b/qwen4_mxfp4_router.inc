// Decode and short MTP batches for Qwen4. The router is FP32 and keeps
// the unfused router and shared gate's accumulation orders.
template<bool CopyRows = false>
__global__ void __launch_bounds__(256) k_q4_expert_router(const float * __restrict__ router,
        const float * __restrict__ shared_router, const float * __restrict__ x, int experts, int picks,
        float scale, float * __restrict__ logits, unsigned int * __restrict__ arrivals,
        int * __restrict__ ids, float * __restrict__ weights, float * __restrict__ shared_gate,
        const uint32_t * __restrict__ input = nullptr, uint32_t * __restrict__ expert_input = nullptr) {
    const int token = blockIdx.y;
    const int thread = threadIdx.x;
    const int expert = blockIdx.x * 4 + thread / 64;
    const int lane = thread % 64;
    x += int64_t(token) * Q4_E;
    logits += int64_t(token) * experts;

    if (expert < experts) {
        const float * row = router + int64_t(expert) * Q4_E;
        float dot = 0.0f;
#pragma unroll 4
        for (int i = lane; i < Q4_E; i += 64) dot += row[i] * x[i];
#pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_xor(dot, offset, 64);
        if (lane == 0) logits[expert] = dot;
    }

    if constexpr (CopyRows) {
        // One of the first picks workgroups per token copies each expert row.
        // The next kernel consumes the rows after the entire grid completes.
        if (blockIdx.x < picks) {
            constexpr int words = Q4_E / QK8 * sizeof(block_q8_1) / sizeof(uint32_t);
            const uint32_t * src = input + int64_t(token) * words;
            uint32_t * dst = expert_input + (int64_t(token) * picks + blockIdx.x) * words;
            for (int i = thread; i < words; i += 256) dst[i] = src[i];
        }
    }

    // Each workgroup publishes its logits before incrementing this token's
    // counter. The last workgroup can then select experts without spinning.
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (thread == 0)
        last = __hip_atomic_fetch_add(arrivals + token, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;

    __shared__ float reduce[4], probabilities[256];
    const float logit = thread < experts
        ? __hip_atomic_load(logits + thread, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : -INFINITY;
    const float largest = block_max<256>(logit, reduce);
    const float ex = thread < experts ? expf(logit - largest) : 0.0f;
    const float p = ex * (1.0f / block_sum<256>(ex, reduce));
    probabilities[thread] = thread < experts ? p : -INFINITY;

    if (shared_router) {
        float dot = 0.0f;
#pragma unroll
        for (int i = thread; i < Q4_E; i += 256) dot += shared_router[i] * x[i];
        dot = block_sum<256>(dot, reduce);
        if (thread == 0) shared_gate[token] = 1.0f / (1.0f + expf(-dot));
    }
    __syncthreads();

    // The wave chooses in descending probability order, breaking ties by
    // smaller expert ID. Every lane sums the same picked weights in order.
    if (thread < 64) {
        float keys[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) keys[i] = probabilities[lane + i * 64];
        float chosen_probability = 0.0f, total = 0.0f;
        int chosen_id = 0;
        for (int slot = 0; slot < picks; ++slot) {
            float value = keys[0];
            int group = 0;
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (keys[i] > value) { value = keys[i]; group = i; }
            }
            int id = value == -INFINITY ? 0x7fffffff : lane + group * 64;
#pragma unroll
            for (int offset = 32; offset > 0; offset >>= 1) {
                const float other = __shfl_xor(value, offset, 64);
                const int other_id = __shfl_xor(id, offset, 64);
                if (other > value || (other == value && other_id < id)) { value = other; id = other_id; }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) if (id == lane + i * 64) keys[i] = -INFINITY;
            if (lane == slot) { chosen_id = id; chosen_probability = value; }
            total += value;
        }
        if (lane < picks) {
            ids[int64_t(token) * picks + lane] = chosen_id;
            weights[int64_t(token) * picks + lane] = chosen_probability / fmaxf(total, 6.103515625e-5f) * scale;
        }
    }
    if (thread == 0) __hip_atomic_store(arrivals + token, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

static bool q4_mxfp4_router_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_MXFP4_ROUTER_FUSE");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

static void init_q4_router_arrivals(const QwenConfig & config, size_t rows, DevBuf & arrivals, hipStream_t stream) {
    if (!config.qwen4 || config.n_embd != Q4_E || config.n_expert < 1 ||
        config.n_expert > 256 || config.n_expert_used < 1 ||
        config.n_expert_used > std::min(config.n_expert, 32)) return;
    arrivals.alloc(std::min<size_t>(rows, 64) * sizeof(unsigned int));
    G9_CK(hipMemsetAsync(arrivals.p, 0, arrivals.n, stream));
}

static bool try_q4_mxfp4_router(const DevBuf & arrivals, int nt, int mv_cols, const QwenConfig & config,
        const DevMat & gate, const DevMat & up, const DevMat & down, const float * router,
        const float * shared_router, const float * x, float * logits, int * ids, float * weights,
        float * shared_gate, hipStream_t stream) {
    if (!q4_mxfp4_router_enabled() || !arrivals.p || !router ||
        nt < 1 || nt > mv_cols || size_t(nt) > arrivals.n / sizeof(unsigned int) ||
        gate.L.type != GGML_TYPE_MXFP4 || up.L.type != GGML_TYPE_MXFP4 || down.L.type != GGML_TYPE_MXFP4) return false;
    const dim3 grid((config.n_expert + 3) / 4, nt);
    k_q4_expert_router<><<<grid, 256, 0, stream>>>(router, shared_router, x, config.n_expert, config.n_expert_used,
        config.expert_weights_scale, logits, arrivals.as<unsigned int>(), ids, weights, shared_gate);

    static const bool logged = [] {
        const char * value = getenv("G9_MXFP4_ROUTER_FUSE_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "MXFP4 MoE: launched fused router/selection\n");
        return true;
    }();
    (void) logged;
    return true;
}
