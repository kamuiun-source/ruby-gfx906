// Reuse k_q4_router_b's four-expert tile and load each weight once across
// columns. K FFN uses a scalar 64-stride dot, not that kernel's float4
// order. The shared expert also needs k_moe_route2's 256-thread reduction.
__global__ void __launch_bounds__(256) k_q4_k_router_b(const float * __restrict__ router,
        const float * __restrict__ x, float * __restrict__ logits, int nt) {
    const int expert = blockIdx.x * 4 + threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    const float *row = router + expert * Q4_E;
    float weights[Q4_E / 64];
#pragma unroll
    for (int k = 0; k < Q4_E / 64; ++k) weights[k] = row[lane + 64 * k];
    for (int t = 0; t < nt; ++t) {
        const float *input = x + t * Q4_E;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < Q4_E / 64; ++k) dot += weights[k] * input[lane + 64 * k];
#pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1) dot += __shfl_xor(dot, offset, 64);
        if (lane == 0) logits[t * 256 + expert] = dot;
    }
}

// The caller has checked Q4_K routed / ROW shared layouts and routing weights.
static bool try_q4_k_router_b(const DevBuf &arrivals, int nt, const QwenConfig &config,
        bool reader, const float *router, const float *shared_router, const float *x,
        float *logits, int *ids, float *weights, float *shared_gate, hipStream_t stream) {
    // Only opt in for the ROW K FFN. Leave the v4 router defaults unchanged.
    static const bool enabled = getenv("G9_ROUTER_B") && !strcmp(getenv("G9_ROUTER_B"), "1");
    static const bool verify = !getenv("G9_VERIFY_B") || atoi(getenv("G9_VERIFY_B")) != 0;
    if (!enabled || !q4_k_moe_enabled() || !arrivals.p || reader || config.n_embd != Q4_E ||
        config.n_expert != 256 || config.n_expert_used != 8 || nt < 2 || nt > 16 ||
        (!g_q4_slots && (!verify || nt > 8))) return false;

    // The stream orders selection after projection even with concurrent
    // draft work. No device-global counters or grid residency requirement.
    k_q4_k_router_b<<<64, 256, 0, stream>>>(router, x, logits, nt);
    k_moe_route2<<<nt, 256, 0, stream>>>(logits, 256, 8, config.expert_weights_scale,
            shared_router, x, Q4_E, ids, weights, shared_gate);
    return true;
}
