// The Q4_K_M trunk and its optional Q8_0 MTP layer keep their grouped
// matvecs and share the fused FP32 router with the MXFP4 decode path.
static bool q4_k_moe_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_FUSE");
        const char * master = getenv("G9_MOE_FUSE");
        return value && strcmp(value, "1") == 0 && (!master || atoi(master) != 0);
    }();
    return enabled;
}

static void init_q4_moe_router(const QwenConfig & config, size_t rows, DevBuf & arrivals, hipStream_t stream) {
    if (q4_k_moe_enabled() || q4_mxfp4_router_enabled())
        init_q4_router_arrivals(config, rows, arrivals, stream);
}

static bool try_q4_k_moe_router(const DevBuf & arrivals, int nt, int mv_cols, const QwenConfig & config,
        const DevMat & gate, const DevMat & up, const DevMat & down, const float * router,
        const float * shared_router, const float * x, const void * q8, void * expert_q8,
        float * logits, int * ids, float * weights, float * shared_gate, hipStream_t stream) {
    if (!q4_k_moe_enabled() || !arrivals.p || !router || config.gate_up_merged ||
        config.n_expert != 256 || config.n_expert_used != 8 ||
        nt < 1 || nt > mv_cols || size_t(nt) > arrivals.n / sizeof(unsigned int)) return false;
    const auto g = gate.L.type, d = down.L.type;
    if (up.L.type != g ||
        !((g == GGML_TYPE_Q4_K && (d == GGML_TYPE_Q4_K || d == GGML_TYPE_Q6_K)) ||
          (g == GGML_TYPE_Q8_0 && d == GGML_TYPE_Q8_0))) return false;

    const dim3 grid((config.n_expert + 3) / 4, nt);
    if (nt == 1 || !expert_q8) {
        k_q4_expert_router<><<<grid, 256, 0, stream>>>(router, shared_router, x,
            config.n_expert, config.n_expert_used, config.expert_weights_scale, logits,
            arrivals.as<unsigned int>(), ids, weights, shared_gate);
    } else {
        k_q4_expert_router<true><<<grid, 256, 0, stream>>>(router, shared_router, x,
            config.n_expert, config.n_expert_used, config.expert_weights_scale, logits,
            arrivals.as<unsigned int>(), ids, weights, shared_gate,
            static_cast<const uint32_t *>(q8), static_cast<uint32_t *>(expert_q8));
    }
    return true;
}
