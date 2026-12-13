// Apply the V4 activation-load path independently of the ROW FFN flag.
static bool q4_moe_v4_sload_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_V4_SLOAD");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool q4_moe_q6_down_v4_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_Q6_DOWN_V4");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

#include "qwen4_moe_expert_pair.inc"

static bool try_q4_moe_v4_sload(int nt, bool verify, ggml_type gate_type, ggml_type down_type,
        const DevMat & gate, const DevMat & up, const DevMat & down,
        const DevMat & shared_gate, const DevMat & shared_up, const DevMat & shared_down,
        const int * ids, const float * weights, const float * shared_scale,
        const block_q8_1 * input, block_q8_1 * hidden, block_q8_1 * shared_hidden,
        float * out, hipStream_t stream) {
    if (!verify || !q4_moe_v4_sload_enabled() ||
        shared_gate.L.type != GGML_TYPE_Q8_0) return false;
    constexpr int experts = 8, intermediate = 512;
    const int slots = nt * experts;
    const dim3 gate_grid(intermediate / 64, slots + nt);
    const dim3 down_grid(Q4_E / 64, nt);
    const auto launch_gate = [&](auto type) {
        k_q4_gu<decltype(type)::value, GGML_TYPE_Q8_0, true><<<gate_grid, 512, 0, stream>>>(
            gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, ids, slots, experts, input,
            shared_gate.mat(0), shared_up.mat(0), shared_gate.L.rg_bytes, intermediate, hidden, shared_hidden);
    };
    const auto launch_down = [&](auto type, auto partial) {
        k_q4_down<decltype(type)::value, GGML_TYPE_Q8_0, true, decltype(partial)::value><<<down_grid, 64 * (experts + 1), 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, weights, shared_scale, experts, intermediate,
            hidden, shared_down.mat(0), shared_down.L.rg_bytes, shared_hidden, out);
    };
    if (!try_q4_moe_gate_up_share(nt, gate_type, gate, up, shared_gate, shared_up, ids, input, hidden, shared_hidden, stream)) {
        if (gate_type == GGML_TYPE_Q5_K) launch_gate(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
        else launch_gate(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    }
    if (down_type == GGML_TYPE_Q5_K)
        launch_down(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{}, std::false_type{});
    else if (q4_moe_q6_down_v4_enabled()) {
        launch_down(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, std::true_type{});
        q4_log_moe_v4_q6_down(nt);
    } else
        launch_down(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{}, std::false_type{});
    return true;
}
