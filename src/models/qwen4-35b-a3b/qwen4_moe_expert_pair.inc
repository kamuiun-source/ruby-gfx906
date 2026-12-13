static bool q4_moe_gate_up_share_enabled(int nt) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_GATE_UP_SHARE");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled && nt >= 2 && nt <= 4;
}

static bool try_q4_moe_gate_up_share(int nt, ggml_type type,
        const DevMat & gate, const DevMat & up, const DevMat & shared_gate, const DevMat & shared_up,
        const int * ids, const block_q8_1 * input, block_q8_1 * hidden, block_q8_1 * shared_hidden,
        hipStream_t stream) {
    if (!q4_moe_gate_up_share_enabled(nt)) return false;
    constexpr int experts = 8, intermediate = 512;
    const int slots = nt * experts;
    const dim3 grid(intermediate / 64, slots + nt);
    const auto launch = [&](auto quant) {
        k_q4_gu<decltype(quant)::value, GGML_TYPE_Q8_0, true, true><<<grid, 512, 0, stream>>>(
            gate.d, up.d, gate.L.mat_bytes, gate.L.rg_bytes, ids, slots, experts, input,
            shared_gate.mat(0), shared_up.mat(0), shared_gate.L.rg_bytes, intermediate, hidden, shared_hidden);
    };
    if (type == GGML_TYPE_Q5_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    else launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    static const bool logged = [] {
        fprintf(stderr, "Qwen4 MoE: launched paired routed expert gate/up for DFlash2 verification\n");
        return true;
    }();
    (void) logged;
    return true;
}
