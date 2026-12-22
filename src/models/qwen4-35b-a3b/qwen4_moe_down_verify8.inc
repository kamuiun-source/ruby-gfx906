#include "qwen4_moe_down_verify8_device.inc"

// Startup opt-in (default off). Requires G9_MOE_FUSE and the eight-row
// G9_MTP_BUDGET verifier. The caller has checked all three v4 layouts.
static bool try_q4_moe_down_verify8(const DevMat & down, const DevMat & shared,
        const int * ids, const float * wts, const float * sg,
        const block_q8_1 * hq, const block_q8_1 * shq,
        float * dn, float * sh, float * out, hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_MOE_DOWN_VERIFY8");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled) return false;
    const auto launch = [&](auto type) {
        k_q4_down_verify8<decltype(type)::value><<<dim3(Q4_E / 64, 65), 64, 0, stream>>>(
            down.d, down.L.mat_bytes, down.L.rg_bytes, ids, hq, shared.mat(0), shared.L.rg_bytes, shq, dn, sh);
    };
    if (down.L.type == GGML_TYPE_Q5_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    else if (down.L.type == GGML_TYPE_Q6_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    else return false;

    // Same ordered expert reduction as k_q4_down. Reuse the unfused path's
    // scratch buffers. No atomics or per-batch allocations.
    k_moe_out<<<dim3(Q4_E / 256, 8), 256, 0, stream>>>(dn, 8, Q4_E, wts, nullptr, sh, sg, out, Q4_E);
    static const bool logged = [] {
        fprintf(stderr, "Qwen4 MoE: launched grouped down for 8-row MTP verification\n");
        return true;
    }();
    (void) logged;
    return true;
}
