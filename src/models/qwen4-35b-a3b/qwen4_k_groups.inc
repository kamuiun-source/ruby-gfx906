// Both consumers must be eligible before overwriting the router logits.
static bool q4_verify_grouped_down_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_MOE_DOWN_VERIFY8");
        return value && strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool q4_verify_groups_enabled() {
    static const bool enabled = [] {
        const char *value = getenv("G9_QWEN4_VERIFY_GROUPS");
        return value && !strcmp(value, "1");
    }();
    return enabled;
}

// Prompt-Omni and other K-quant models with ROW shared experts enter
// q4_k_ffn after the v4-shared dispatch falls through. Reuse its router
// and gates, but preserve the K FFN's own three-way split and ROW sums.
static bool try_q4_k_groups(int nt, int ne, DevBuf &scratch, DevBuf &routed,
        const DevMat &gate, const DevMat &up, const DevMat &down,
        const DevMat &sg, const DevMat &su, const DevMat &sd,
        const int *ids, const float *weights, const float *shared_gate,
        const void *input, void *hidden, void *shared_hidden, float *out, hipStream_t stream) {
    static const int sh = getenv("G9_GU_G") ? atoi(getenv("G9_GU_G")) : 2;
    static const int gmin = getenv("G9_GU_GMIN") ? atoi(getenv("G9_GU_GMIN")) : 8;
    const int nz = 8 * nt;
    if (!q4_verify_groups_enabled() || !q4_verify_grouped_down_enabled() ||
        nt < 8 || nt > 16 || ne != 256 || sh <= 0 || nt < gmin ||
        scratch.n < nz * sizeof(Q4VerifyGroup) || routed.n < nz * 2048 * sizeof(float)) return false;
    auto *groups = scratch.as<Q4VerifyGroup>();
    k_q4_verify_groups<<<nz,64,0,stream>>>(ids, nz, groups);
    qwen4_k_group_ffn(gate, up, down, sg, su, sd, groups, ids, weights, shared_gate, input,
                      hidden, shared_hidden, routed.as<float>(), out, nt, stream);
    return true;
}
