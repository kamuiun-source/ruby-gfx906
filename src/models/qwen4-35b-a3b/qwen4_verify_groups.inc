// Startup opt-in (default off). Requires the existing grouped gate/up
// and grouped down paths. Router logits have no readers after selection.
// mlog_ belongs to this model instance, and all launches use its stream.
static bool try_q4_verify_groups(int nt, int experts, int sh, int gmin, DevBuf &scratch,
        const DevMat &gate, const DevMat &up, const DevMat &down,
        const DevMat &sgate, const DevMat &sup, const DevMat &sdown,
        const int *ids, const float *wts, const float *sg, const block_q8_1 *y,
        block_q8_1 *hq, block_q8_1 *shq, float *dn, float *shared, float *out, hipStream_t st) {
    static const bool enabled = [] {
        const char *value = getenv("G9_QWEN4_VERIFY_GROUPS");
        return value && !strcmp(value, "1");
    }();
    const int nz = nt * 8;
    if (!enabled || nt < 8 || nt > 16 || experts > 256 || sh <= 0 || nt < gmin ||
        scratch.n < nz * sizeof(Q4VerifyGroup) || !q4_verify_grouped_down_enabled()) return false;
    auto *groups = scratch.as<Q4VerifyGroup>();
    k_q4_verify_groups<<<nz, 64, 0, st>>>(ids, nz, groups);
    q4_verify16_gu(gate.L.type, gate, up, sgate, sup, groups, y, hq, shq, nt, std::min(sh, 8), st);
    static const int hit = fprintf(stderr, "Qwen4 MoE: shared gate/up and down groups (nt=%d)\n", nt);
    (void)hit;
    return try_q4_moe_down_verify8(nt, down, sdown, groups, wts, sg, hq, shq, dn, shared, out, st);
}
