static bool q4_hc_bf16_nt6_enabled(int nt) {
    static const bool enabled = [] {
        const char * value = getenv("G9_HC_BF16_FUSE_NT6");
        return value && strcmp(value, "1") == 0;
    }();
    return nt == Qwen35::DFLASH_VERIFY_MAX && enabled;
}

static void q4_hc_bf16_launch_nt6(const DevMat & down, const DevMat & up, const float * normalized,
                                  float * partial, int rows, float * inject, float * out, block_q8_1 * q8,
                                  hipStream_t stream) {
    constexpr int nt = Qwen35::DFLASH_VERIFY_MAX;
    const dim3 down_grid(down.L.n_rg, hc_bf16_down_waves);
    k_q4_hc_bf16_down<nt><<<down_grid, 64, 0, stream>>>(
        down.mat(0), down.L.rg_bytes, normalized, partial, rows);
    k_q4_hc_bf16_up_mix_shared<nt><<<Q4_E / hc_bf16_shared_cols, hc_bf16_shared_threads, 0, stream>>>(
        up.mat(0), up.L.rg_bytes, partial, normalized, rows, inject, out, q8);
    static const bool logged = [] {
        const char * value = getenv("G9_HC_BF16_FUSE_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "Qwen4 HC: launched fused BF16 mixer with 6-token weight sharing\n");
        return true;
    }();
    (void) logged;
}
