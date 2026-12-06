// Use the existing v4 BF16 kernel for all three short MTP columns.
// The same lanes and split-K reduction preserve each column's summation order.
static bool mv_bf16_hc_nt3(const DevMat & W, int64_t m, const float * x, int64_t xs,
        float * out, int64_t os, int nt, hipStream_t stream) {
    const V4Layout & L = W.L;
    if (nt != 3 || g_generic || L.type != GGML_TYPE_BF16 || L.row || L.rem != 0) return false;
    const bool down = L.K == 8192 && (L.N == 256 || L.N == 260);
    const bool up = L.K == 256 && L.N == 8192;
    if (!down && !up) return false;

    static const bool enabled = [] {
        const char * value = getenv("G9_BF16_HC_NT3");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled) return false;
    launch_f<GGML_TYPE_BF16, 3>(W, m, x, xs, out, os, stream);

    static const bool logged = [] {
        const char * value = getenv("G9_BF16_HC_NT3_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "Qwen4 HC: launched 3-column BF16 matvec\n");
        return true;
    }();
    (void) logged;
    return true;
}
