// Startup opt-in (default off). Keep the wide-kernel and generic overrides.
// This shape has one 32-weight chunk per lane and exactly one wave per row
// group. As in the 4+3 / 4+4 split, row_launch decodes each chunk before the
// column loop and reduces each column independently, in the same order.
static const bool g_qwen4_q6_head8 = [] {
    const char * value = getenv("G9_QWEN4_Q6_HEAD8");
    return value && strcmp(value, "1") == 0;
}();

template <int NT>
static bool mv_qwen4_q6_head(const DevMat & W, int64_t m, const block_q8_1 * y, int64_t ys,
        float * out, int64_t os, hipStream_t s) {
    const V4Layout & L = W.L;
    if (!g_qwen4_q6_head8 || !g_wide || g_generic || !L.row || L.r4 || L.type != GGML_TYPE_Q6_K ||
        L.K != 2048 || L.N != 248320 || L.n_mat != 1) return false;

    if (!row_launch<GGML_TYPE_Q6_K, NT>(W.mat(m), y, out, (int) L.K, (int) L.N, L.row_bytes, ys, os, s))
        return false;
    static const bool logged = [] {
        fprintf(stderr, "Qwen4 Q6_K ROW head: single pass nt=%d\n", NT);
        return true;
    }();
    (void) logged;
    return true;
}
