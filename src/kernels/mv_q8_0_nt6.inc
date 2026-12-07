// Six-column V4 Q8_0 matvec for DFlash2 verification. Reuse the reference
// fast kernel's split-K partition, dot order, and final reduction.
static bool try_mv_q8_0_nt6(const DevMat & matrix, int64_t index, const void * input, int64_t input_stride,
                           float * output, int64_t output_stride, int columns, hipStream_t stream,
                           int splits, int64_t partial_stride) {
    constexpr int tokens = 6;
    const auto & layout = matrix.L;
    if (columns != tokens || layout.type != GGML_TYPE_Q8_0 || layout.row || g_generic) return false;

    static const bool enabled = [] {
        const char * value = getenv("G9_Q8_0_MV_NT6");
        return value && strcmp(value, "1") == 0 && !getenv("G9_V4_NT1") && !getenv("G9_FASTN_OLD");
    }();
    if (!enabled) return false;

    const int waves = waves_for(layout);
    k_mv_fastn<GGML_TYPE_Q8_0, tokens, 0><<<dim3(unsigned(layout.n_rg), splits), 64 * waves,
                                           tokens * waves * 64 * sizeof(float), stream>>>(
        matrix.mat(index), static_cast<const block_q8_1 *>(input), input_stride, output, output_stride,
        int(layout.N), int(layout.nsb_full), layout.rem, layout.W_tail, layout.rg_bytes, partial_stride);
    static const bool logged = [] {
        fprintf(stderr, "Q8_0 matvec: launched V4 with 6-token weight sharing\n");
        return true;
    }();
    (void) logged;
    return true;
}
