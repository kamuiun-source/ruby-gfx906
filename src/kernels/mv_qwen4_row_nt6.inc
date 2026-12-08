namespace {

template <ggml_type T, int Rows>
bool qwen4_launch_row_nt6(const DevMat & matrix, const block_q8_1 * input, float * output, hipStream_t stream) {
    constexpr int tokens = 6;
    // These projections have one ROW chunk per thread. Reject an
    // instance that spills instead of forcing it over the 4+2 path.
    static const bool fits = [] {
        hipFuncAttributes attributes{};
        return hipFuncGetAttributes(&attributes,
            (const void *) qwen4_k_row::fk::mmvq1_kernel<T, tokens, false, false, Rows, 1>) == hipSuccess &&
            attributes.localSizeBytes == 0;
    }();
    return fits && qwen4_k_row::row_launch1<T, tokens, false, Rows>(matrix.d, nullptr, input, output,
        int(matrix.L.K), int(matrix.L.N), matrix.L.row_bytes, matrix.L.K / QK8, matrix.L.N, stream);
}

template <ggml_type T>
bool qwen4_dispatch_row_nt6(const DevMat & matrix, const block_q8_1 * input, float * output, hipStream_t stream) {
    constexpr int tokens = 6;
    static const int rows = qwen4_k_row::row_rnc_auto<T, tokens>(2048);
    if (rows == 2) return qwen4_launch_row_nt6<T, 2>(matrix, input, output, stream);
    return qwen4_launch_row_nt6<T, 4>(matrix, input, output, stream) ||
           qwen4_launch_row_nt6<T, 2>(matrix, input, output, stream);
}

bool qwen4_row_nt6_suffix(const std::string & name, const char * suffix) {
    const auto size = strlen(suffix);
    return name.size() >= size && name.compare(name.size() - size, size, suffix) == 0;
}

} // namespace

bool qwen4_try_row_nt6(const std::string & name, const DevMat & matrix, const void * input,
                       float * output, int tokens, hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_ROW_NT6");
        return value && strcmp(value, "1") == 0 && !getenv("G9_ROW_RNC") && !getenv("G9_ROW_PERSIST");
    }();
    const auto & layout = matrix.L;
    if (!enabled || tokens != 6 || !layout.row || layout.r4 || layout.n_mat != 1 || layout.K != 2048) return false;

    if (name != "output.weight" && name != "token_embd.weight" &&
        !qwen4_row_nt6_suffix(name, ".attn_qkv.weight") &&
        !qwen4_row_nt6_suffix(name, ".attn_gate.weight")) return false;

    const auto * q8 = static_cast<const block_q8_1 *>(input);
    if (layout.type == GGML_TYPE_Q4_K) return qwen4_dispatch_row_nt6<GGML_TYPE_Q4_K>(matrix, q8, output, stream);
    if (layout.type == GGML_TYPE_Q6_K) return qwen4_dispatch_row_nt6<GGML_TYPE_Q6_K>(matrix, q8, output, stream);
    return false;
}
