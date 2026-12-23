// ROW views differ from the v4 projections in q4_qkvz_mat: the reduction
// tree does not depend on N. Both views are contiguous in the source GGUF.
// Only opt in if every recurrent layer can use the same saved QKV stride.
bool Qwen35::q4_row_gdn_eligible() {
    const char *flag = getenv("G9_QWEN4_VERIFY8_GDN");
    if (!flag || !atoi(flag) || !fuse_ || q4_attention_lora_ ||
        (getenv("G9_QKVZ") && !atoi(getenv("G9_QKVZ"))) ||
        (getenv("G9_QKVZ_N") && !atoi(getenv("G9_QKVZ_N")))) return false;
    const int stride = c_.conv_dim() + c_.ssm_inner;
    if (c_.n_embd != 2048 || stride != 12288 || qkvs_per_ < (size_t)NMAX * stride ||
        qkv_.n < (size_t)verify_budget_rows() * stride * sizeof(float)) return false;
    for (int il = 0; il < c_.n_layer; ++il) {
        if (!c_.is_recr[il]) continue;
        const auto &v = M(L(il, "attn_qkv_gate.weight")).L;
        const auto &a = M(L(il, "ssm_alpha.weight")).L;
        const auto &b = M(L(il, "ssm_beta.weight")).L;
        if (!v.row || v.r4 || v.n_mat != 1 || v.K != c_.n_embd || v.N != stride ||
            (v.type != GGML_TYPE_Q4_K && v.type != GGML_TYPE_Q6_K) ||
            !a.row || !b.row || a.type != b.type ||
            (a.type != GGML_TYPE_F32 && a.type != GGML_TYPE_Q8_0 && a.type != GGML_TYPE_BF16)) return false;
    }
    return true;
}

bool Qwen35::q4_verify_row_gdn(int il, const VerifyBatch &batch) {
    if (!verify_row_gdn_ || (batch.count == 3 && batch.rows <= 8)) return false;
    const auto &w = M(L(il, "attn_qkv_gate.weight"));
    if (!q4_project_qkvz(&w, batch.rows)) return false;
    if (!q4_verify8_gdn(il, batch, w.L.N)) {
        q8_src_ = nullptr;
        return false;
    }
    out_gdn(il, batch.rows);
    static const int hit = fprintf(stderr, "Qwen4 packed ROW QKV/Z and GDN hit (%d rows)\n", batch.rows);
    (void)hit;
    q8_src_ = nullptr;
    return true;
}
