static bool q4_ssm_out_default_v4(const V4Layout & layout) {
    return layout.type == GGML_TYPE_Q4_K && !layout.row && !layout.rem && layout.n_mat == 1 &&
           layout.K == 4096 && layout.N == 2048 && layout.n_rg == 32 && layout.nsb_full == 16 &&
           tune_get(TUNE_MV_S, layout.type, layout.N, layout.K) <= 0;
}

bool Qwen35::q4_try_ssm_out_lora(int layer, const DevMat & base, int rows) {
    static const bool enabled = [] {
        const char * value = getenv("G9_ATTENTION_LORA_SSM_OUT_FUSE");
        return value && strcmp(value, "1") == 0 &&
               !getenv("G9_WAVES") && !getenv("G9_V4_NT1") && !getenv("G9_V4_SPILL");
    }();
    const int max_rows = o_.dflash_verify ? verify_capacity() : 3;
    if (!enabled || !q4_attention_lora_ || rows < 1 || rows > max_rows || rows > mv_cols_ ||
        !q4_ssm_out_default_v4(base.L)) return false;

    const auto & lora = *q4_attention_lora_;
    if (lora.rank != 16) return false;
    const auto it = lora.matrices.find(L(layer, "ssm_out.weight"));
    if (it == lora.matrices.end()) return false;
    const auto & m = it->second;

    // A uses the original FP32 activation. The base projection still
    // consumes its already-prepared Q8_1 row.
    k_q4_lora_project<<<dim3(lora.rank, rows), q4_lora_threads, 0, st_>>>(
        m.a.as<float>(), gn_.as<float>(), lora.projected.as<float>(), m.input, lora.rank);
    qwen4_ssm_out_lora(base, q8b_.p, m.b.as<float>(), lora.projected.as<float>(),
                      lora.scale, t_.as<float>(), rows, st_);
    return true;
}

#include "qwen4_ssm_out_nt6.inc"
