#include "mv_qwen4_verify16.h"

bool Qwen35::q4_try_ssm_out_nt6(const DevMat & base, int rows) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_SSM_OUT_NT6");
        return value && strcmp(value, "1") == 0 &&
               !getenv("G9_WAVES") && !getenv("G9_V4_NT1") && !getenv("G9_V4_SPILL");
    }();
    // k_qwen4_ssm_out maps one token to grid.y, so it also covers packed
    // batches in one launch with the same eight-wave reduction as NT6.
    const bool packed = rows >= 8 && rows <= VerifyBatch::max_rows && MvVerify16Scope::active_rows == rows;
    const bool dflash = o_.dflash_verify && rows == DFLASH_VERIFY_MAX;
    if (!enabled || (!packed && !dflash) || q4_attention_lora_ ||
        rows > mv_cols_ || !q4_ssm_out_default_v4(base.L)) return false;

    qwen4_ssm_out_base(base, q8b_.p, t_.as<float>(), rows, st_);
    if (packed) {
        static const int hit = fprintf(stderr, "Qwen4 packed ssm_out: Q4_K v4 first nt=%d\n", rows);
        (void)hit;
    }
    return true;
}
