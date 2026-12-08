bool Qwen35::q4_try_ssm_out_nt6(const DevMat & base, int rows) {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_SSM_OUT_NT6");
        return value && strcmp(value, "1") == 0 &&
               !getenv("G9_WAVES") && !getenv("G9_V4_NT1") && !getenv("G9_V4_SPILL");
    }();
    if (!enabled || !o_.dflash_verify || q4_attention_lora_ || rows != DFLASH_VERIFY_MAX ||
        rows > mv_cols_ || !q4_ssm_out_default_v4(base.L)) return false;

    qwen4_ssm_out_base(base, q8b_.p, t_.as<float>(), rows, st_);
    return true;
}
