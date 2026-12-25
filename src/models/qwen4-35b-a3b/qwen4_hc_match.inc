// Called inside hc_pre, after resolving Wd, Wu and the SLOW override.
// Use the same reduction and conversion boundaries as the unfused mixer.
// Unsupported shapes leave slow set so both projections use the reference.
if (!slow && q4_hc_match_mode() && Wd.L.type == GGML_TYPE_Q8_0 && Wu.L.type == GGML_TYPE_Q8_0) {
    slow = true;
    if (nt <= mv_cols_ && E == Q4_E && c.hc == Q4_HC && RK == Q4_RK &&
        Wd.L.K == HW && NL == RK + (inject ? c.hc : 0) && Wu.L.K == RK && Wu.L.N == HW) {
        // A 256-thread strided RMS reduction
        // follows k_hc_norm's accumulation order. Keep the FP32 result for mix
        // and quantize that same value once for down in this launch.
        if (q4_match_norm_enabled()) {
            k_q4_hc_match_norm<<<dim3(c.hc, nt), 256, 0, st_>>>(
                R, bo, q4_inj(), Vv(p + "norm.weight"), hxn_.as<float>(),
                static_cast<block_q8_1 *>(q8_.p), c.eps);
        } else {
            k_hc_post_norm<256><<<dim3(c.hc, nt), 256, 0, st_>>>(
                R, bo, q4_inj(), Vv(p + "norm.weight"), hxn_.as<float>(),
                static_cast<block_q8_1 *>(q8_.p), E, c.eps);
        }

        const bool split = q4_match_down_enabled() &&
                           try_q4_hc_match_down(Wd, q8_.p, hli_, nt, st_);
        if (!split) mv_q8(Wd, 0, q8_.p, HW / QK8, hli_.as<float>(), NL, nt, st_);

        // For the split path, finish the reference wave reduction before
        // applying 1/hc, SiLU and Q8_1 rounding. The old injection is no
        // longer needed after the preceding norm.
        k_hc_lo2<<<nt, RK, 0, st_>>>(hli_.as<float>(), split ? 8 : 1, int64_t(nt) * NL, NL, RK, c.hc,
                                    static_cast<block_q8_1 *>(q8b_.p), inject ? q4_inj() : nullptr);

        if (!q4_match_up_enabled(nt) ||
            !try_q4_hc_match_up(Wu, q8b_.p, hxn_.as<float>(), xn_.as<float>(), q8_.p, nt, st_)) {
            mv_q8(Wu, 0, q8b_.p, RK / QK8, hgate_.as<float>(), Wu.L.N, nt, st_);
            k_hc_mix<<<dim3(E / 256, nt), 256, 0, st_>>>(
                hxn_.as<float>(), hgate_.as<float>(), E, c.hc, xn_.as<float>(),
                static_cast<block_q8_1 *>(q8_.p));
        }
        q8_src_ = xn_.as<float>();
        return;
    }
}
