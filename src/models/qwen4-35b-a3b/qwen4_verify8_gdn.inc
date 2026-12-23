// Startup opt-in, off by default. Only combine the existing GDN_COLS path
// with joint QKVZ projection. Use a slot-local scan length for ragged batches.
bool Qwen35::q4_verify8_gdn(int il, const VerifyBatch &batch, int64_t stride) {
    static const bool enabled = getenv("G9_QWEN4_VERIFY8_GDN") && atoi(getenv("G9_QWEN4_VERIFY8_GDN")) != 0;
    const bool pair = batch.count == 2 && verify_budget_pair() && batch.rows >= 4 && batch.rows <= 8;
    if (!enabled || (!pair && (batch.count < 3 || batch.count > 4 || batch.rows < 8 ||
        (batch.rows == 8 && batch.count != 4)))) return false;
    static const bool nb = getenv("G9_GDN_NB") && atoi(getenv("G9_GDN_NB")) != 0;
    static const int gc = getenv("G9_GDN_COLS") ? atoi(getenv("G9_GDN_COLS")) : 2;
    if (nb || gc < 1 || gc > 2 || pm_ <= 0) return false;

    constexpr int SV = 128, NM = NMAX > VMAX ? NMAX : VMAX;
    const int H = c_.ssm_v_heads, Hk = c_.ssm_k_heads, E = c_.n_embd;
    const int KD = Hk * SV, HS = H * SV, C = c_.conv_dim();
    if (c_.ssm_state != SV || c_.ssm_conv > 8 || KD != c_.key_dim() || HS != c_.ssm_inner ||
        stride != C + HS || gpf_.n < (size_t)batch.rows * (KD + HS) * sizeof(float)) return false;
    const DevMat &wa = M(L(il, "ssm_alpha.weight")), &wb = M(L(il, "ssm_beta.weight"));
    const auto type = wa.L.type;
    if (!wa.L.row || !wb.L.row || type != wb.L.type ||
        (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_BF16 && type != GGML_TYPE_F32)) return false;

    int r = 0;
    for (int i = 0; i < il; ++i) r += c_.is_recr[i] ? 1 : 0;
    if (r && qst_ != stride) return false;  // layer_gdn_n diagnoses inconsistent commit strides
    GdnVerify8 tab{};
    const size_t half = (size_t)C * (c_.ssm_conv - 1);
    int longest = 0;
    for (int i = 0; i < batch.count; ++i) {
        const auto &lane = batch.lanes[i];
        if (lane.width < 2 || lane.width > 4) return false;
        longest = std::max(longest, lane.width);
        const int s = lane.slot;
        auto &bank = verify_banks_[s];
        float *g = (s ? bank.gates : gsv_).as<float>() + r * gsv_per_;
        float *saved = (s ? bank.qkv : qkvs_).as<float>() + r * qkvs_per_;
        tab.lanes[i] = {st_conv(s)[il].as<float>() + (st_np(s) & 1) * half,
                        st_ssm(s)[il].as<float>(), saved, g, g + NM * KD, g + NM * (KD + HS),
                        lane.first, lane.width};
    }
    qst_ = stride;
    float *qs = gpf_.as<float>(), *so = qs + batch.rows * KD;
    const float *qkv = qkv_.as<float>();
    auto *pre = type == GGML_TYPE_F32 ? k_gdn_pf_pre<SV, 2, true> :
                type == GGML_TYPE_BF16 ? k_gdn_pf_pre<SV, 1, true> : k_gdn_pf_pre<SV, 0, true>;
    // Null K/V/gate arguments are supplied by the lane table in both kernels.
    pre<<<dim3(H, longest, batch.count), 512, 0, st_>>>(longest, q8_.as<block_q8_1>(), xn_.as<float>(), wa.mat(0), wb.mat(0),
        E / 32, wa.L.row_bytes, Vv(L(il, "ssm_dt.bias")), Vv(L(il, "ssm_a")), qkv, C, tab,
        Vv(L(il, "ssm_conv1d.weight")), c_.ssm_conv, KD, qs, nullptr, nullptr, nullptr, Hk, H, c_.eps, nullptr, stride);
    // Stage all of a slot's keys and queries in one LDS chunk. Shorter
    // slots mask their unused entries and never touch the next slot.
    auto *scan = longest == 2 ? k_gdn_pf_scan_c<SV, 256, 2, true, true> :
                               k_gdn_pf_scan_c<SV, 256, 4, true, true>;
    scan<<<dim3(H, 8, batch.count), 256, 0, st_>>>(longest, tab, qs, nullptr, nullptr,
        nullptr, so, Hk, H, 1.0f / sqrtf((float)SV), false);
    k_gdn_pf_post<SV><<<dim3(H, batch.rows), SV, 0, st_>>>(so, qkv + C, Vv(L(il, "ssm_norm.weight")),
        gn_.as<float>(), q8b_.as<block_q8_1>(), H, c_.eps, stride);

    if (pair) {
        static const int hit = fprintf(stderr, "[qwen4] packed GDN pair hit (2 slots, %d rows)\n", batch.rows);
        (void)hit;
    } else if (batch.rows == 8) {
        static const int hit = fprintf(stderr, "[qwen4] verify8 GDN hit (4 slots x 2 rows)\n");
        (void)hit;
    } else {
        static const int hit = fprintf(stderr, "[qwen4] packed GDN hit (%d slots, %d rows)\n", batch.count, batch.rows);
        (void)hit;
    }
    return true;
}
