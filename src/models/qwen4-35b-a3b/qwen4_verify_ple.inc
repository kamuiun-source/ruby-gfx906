// G9_QWEN4_VERIFY_PLE=1 (startup, default off): batch the PLE lookup, upload,
// projections and gate, without concatenating the histories of adjacent lanes.
struct Q4VerifyPle {
    struct Lane {
        const float *history;
        int first, width;
    } lane[VerifyBatch::max_slots];
};

// Same tap order as k_ple_conv. Each block sees only one slot's history and
// this slot's pending rows. pn stays in packed order for commit_verify.
__global__ void k_q4_verify_ple_conv(Q4VerifyPle table, const float * __restrict__ pn,
        const float * __restrict__ pg, const float * __restrict__ w,
        float * __restrict__ residual, int channels, int taps, int dilation) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= channels) return;
    const auto &lane = table.lane[blockIdx.y];
    const int history = (taps - 1) * dilation;
    for (int t = 0; t < lane.width; ++t) {
        float y = 0.0f;
        for (int k = 0; k < taps; ++k) {
            const int o = t - (taps - 1 - k) * dilation;
            const float x = o >= 0 ? pn[(int64_t)(lane.first + o) * channels + c]
                                   : lane.history[(int64_t)(history + o) * channels + c];
            y += w[(int64_t)c * taps + k] * x;
        }
        const int64_t i = (int64_t)(lane.first + t) * channels + c;
        residual[i] += pg[i] + y / (1.0f + expf(-y));
    }
}

bool Qwen35::q4_verify_ple(const VerifyBatch &batch) {
    static const bool enabled = [] {
        const char *v = getenv("G9_QWEN4_VERIFY_PLE");
        return v && !strcmp(v, "1");
    }();
    if (!enabled || !pemb_t_ || pla_need_ || ple_n_ || ple_B_ || batch.rows > mv_cols_) return false;
    const int rows = batch.rows, E = c_.n_embd, HW = c_.hcw(), NP = c_.ple_ngram - 1;
    const size_t half = (size_t)(c_.ple_conv - 1) * c_.ple_ngram * HW;
    const size_t ebytes = (size_t)rows * E * sizeof(float), hbytes = (size_t)rows * HW * sizeof(float);
    if (prow_.size() < (size_t)rows * E || pemb_.n < ebytes || pval_.n < ebytes ||
        pkey_.n < hbytes || pn_.n < hbytes || pg_.n < hbytes || hres_.n < hbytes) return false;

    // Prompt-Omni uses Q4_K ROW projections. mv() quantizes all packed
    // activations once for both matrices. ROW's column batching preserves
    // the per-row chunk order and reduction tree. Keep other quantized
    // layouts on the per-slot path.
    const std::string p = L(c_.ple_layer, "ple_");
    const DevMat &key = M(p + "key.weight"), &value = M(p + "value.weight");
    const auto q4row = [](const DevMat &w) {
        return w.L.type == GGML_TYPE_Q4_K && w.L.row && !w.L.r4;
    };
    const bool q4 = q4row(key) && q4row(value);
    if (key.quant() || value.quant()) {
        if (!q4 || q8_.n < (size_t)rows * q8_bytes(E)) return false;
    }
    Q4VerifyPle table{};
    ple_bat_.resize((size_t)rows * (NP + 1));
    for (int i = 0; i < batch.count; ++i) {
        const auto &l = batch.lanes[i];
        const auto &parked = park_[l.slot];
        const auto &tokens = l.slot == slot_ ? ptok_ : parked.ptok;
        const auto &conv = l.slot == slot_ ? pconv_ : parked.pconv;
        const int side = l.slot == slot_ ? pcp_ : parked.pcp;
        if (tokens.size() < (size_t)NP || conv.n < 2 * half * sizeof(float)) return false;
        table.lane[i] = {conv.as<float>() + side * half, l.first, l.width};
        for (int j = 0; j < l.width; ++j) {
            int64_t *window = ple_bat_.data() + (size_t)(l.first + j) * (NP + 1);
            // forward_verify has already rejected invalid token IDs. Leave EOS
            // and missing predecessors intact for q4_ple_rows' cutoff logic.
            for (int k = 0; k <= NP; ++k) {
                const int pos = j + k;
                window[k] = pos < NP ? tokens[pos] : batch.tokens[l.first + pos - NP];
            }
        }
    }
    if (q4_ple_pf()) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint8_t *base = (pf_ ? *pf_ : f_).data(*pemb_t_);
        for (int b = 0; b < rows; ++b)
            q4_ple_want(c_, *pemb_t_, base, ple_bat_.data() + (size_t)b * (NP + 1), 0, 1);
        q4_table_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    }
    ple_B_ = ple_n_ = rows;
    ple_gather();
    mv(p + "key.weight", pemb_.as<float>(), E, pkey_.as<float>(), rows);
    mv(p + "value.weight", pemb_.as<float>(), E, pval_.as<float>(), rows);
    k_ple_gate<256><<<dim3(c_.hc, rows), 256, 0, st_>>>(pkey_.as<float>(), pval_.as<float>(), hres_.as<float>(),
        Vv(p + "norm_key.weight"), Vv(p + "norm_query.weight"), Vv(p + "norm_conv.weight"),
        pg_.as<float>(), pn_.as<float>(), E, c_.eps);
    k_q4_verify_ple_conv<<<dim3((HW + 255) / 256, batch.count), 256, 0, st_>>>(table,
        pn_.as<float>(), pg_.as<float>(), Vv(p + "conv1d.weight"), hres_.as<float>(), HW, c_.ple_conv, c_.ple_ngram);
    static const int hit = fprintf(stderr, "Qwen4 packed PLE: %d slots, %d rows, one upload, %s projections\n",
                                   batch.count, rows, q4 ? "Q4_K ROW" : "float");
    (void)hit;
    return true;
}
