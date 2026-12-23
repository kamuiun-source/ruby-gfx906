// The existing batched router iterates over nt and has no fixed-size row
// arrays. Up to 65 projection and 16 waiting blocks on a single MI50.
static bool q4_verify16_rows(int nt) {
    return g_q4_slots && nt > 8 && nt <= 16;
}

// Preserve the eight-row kernel's 8-wave accumulation and the configured
// shared-expert group size. Only the routed expert index scan changes.
template <typename Index>
static void q4_verify16_gu(ggml_type tg, const DevMat &gate, const DevMat &up,
        const DevMat &sgate, const DevMat &sup, const Index *ids, const block_q8_1 *y,
        block_q8_1 *hq, block_q8_1 *shq, int nt, int sh, hipStream_t st) {
    const auto launch = [&](auto type) {
        k_q4_gu_g<decltype(type)::value, GGML_TYPE_Q8_0, 8, true, Index>
            <<<dim3(512 / 64, nt * 9), 512, 0, st>>>(gate.d, up.d, gate.L.mat_bytes,
                gate.L.rg_bytes, ids, nt * 8, 8, y, sgate.mat(0), sup.mat(0),
                sgate.L.rg_bytes, 512, hq, shq, nt, sh);
    };
    if (tg == GGML_TYPE_Q4_K) launch(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    else launch(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    static const int hit = fprintf(stderr, "Qwen4 MoE: grouped gate/up for wide MTP verification (nt=%d)\n", nt);
    (void)hit;
}
