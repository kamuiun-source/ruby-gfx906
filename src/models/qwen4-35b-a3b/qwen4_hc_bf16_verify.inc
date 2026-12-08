template <int Rows>
static void q4_hc_bf16_launch_verify_shared(const DevMat & up, const float * partial,
        const float * normalized, int low_rows, float * inject, float * out,
        block_q8_1 * q8, hipStream_t stream) {
    k_q4_hc_bf16_up_mix_shared<Rows><<<Q4_E / hc_bf16_shared_cols, hc_bf16_shared_threads, 0, stream>>>(
        up.mat(0), up.L.rg_bytes, partial, normalized, low_rows, inject, out, q8);
}

static bool q4_hc_bf16_launch_verify4(bool dflash, int rows, const DevMat & up,
        const float * partial, const float * normalized, int low_rows, float * inject,
        float * out, block_q8_1 * q8, hipStream_t stream) {
    if (!dflash || rows != 4) return false;
    q4_hc_bf16_launch_verify_shared<4>(up, partial, normalized, low_rows, inject, out, q8, stream);
    return true;
}

static bool q4_hc_bf16_is_verify5(bool dflash, int rows) {
    return dflash && rows == 5;
}

static void q4_hc_bf16_launch_verify5(const DevMat & down, const DevMat & up, const float * normalized,
        float * partial, int low_rows, float * inject, float * out, block_q8_1 * q8, hipStream_t stream) {
    const dim3 grid(down.L.n_rg, hc_bf16_down_waves);
    k_q4_hc_bf16_down<5><<<grid, 64, 0, stream>>>(down.mat(0), down.L.rg_bytes, normalized, partial, low_rows);
    q4_hc_bf16_launch_verify_shared<5>(up, partial, normalized, low_rows, inject, out, q8, stream);
}
