// Opt-in grouped down matvec for full MXFP4 v4 superblocks.
// Each expert slot already has its own quantized SwiGLU output.
__global__ void __launch_bounds__(512)
k_mv_mxfp4_down(const uint8_t * __restrict__ weights, size_t mat_bytes,
        const int * __restrict__ ids, const block_q8_1 * __restrict__ y, int64_t ys,
        float * __restrict__ out, int64_t os, int rows, int nsb, size_t rg_bytes) {
    const int slot = blockIdx.z;
    const uint8_t * base = weights + size_t(ids[slot]) * mat_bytes + blockIdx.x * rg_bytes;
    const CAS int * q8 = (const CAS int *) (y + slot * ys);
    mxfp4_ids_body(base, q8, out + slot * os, rows, nsb);
}

static bool mxfp4_down(const DevMat & W, const int * ids, int nz,
        const block_q8_1 * y, int64_t ys, float * out, int64_t os, int waves, hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_MXFP4_DOWN");
        return value && strcmp(value, "1") == 0;
    }();
    const V4Layout & L = W.L;
    if (!enabled || g_generic || L.type != GGML_TYPE_MXFP4 || L.rem != 0) return false;
    const dim3 grid(unsigned(L.n_rg), 1, unsigned(nz));
    k_mv_mxfp4_down<<<grid, 64 * waves, 64 * waves * sizeof(float), stream>>>(
        W.d, L.mat_bytes, ids, y, ys, out, os, int(L.N), int(L.nsb_full), L.rg_bytes);

    static const bool logged = [] {
        const char * value = getenv("G9_MXFP4_DOWN_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "MXFP4 MoE: launched specialized down\n");
        return true;
    }();
    (void) logged;
    return true;
}
