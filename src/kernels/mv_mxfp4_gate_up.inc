#include "mv_mxfp4_gate_up_share.inc"

// Opt-in grouped gate/up matvec for full MXFP4 v4 superblocks.
__global__ void __launch_bounds__(512)
k_mv_mxfp4_gate_up(const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,
        size_t mat_bytes, const int * __restrict__ ids, int nz,
        const block_q8_1 * __restrict__ y, int64_t ys, float * __restrict__ gate_out,
        float * __restrict__ up_out, int64_t os, int rows, int nsb, size_t rg_bytes) {
    const bool is_up = blockIdx.z >= unsigned(nz);
    const int slot = blockIdx.z - (is_up ? nz : 0);
    const uint8_t * base = (is_up ? up : gate) + size_t(ids[slot]) * mat_bytes + blockIdx.x * rg_bytes;
    const CAS int * q8 = (const CAS int *) (y + slot * ys);
    mxfp4_ids_body(base, q8, (is_up ? up_out : gate_out) + slot * os, rows, nsb);
}

static bool mxfp4_gate_up(const DevMat & A, const DevMat & B, const int * ids, int nz,
        const block_q8_1 * y, int64_t ys, float * oa, float * ob, int64_t os, int waves,
        hipStream_t stream) {
    static const bool enabled = [] {
        const char * value = getenv("G9_MXFP4_GATE_UP");
        return value && strcmp(value, "1") == 0;
    }();
    const V4Layout & L = A.L;
    if (!enabled || g_generic || L.type != GGML_TYPE_MXFP4 || L.rem != 0 || B.L.rem != 0) return false;
    if (try_mxfp4_gate_up_share(A, B, ids, nz, y, ys, oa, ob, os, waves, stream)) return true;
    const dim3 grid(unsigned(L.n_rg), 1, unsigned(2 * nz));
    k_mv_mxfp4_gate_up<<<grid, 64 * waves, 64 * waves * sizeof(float), stream>>>(
        A.d, B.d, L.mat_bytes, ids, nz, y, ys, oa, ob, os, int(L.N), int(L.nsb_full), L.rg_bytes);

    static const bool logged = [] {
        const char * value = getenv("G9_MXFP4_GATE_UP_LOG");
        if (value && strcmp(value, "1") == 0)
            fprintf(stderr, "MXFP4 MoE: launched specialized gate/up\n");
        return true;
    }();
    (void) logged;
    return true;
}
