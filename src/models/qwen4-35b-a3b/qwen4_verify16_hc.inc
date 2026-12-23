#include "qwen4_verify_hc_tile.inc"

// Same four-wave sum as the eight-row path. One weight load for up to
// sixteen columns. No padding of the last ragged batch in global memory.
static void q4_hc_down_wide(const DevMat &w, const block_q8_1 *input, float *part,
                            int64_t stride, int width, int rows, hipStream_t stream) {
    if (try_q4_hc_down_tile(w, input, part, stride, width, rows, stream)) return;
    const dim3 grid((unsigned)w.L.n_rg, 12);
    if (rows <= 12)
        k_hc_down_b<3,12><<<grid,256,0,stream>>>(w.mat(0),w.L.rg_bytes,input,part,stride,width,rows);
    else
        k_hc_down_b<3,16><<<grid,256,0,stream>>>(w.mat(0),w.L.rg_bytes,input,part,stride,width,rows);
}
