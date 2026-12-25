// Use contiguous groups of eight for vector I/O and q8_1_store8. Only the
// RMS reduction needs the original strided layout. Stage the post values
// (not their squares) in LDS to preserve k_hc_norm's multiply-add rounding.
__global__ void __launch_bounds__(256) k_q4_hc_match_norm(
        float * __restrict__ R, const float * __restrict__ bo, const float * __restrict__ inj,
        const float * __restrict__ w, float * __restrict__ y, block_q8_1 * __restrict__ q, float eps) {
    static_assert(Q4_E == 2048 && Q4_HC == 4);
    __shared__ float sh[4];
    __shared__ float4 post[Q4_E / 4];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int row = t * Q4_HC + s;
    float4 *xr = reinterpret_cast<float4 *>(R + row * Q4_E) + 2 * tid;
    const float4 *wr = reinterpret_cast<const float4 *>(w + s * Q4_E) + 2 * tid;
    const float4 wa = wr[0], wb = wr[1];
    const float weight[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    float4 a = xr[0], b = xr[1];
    if (bo) {
        const float4 *br = reinterpret_cast<const float4 *>(bo + t * Q4_E) + 2 * tid;
        const float4 ba = br[0], bb = br[1];
        const float wi = 2.0f * (1.0f / (1.0f + expf(-inj[row])));
        a.x += ba.x * wi; a.y += ba.y * wi; a.z += ba.z * wi; a.w += ba.w * wi;
        b.x += bb.x * wi; b.y += bb.y * wi; b.z += bb.z * wi; b.w += bb.w * wi;
        xr[0] = a;
        xr[1] = b;
    }
    post[2 * tid] = a;
    post[2 * tid + 1] = b;
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x = reinterpret_cast<const float *>(post)[tid + 256 * j];
        // Unrolling can change contraction. Match each fused RMS step explicitly.
        ss = fmaf(x, x, ss);
    }
    ss = block_sum<256>(ss, sh);
    const float sc = rsqrtf(ss / Q4_E + eps);
    float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = sc * v[j] * weight[j];
    float4 *out = reinterpret_cast<float4 *>(y + row * Q4_E) + 2 * tid;
    out[0] = make_float4(v[0], v[1], v[2], v[3]);
    out[1] = make_float4(v[4], v[5], v[6], v[7]);
    q8_1_store8(v, q + row * (Q4_E / 32), tid);
}
