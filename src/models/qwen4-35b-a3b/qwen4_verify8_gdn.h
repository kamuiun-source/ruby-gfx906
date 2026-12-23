// The z dimension selects one slot. Keep token indices local to the slot
// so convolution and recurrence never read the previous slot's last row.
struct GdnVerify8 {
    struct Lane {
        const float *window;
        float *state, *saved, *k, *v, *g;
        int first, width;
    } lanes[4];

    template<class Q, class X, class Y>
    __device__ __forceinline__ const float *pre(
            Q &xq, X &xf, int nbE, X &qkv,
            int64_t stride, int channels, int key_dim, Y &qs, Y &ks, Y &vs, Y &gs) const {
        const auto &l = lanes[blockIdx.z];
        const int start = l.first;
        xq += start * nbE;
        xf += start * nbE * 32;
        qkv += start * stride;
        qs += start * key_dim;
        ks = l.k; vs = l.v; gs = l.g;
        // Commit reads only QKV. Preserve the merged stride, leaving Z in
        // the common projection for the packed post kernel.
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < channels; i += gridDim.x * blockDim.x) {
            const int64_t offset = blockIdx.y * stride + i;
            l.saved[offset] = qkv[offset];
        }
        return l.window;
    }

    template<class X, class Y>
    __device__ __forceinline__ float *scan(int &nt, X &qs, X &ks, X &vs,
                                         X &gs, Y &so, int key_dim, int inner) const {
        const auto &l = lanes[blockIdx.z];
        nt = l.width;
        qs += l.first * key_dim;
        so += l.first * inner;
        ks = l.k; vs = l.v; gs = l.g;
        return l.state;
    }
};
