__global__ void __launch_bounds__(64) k_q4_verify_groups(
        const int * __restrict__ ids, int nz, Q4VerifyGroup * __restrict__ groups) {
    const int z = blockIdx.x;
    const int expert = ids[z];
    Q4VerifyMatches match{};
    const bool owner = match.start(ids, nz, z, expert);
    if (threadIdx.x != 0) return;
    unsigned long long bits = ~0ull;
    if (owner) {
        bits = (unsigned)expert;
        match.next();  // z
        for (int j = 1; j < 8 && match.more(); ++j)
            bits |= (unsigned long long)(match.next() + 1) << (8 * j);
    }
    groups[z].bits = bits;
}

static __device__ __forceinline__ bool q4_verify_gu_list(const Q4VerifyGroup *groups, int nz, int z,
                                                         int expert, int *lst, int &nl) {
    Q4GroupRows m;
    if (!m.start(groups, nz, z, expert)) return false;
    if (threadIdx.x == 0) {
        int n = 0;
        do { lst[n++] = m.next(); } while (m.more());
        nl = n;
    }
    return true;
}
