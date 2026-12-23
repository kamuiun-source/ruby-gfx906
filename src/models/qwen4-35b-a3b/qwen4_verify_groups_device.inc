// The table is indexed by original routed row. The first occurrence of
// each group owns its output tile. The low byte is the expert, followed
// by up to seven (row + 1) bytes in ascending order. The first row is
// implicit. 0xff in a row byte is impossible even at 16 x 8 rows.
struct Q4VerifyGroup {
    unsigned long long bits;
    __device__ __forceinline__ operator int() const { return (int)(bits & 255); }
};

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

// Reconstruct the original order, including the implicit owner, without
// re-reading the routing IDs or repeating either wave ballot per tile.
struct Q4GroupRows {
    unsigned long long rows;
    __device__ __forceinline__ bool start(const Q4VerifyGroup *groups, int, int z, int) {
        const auto bits = groups[z].bits;
        rows = (bits & ~255ull) | (unsigned)(z + 1);
        return bits != ~0ull;
    }
    __device__ __forceinline__ int next() {
        const int row = (int)(rows & 255) - 1;
        rows >>= 8;
        return row;
    }
    __device__ __forceinline__ bool more() const { return rows != 0; }
};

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
