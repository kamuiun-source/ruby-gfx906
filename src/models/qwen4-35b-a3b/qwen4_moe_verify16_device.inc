// Up to sixteen verification rows x eight experts. Keep the original LDS
// footprint by assigning one block to every eighth occurrence of an expert.
// Sparse repeats across the row 7/8 boundary still share their weight read.
struct Q4VerifyMatches {
    unsigned long long lo, hi;

    __device__ __forceinline__ bool start(const int *ids, int nz, int z, int expert) {
        const int lane = threadIdx.x & 63;
        lo = __ballot(ids[lane] == expert);
        hi = __ballot(lane + 64 < nz && ids[lane + 64] == expert);
        const auto before = (1ull << (z & 63)) - 1;
        const int rank = z < 64 ? __popcll(lo & before) : __popcll(lo) + __popcll(hi & before);
        if (z < 64) lo &= ~before;
        else { lo = 0; hi &= ~before; }
        return (rank & 7) == 0;
    }

    __device__ __forceinline__ bool more() const { return lo || hi; }

    __device__ __forceinline__ int next() {
        if (lo) {
            const int i = __ffsll(lo) - 1;
            lo &= lo - 1;
            return i;
        }
        const int i = 64 + __ffsll(hi) - 1;
        hi &= hi - 1;
        return i;
    }
};

// Called by the grouped gate/up kernel for the routed experts only. All
// waves agree on block ownership. Only thread zero writes the shared list.
static __device__ __forceinline__ bool q4_verify_gu_list(const int *ids, int nz, int z, int expert,
                                                         int *lst, int &nl) {
    Q4VerifyMatches m;
    if (!m.start(ids, nz, z, expert)) return false;
    if (!threadIdx.x) {
        int n = 0;
        do { lst[n++] = m.next(); } while (n < 8 && (m.lo || m.hi));
        nl = n;
    }
    return true;
}
