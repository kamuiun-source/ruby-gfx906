#pragma once
#include "mv.h"

namespace g9 {

// The table is indexed by original routed row. The first occurrence of
// each group owns its output tile. The low byte is the expert, followed
// by up to seven (row + 1) bytes in ascending order. The first row is
// implicit. 0xff in a row byte is impossible even at 16 x 8 rows.
struct Q4VerifyGroup {
    unsigned long long bits;
    __device__ __forceinline__ operator int() const { return (int)(bits & 255); }
};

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

void qwen4_k_group_ffn(const DevMat &gate, const DevMat &up, const DevMat &down,
        const DevMat &sg, const DevMat &su, const DevMat &sd, const Q4VerifyGroup *groups, const int *ids,
        const float *weights, const float *shared_gate, const void *input, void *hidden,
        void *shared_hidden, float *routed, float *out, int nt, hipStream_t stream);

} // namespace g9
