#pragma once
#include "mv.h"
#include "mv_qwen4_k_groups.h"

namespace g9 {

void qwen4_k_gate_up(const DevMat & gate, const DevMat & up, const int * ids,
                    const DevMat & shared_gate, const DevMat & shared_up, const void * input,
                    void * hidden, void * shared_hidden, int nt, int waves, hipStream_t stream);
void qwen4_k_down_sum(const DevMat & down, const int * ids, const float * weights,
                      const float * shared_gate, const DevMat & shared_down, const void * hidden, const void * shared_hidden,
                      float * output, int nt, int waves, hipStream_t stream);

} // namespace g9
