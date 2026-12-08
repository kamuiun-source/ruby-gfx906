#pragma once

#include "mv.h"

namespace g9 {

bool qwen4_try_row_nt6(const std::string & name, const DevMat & matrix, const void * input,
                       float * output, int tokens, hipStream_t stream);

} // namespace g9
