#include "ggml-backend.h"
#include <hip/hip_runtime_api.h>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g9 {

// Resolve the same HIP device ordinal Ruby uses for language-model inference.
static const char * configure_vision_backend(mtmd_context_params & params) {
    const char * flag = std::getenv("G9_VISION_GPU");
    params.use_gpu = flag && std::strcmp(flag, "1") == 0;
    if (!params.use_gpu) return "CPU";

    int device = 0;
    const hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess)
        throw std::runtime_error(std::string("Vision: cannot select the Ruby HIP device: ") + hipGetErrorString(status));
    const std::string name = "ROCm" + std::to_string(device);
    params.device = ggml_backend_dev_by_name(name.c_str());
    if (!params.device)
        throw std::runtime_error("Vision: " + name + " unavailable for G9_VISION_GPU=1; configure with -DGGML_HIP=ON");
    return ggml_backend_dev_name(params.device);
}

} // namespace g9
