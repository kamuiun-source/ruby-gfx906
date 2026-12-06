#include <cstdlib>
#include <cstdio>
#include <cstring>

static bool ggml_cuda_try_fattn_vision72_gfx906(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool enabled = [] {
        const char * value = std::getenv("G9_VISION_FA72");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_VEGA20) {
        return false;
    }

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    float max_bias, softcap;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(max_bias));
    std::memcpy(&softcap, dst->op_params + 2, sizeof(softcap));
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        q->ne[0] != 72 || q->ne[1] < 4096 || q->ne[1] != k->ne[1] || k->ne[1] != v->ne[1] ||
        q->ne[2] != k->ne[2] || k->ne[2] != v->ne[2] || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
        dst->src[3] || dst->src[4] || dst->src[5] || max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }

    // Use the reference tile and its occupancy when choosing the number
    // of key splits, so the specialization keeps the reduction order.
    constexpr int head = 72, warp = 32, queries = 64;
    const int nwarps = ggml_cuda_fattn_tile_get_nthreads(head, head, queries, GGML_CUDA_CC_VEGA20) / warp;
    const int keys = ggml_cuda_fattn_tile_get_nbatch_fa(head, head, queries, GGML_CUDA_CC_VEGA20);
    const fattn_kernel_t reference = flash_attn_tile<head, head, queries, 1, false>;
    const fattn_kernel_t tuned = flash_attn_tile<head, head, queries, 1, false, true>;
    launch_fattn<head, queries, 1>(ctx, dst, tuned, nwarps, 0, keys, true, true, false, false, warp, false, reference);
    static const bool logged = [] {
        std::fprintf(stderr, "G9_VISION_FA72: gfx906 vision flash attention with original split-key order\n");
        return true;
    }();
    GGML_UNUSED(logged);
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    return false;
#endif
}
