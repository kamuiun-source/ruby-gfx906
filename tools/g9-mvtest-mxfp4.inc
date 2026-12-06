// G9_MMQ_MXFP4=1 g9-mvtest MODEL-trunk.gguf --mxfp4-mmq
// Direct comparison of both MoE item kernels using the same GPU-quantized
// activations and expert weights from the GGUF. The last case crops weight rows.
static bool check_mxfp4_mmq(const GGUFFile & file, const TensorInfo & tensor, int64_t rows, hipStream_t stream) {
    const int64_t K = tensor.ne[0];
    const int64_t last_expert = tensor.ne[2] * tensor.ne[3] - 1;
    const V4Layout layout = v4_layout(GGML_TYPE_MXFP4, K, rows, 2);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_MXFP4, K);
    const size_t expert_bytes = rows * row_bytes;
    std::vector<uint8_t> weights(2 * expert_bytes), packed(layout.bytes);
    memcpy(weights.data(), file.data(tensor), expert_bytes);
    memcpy(weights.data() + expert_bytes, file.data(tensor) + last_expert * tensor.ne[1] * row_bytes, expert_bytes);
    v4_pack(layout, weights.data(), packed.data());
    DevBuf dw(layout.bytes);
    G9_CK(hipMemcpy(dw.p, packed.data(), packed.size(), hipMemcpyHostToDevice));
    const DevMat matrix{layout, dw.as<uint8_t>()};
    const int cols = mv_mmq_cols(matrix), old_cols = mv_q8_items_nt(matrix);
    if (!cols || !old_cols) {
        fprintf(stderr, "%s: both item kernels must be available (set G9_MMQ_MXFP4=1)\n", tensor.name.c_str());
        return false;
    }

    if (cols % old_cols || 8 % old_cols) return false;
    const int first = 8, second = first + cols, tokens = second + 8;
    const int64_t x_stride = K + 32, out_stride = rows + 5;
    const float sentinel = -987654.0f;
    const std::vector<int> mmq_items{8 << 16, second, 0, 0, 1 | (cols << 16), first};
    std::vector<int> mv_items;
    for (int r = first; r < second; r += old_cols)
        mv_items.insert(mv_items.end(), {1, r});
    for (int r = second; r < tokens; r += old_cols)
        mv_items.insert(mv_items.end(), {0, r});
    DevBuf mmq_ids(mmq_items.size() * sizeof(int)), mv_ids(mv_items.size() * sizeof(int));
    G9_CK(hipMemcpy(mmq_ids.p, mmq_items.data(), mmq_ids.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(mv_ids.p, mv_items.data(), mv_ids.n, hipMemcpyHostToDevice));

    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> input(tokens * x_stride);
    for (float & value : input) value = normal(rng);
    std::vector<float> mmq_out(tokens * out_stride, sentinel), mv_out = mmq_out;
    DevBuf dx(input.size() * sizeof(float)), dq(q8_bytes(x_stride) * tokens);
    DevBuf mmq(mmq_out.size() * sizeof(float)), mv(mmq.n);
    G9_CK(hipMemcpy(dx.p, input.data(), dx.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(mmq.p, mmq_out.data(), mmq.n, hipMemcpyHostToDevice));
    G9_CK(hipMemcpy(mv.p, mv_out.data(), mv.n, hipMemcpyHostToDevice));
    quantize_q8_1(dx.as<float>(), dq.p, x_stride, tokens, stream);
    if (!mv_mmq_items(matrix, mmq_ids.as<int>(), mmq_items.size() / 2, dq.p, x_stride / 32,
            mmq.as<float>(), out_stride, stream) ||
        !mv_q8_items(matrix, mv_ids.as<int>(), mv_items.size() / 2, dq.p, x_stride / 32,
            mv.as<float>(), out_stride, stream)) return false;
    G9_CK(hipStreamSynchronize(stream));
    G9_CK(hipMemcpy(mmq_out.data(), mmq.p, mmq.n, hipMemcpyDeviceToHost));
    G9_CK(hipMemcpy(mv_out.data(), mv.p, mv.n, hipMemcpyDeviceToHost));

    double error_sq = 0, ref_sq = 0, max_error = 0, max_ref = 0;
    bool valid = true;
    for (int t = 0; t < tokens; ++t) {
        for (int64_t r = 0; r < out_stride; ++r) {
            const double ref = mv_out[t * out_stride + r], got = mmq_out[t * out_stride + r];
            if (t < first || r >= rows) {
                valid &= got == sentinel && ref == sentinel;
                continue;
            }
            valid &= std::isfinite(ref) && std::isfinite(got) && ref != sentinel && got != sentinel;
            const double error = std::abs(ref - got);
            error_sq += error * error;
            ref_sq += ref * ref;
            max_error = std::max(max_error, error);
            max_ref = std::max(max_ref, std::abs(ref));
        }
    }
    const double nmse = error_sq / ref_sq;
    const bool ok = valid && nmse < 1e-11 && max_error < 1e-5 * max_ref;
    printf("MXFP4 MMQ %-30s %lldx%lld cols %d: NMSE %.3e max abs %.3e max ref %.3e %s\n",
        tensor.name.c_str(), (long long) K, (long long) rows, cols, nmse, max_error, max_ref, ok ? "PASS" : "FAIL");
    return ok;
}

static int run_mxfp4_mmq_test(const char * model) {
    GGUFFile file;
    file.open(model);
    hipStream_t stream;
    G9_CK(hipStreamCreate(&stream));
    bool ok = true;
    for (const char * kind : {"gate", "up", "down"}) {
        const std::string suffix = std::string(".ffn_") + kind + "_exps.weight";
        const auto & tensors = file.tensors();
        const auto it = std::find_if(tensors.begin(), tensors.end(), [&](const auto & t) {
            return t.type == GGML_TYPE_MXFP4 && t.ne[0] % 128 == 0 && t.ne[2] * t.ne[3] > 1 &&
                t.name.size() >= suffix.size() && t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) == 0;
        });
        if (it == tensors.end()) {
            fprintf(stderr, "MXFP4 MMQ: missing MXFP4 %s expert tensor\n", kind);
            ok = false;
            continue;
        }
        ok &= check_mxfp4_mmq(file, *it, it->ne[1], stream);
        if (!strcmp(kind, "down") && it->ne[1] > 65) ok &= check_mxfp4_mmq(file, *it, 65, stream);
    }
    G9_CK(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
