// G9_MXFP4_DOWN=1 G9_MXFP4_DOWN_LOG=1 g9-mvtest MODEL-trunk.gguf --mxfp4-down
static int run_mxfp4_down_test(const char * model) {
    GGUFFile file;
    file.open(model);
    const TensorInfo & tensor = file.at("blk.0.ffn_down_exps.weight");
    const int64_t K = tensor.ne[0], N = tensor.ne[1], experts = tensor.ne[2] * tensor.ne[3];
    if (tensor.type != GGML_TYPE_MXFP4 || experts < 2 || K % 128) {
        fprintf(stderr, "Expected an MXFP4 down expert matrix with full v4 superblocks\n");
        return 1;
    }
    const V4Layout layout = v4_layout(tensor.type, K, N, 2);
    const size_t expert_bytes = tensor.row_bytes() * N;
    std::vector<uint8_t> weights(2 * expert_bytes), packed(layout.bytes);
    memcpy(weights.data(), file.data(tensor), expert_bytes);
    memcpy(weights.data() + expert_bytes, file.data(tensor) + (experts - 1) * expert_bytes, expert_bytes);
    v4_pack(layout, weights.data(), packed.data());
    DevBuf dw(layout.bytes);
    G9_CK(hipMemcpy(dw.p, packed.data(), packed.size(), hipMemcpyHostToDevice));
    const DevMat matrix{layout, dw.as<uint8_t>()};

    hipStream_t stream;
    G9_CK(hipStreamCreate(&stream));
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    constexpr int slots = 8;
    const int64_t in_stride = K + 32, out_stride = N + 3;
    constexpr float sentinel = -987654.0f;
    bool ok = true;
    for (const int tokens : {1, 2, 3}) {
        const int nz = tokens * slots;
        std::vector<int> ids(nz);
        for (int z = 0; z < nz; ++z) ids[z] = (z + z / slots) % 2;
        std::vector<float> x(nz * in_stride);
        for (float & value : x) value = normal(rng);
        std::vector<float> ref(nz * out_stride), got(ref.size());
        const std::vector<float> empty(ref.size(), sentinel);
        DevBuf dx(x.size() * sizeof(float)), dq(nz * q8_bytes(in_stride)), did(ids.size() * sizeof(int));
        DevBuf dy(ref.size() * sizeof(float));
        G9_CK(hipMemcpy(dx.p, x.data(), dx.n, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(did.p, ids.data(), did.n, hipMemcpyHostToDevice));
        quantize_q8_1(dx.as<float>(), dq.p, in_stride, nz, stream);
        G9_CK(hipStreamSynchronize(stream));

        const auto run = [&](bool generic, std::vector<float> & out) {
            G9_CK(hipMemcpy(dy.p, empty.data(), dy.n, hipMemcpyHostToDevice));
            mv_force_generic(generic);
            const bool launched = mv_q8_ids(matrix, did.as<int>(), nz, dq.p, in_stride / 32,
                dy.as<float>(), out_stride, stream);
            mv_force_generic(false);
            G9_CK(hipStreamSynchronize(stream));
            G9_CK(hipMemcpy(out.data(), dy.p, dy.n, hipMemcpyDeviceToHost));
            return launched;
        };
        if (!run(true, ref) || !run(false, got)) {
            fprintf(stderr, "Failed to launch an MXFP4 down kernel\n");
            ok = false;
            break;
        }

        double error_sq = 0, ref_sq = 0, max_abs = 0;
        int differences = 0;
        bool valid = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (i % out_stride >= size_t(N)) {
                valid &= got[i] == sentinel && ref[i] == sentinel;
                continue;
            }
            valid &= std::isfinite(got[i]) && std::isfinite(ref[i]) && got[i] != sentinel && ref[i] != sentinel;
            differences += memcmp(&got[i], &ref[i], sizeof(float)) != 0;
            const double error = double(got[i]) - ref[i];
            error_sq += error * error;
            ref_sq += double(ref[i]) * ref[i];
            max_abs = std::max(max_abs, std::abs(error));
        }
        const bool pass = valid && differences == 0 && ref_sq > 0;
        printf("MXFP4 down, %d token(s), %d slots: NMSE %.3e max abs %.3e bit differences %d %s\n",
            tokens, nz, error_sq / ref_sq, max_abs, differences, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    G9_CK(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
