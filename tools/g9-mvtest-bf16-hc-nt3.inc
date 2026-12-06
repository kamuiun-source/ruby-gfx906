// G9_BF16_HC_NT3=1 G9_BF16_HC_NT3_LOG=1 g9-mvtest MODEL.gguf --bf16-hc-nt3
static int run_bf16_hc_nt3_test(const char * model) {
    GGUFFile file;
    file.open(model);
    hipStream_t stream;
    G9_CK(hipStreamCreate(&stream));
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    constexpr float sentinel = -987654.0f;
    bool ok = true;

    // Exercise HC down with and without the four inject rows, and HC up.
    for (const char * name : {"blk.0.hc_attn_down_inject.weight",
                              "output_hc_down.weight", "blk.0.hc_attn_up.weight"}) {
        const TensorInfo & t = file.at(name);
        const int64_t K = t.ne[0], N = t.ne[1];
        if (t.type != GGML_TYPE_BF16 || t.ne[2] * t.ne[3] != 1 ||
            !((K == 8192 && (N == 260 || N == 256)) || (K == 256 && N == 8192))) {
            fprintf(stderr, "%s: expected a BF16 HC projection\n", name);
            ok = false;
            continue;
        }

        const V4Layout layout = v4_layout(t.type, K, N, 1);
        std::vector<uint8_t> packed(layout.bytes);
        v4_pack(layout, file.data(t), packed.data());
        DevBuf dw(layout.bytes);
        G9_CK(hipMemcpy(dw.p, packed.data(), dw.n, hipMemcpyHostToDevice));
        const DevMat matrix{layout, dw.as<uint8_t>()};

        const int64_t xs = K + 5, os = N + 3;
        std::vector<float> input(3 * xs), ref(3 * os), got(3 * os);
        for (float & value : input) value = normal(rng);
        const std::vector<float> empty(ref.size(), sentinel);
        DevBuf dx(input.size() * sizeof(float)), dy(ref.size() * sizeof(float));
        G9_CK(hipMemcpy(dx.p, input.data(), dx.n, hipMemcpyHostToDevice));

        const auto run = [&](bool generic, std::vector<float> & result) {
            G9_CK(hipMemcpy(dy.p, empty.data(), dy.n, hipMemcpyHostToDevice));
            mv_force_generic(generic);
            mv_f32(matrix, 0, dx.as<float>(), xs, dy.as<float>(), os, 3, stream);
            mv_force_generic(false);
            G9_CK(hipStreamSynchronize(stream));
            G9_CK(hipMemcpy(result.data(), dy.p, dy.n, hipMemcpyDeviceToHost));
        };
        run(true, ref);
        run(false, got);

        int differences = 0;
        bool valid = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (i % os >= size_t(N)) {
                valid &= got[i] == sentinel && ref[i] == sentinel;
                continue;
            }
            valid &= std::isfinite(got[i]) && std::isfinite(ref[i]) && got[i] != sentinel && ref[i] != sentinel;
            differences += memcmp(&got[i], &ref[i], sizeof(float)) != 0;
        }
        const bool pass = valid && differences == 0;
        printf("BF16 HC %-33s %lld x %lld: %d differing outputs %s\n",
            name, (long long)K, (long long)N, differences, pass ? "PASS" : "FAIL");
        ok &= pass;
    }
    G9_CK(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
