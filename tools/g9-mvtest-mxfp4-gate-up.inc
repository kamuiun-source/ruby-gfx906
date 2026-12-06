// G9_MXFP4_GATE_UP=1 g9-mvtest MODEL-trunk.gguf --mxfp4-gate-up
static int run_mxfp4_gate_up_test(const char * model) {
    GGUFFile file;
    file.open(model);
    const TensorInfo & gate = file.at("blk.0.ffn_gate_exps.weight");
    const TensorInfo & up = file.at("blk.0.ffn_up_exps.weight");
    const int64_t K = gate.ne[0], N = gate.ne[1], experts = gate.ne[2] * gate.ne[3];
    if (gate.type != GGML_TYPE_MXFP4 || up.type != gate.type || up.ne[0] != K ||
        up.ne[1] != N || up.ne[2] * up.ne[3] != experts || experts < 2 || K % 128) {
        fprintf(stderr, "Expected matching MXFP4 gate/up expert matrices\n");
        return 1;
    }

    const V4Layout layout = v4_layout(gate.type, K, N, 2);
    const size_t expert_bytes = gate.row_bytes() * N;
    const auto upload = [&](const TensorInfo & tensor, DevBuf & device) {
        std::vector<uint8_t> weights(2 * expert_bytes), packed(layout.bytes);
        memcpy(weights.data(), file.data(tensor), expert_bytes);
        memcpy(weights.data() + expert_bytes, file.data(tensor) + (experts - 1) * expert_bytes, expert_bytes);
        v4_pack(layout, weights.data(), packed.data());
        G9_CK(hipMemcpy(device.p, packed.data(), packed.size(), hipMemcpyHostToDevice));
    };
    DevBuf gate_buffer(layout.bytes), up_buffer(layout.bytes);
    upload(gate, gate_buffer);
    upload(up, up_buffer);
    const DevMat g{layout, gate_buffer.as<uint8_t>()}, u{layout, up_buffer.as<uint8_t>()};

    hipStream_t stream;
    G9_CK(hipStreamCreate(&stream));
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    constexpr int slots = 8;
    const int64_t out_stride = N + 3;
    const float sentinel = -987654.0f;
    bool ok = true;
    for (const int tokens : {1, 2, 3}) {
        const int nz = tokens * slots;
        const int activation_rows = tokens == 1 ? 1 : nz;
        std::vector<int> ids(nz);
        for (int z = 0; z < nz; ++z) ids[z] = (z + z / slots) % 2;
        std::vector<float> x(activation_rows * K);
        for (float & value : x) value = normal(rng);
        std::vector<float> gate_ref(nz * out_stride), up_ref(gate_ref.size()), gate_out(gate_ref.size()), up_out(gate_ref.size());
        const std::vector<float> empty(gate_ref.size(), sentinel);
        DevBuf dx(x.size() * sizeof(float)), dq(activation_rows * q8_bytes(K)), did(ids.size() * sizeof(int));
        DevBuf dg(gate_ref.size() * sizeof(float)), du(dg.n);
        G9_CK(hipMemcpy(dx.p, x.data(), dx.n, hipMemcpyHostToDevice));
        G9_CK(hipMemcpy(did.p, ids.data(), did.n, hipMemcpyHostToDevice));
        quantize_q8_1(dx.as<float>(), dq.p, K, activation_rows, stream);
        G9_CK(hipStreamSynchronize(stream));

        const auto run = [&](bool generic, std::vector<float> & out_g, std::vector<float> & out_u) {
            G9_CK(hipMemcpy(dg.p, empty.data(), dg.n, hipMemcpyHostToDevice));
            G9_CK(hipMemcpy(du.p, empty.data(), du.n, hipMemcpyHostToDevice));
            mv_force_generic(generic);
            const bool launched = mv_q8_ids2(g, u, did.as<int>(), nz, dq.p, tokens == 1 ? 0 : K / 32,
                dg.as<float>(), du.as<float>(), out_stride, stream);
            mv_force_generic(false);
            G9_CK(hipStreamSynchronize(stream));
            G9_CK(hipMemcpy(out_g.data(), dg.p, dg.n, hipMemcpyDeviceToHost));
            G9_CK(hipMemcpy(out_u.data(), du.p, du.n, hipMemcpyDeviceToHost));
            return launched;
        };
        if (!run(true, gate_ref, up_ref) || !run(false, gate_out, up_out)) {
            fprintf(stderr, "Failed to launch an MXFP4 gate/up kernel\n");
            ok = false;
            break;
        }
        const auto compare = [&](const char * kind, const std::vector<float> & ref, const std::vector<float> & got) {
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
            printf("MXFP4 %s, %d token(s), %d slots: NMSE %.3e max abs %.3e bit differences %d %s\n",
                kind, tokens, nz, error_sq / ref_sq, max_abs, differences, pass ? "PASS" : "FAIL");
            return pass;
        };
        ok &= compare("gate", gate_ref, gate_out);
        ok &= compare("up", up_ref, up_out);
    }
    G9_CK(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
