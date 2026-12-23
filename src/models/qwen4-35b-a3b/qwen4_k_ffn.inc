#include "qwen4_k_groups.inc"
#include "qwen4_k_router_b.inc"

static bool q4_k_ffn_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("G9_QWEN4_K_MOE_FFN");
        const char * master = getenv("G9_MOE_FUSE");
        return value && strcmp(value, "1") == 0 && (!master || atoi(master) != 0) &&
               !getenv("G9_SHEXP_SLOW") && !getenv("G9_MOE_CHECK") &&
               !getenv("G9_IDS_S") && !getenv("G9_IDS_SS") && !getenv("G9_IDS_RULE") && !getenv("G9_ROW_PERSIST");
    }();
    return enabled;
}

static bool q4_k_ffn_layout(const V4Layout & l, int k, int n) {
    const int block = l.type == GGML_TYPE_Q6_K ? 512 : 256;
    return !l.row && !l.rem && l.K == k && l.N == n && l.n_mat == 256 &&
           l.n_rg == n / 64 && l.nsb_full == k / block;
}

bool Qwen35::q4_k_ffn(int il, int nt, const DevMat & gate, const DevMat & up, const DevMat & down,
                      const float * router, const float * shared_router, const float * x,
                      int * ids, float * weights, float * shared_gate) {
    const auto t = down.L.type;
    if (!q4_k_ffn_enabled() || !router || !shared_router || !c_.qwen4 || c_.gate_up_merged || c_.n_expert_used != 8 ||
        nt < 1 || nt > mv_cols_ || gate.L.type != GGML_TYPE_Q4_K || up.L.type != gate.L.type ||
        (t != GGML_TYPE_Q4_K && t != GGML_TYPE_Q6_K) ||
        !q4_k_ffn_layout(gate.L, 2048, 512) || !q4_k_ffn_layout(up.L, 2048, 512) ||
        !q4_k_ffn_layout(down.L, 512, 2048)) return false;

    const auto & sg = M(L(il, "ffn_gate_shexp.weight"));
    const auto & su = M(L(il, "ffn_up_shexp.weight"));
    const auto & sd = M(L(il, "ffn_down_shexp.weight"));
    if (!sg.L.row || !su.L.row || !sd.L.row || sg.L.type != GGML_TYPE_Q4_K || su.L.type != GGML_TYPE_Q4_K ||
        sd.L.type != t || sg.L.r4 || su.L.r4 || sd.L.r4 || sg.L.row_bytes != su.L.row_bytes ||
        sg.L.K != 2048 || su.L.K != 2048 || sg.L.N != 512 || su.L.N != 512 ||
        sd.L.K != 512 || sd.L.N != 2048 || c_.n_ff < 512) return false;

    // These layouts have fewer than nine superblocks. The reference's
    // default grouped rule uses three waves, clamped to the block count.
    const int down_waves = down.L.nsb_full;
    const auto tuned = [](const DevMat & mat) {
        return tune_get(TUNE_IDS_S, mat.L.type, mat.L.N, mat.L.K) > 0;
    };
    if (tuned(gate) || tuned(down)) return false;
    if (!try_q4_k_router_b(mroute_arrivals_, nt, c_, o_.reader, router, shared_router, x,
            mlog_.as<float>(), ids, weights, shared_gate, st_) &&
        !try_q4_k_moe_router(mroute_arrivals_, nt, mv_cols_, c_, gate, up, down, router,
            shared_router, x, q8_.p, nullptr, mlog_.as<float>(), ids, weights, shared_gate, st_)) {
        k_router_f32<<<dim3(64, nt), 256, 0, st_>>>(router, x, 2048, 256, mlog_.as<float>());
        k_moe_route2<<<nt, 256, 0, st_>>>(mlog_.as<float>(), 256, 8, c_.expert_weights_scale,
            shared_router, x, 2048, ids, weights, shared_gate);
    }
    if (g_q4_slots && !verify_banks_.empty() &&
        try_q4_k_groups(nt, c_.n_expert, mlog_, mdn_, gate, up, down, sg, su, sd, ids, weights, shared_gate,
                        q8_.p, mhq_.p, q8b_.p, t_.as<float>(), st_)) return true;
    qwen4_k_gate_up(gate, up, ids, sg, su, q8_.p, mhq_.p, q8b_.p, nt, 3, st_);
    qwen4_k_down_sum(down, ids, weights, shared_gate, sd, mhq_.p, q8b_.p, t_.as<float>(),
                     nt, down_waves, st_);
    return true;
}
