// Share the original arithmetic and conv parity handling with the single-slot path.
template<int SV>
__global__ void __launch_bounds__(512) k_gdn_commit(const GdnCommitL *Ls, int a, int conv_dim, int KC,
        int key_dim, int64_t half, int pin, int pout, int Hk, int H, int64_t stride) {
    gdn_commit_body<SV>(Ls, a, conv_dim, KC, key_dim, half, pin, pout, Hk, H, stride);
}

struct Q4CommitGroup {
    struct Lane { const GdnCommitL *layers; int accepted, parity; };
    Lane lanes[VerifyBatch::max_slots];
};

__global__ void __launch_bounds__(512) k_q4_commit_group(Q4CommitGroup group, int conv_dim, int kc,
        int key_dim, int hk, int h, int64_t stride) {
    const auto lane = group.lanes[blockIdx.z];
    gdn_commit_body<128>(lane.layers, lane.accepted, conv_dim, kc, key_dim,
        (int64_t)conv_dim * (kc - 1), lane.parity, (lane.parity + lane.accepted) & 1, hk, h, stride);
}

// Only enable_verify_batch models can have a pending transaction. They have
// neither split/host KV nor DFlash state; the only other history is PLE.
bool Qwen35::q4_commit_packed(const int *keep) {
    static const bool enabled = [] {
        const char *e = getenv("G9_QWEN4_VERIFY_COMMIT");
        return e && !strcmp(e, "1");
    }();
    const VerifyBatch &b = verify_pending_;
    if (!enabled || b.count < 2 || nr_home_ <= 0 || split_ || ts_ || kvh_ || dfl_ || rs_ || comm_) return false;

    Q4CommitGroup group{};
    for (int i = 0; i < b.count; ++i) {
        const int s = b.lanes[i].slot;
        // Slot zero uses its native table, even when parked.
        const auto &table = s ? verify_banks_[s].table : (slot_ == s ? cl_ : park_[s].cl);
        if (!table.p || table.n < sizeof(GdnCommitL) * nr_home_) return false;
        group.lanes[i] = {static_cast<const GdnCommitL *>(table.p), keep[i], st_np(s) & 1};
    }
    const auto &c = c_;
    k_q4_commit_group<<<dim3(c.ssm_v_heads, nr_home_, b.count), 512, 0, st_>>>(
        group, c.conv_dim(), c.ssm_conv, c.key_dim(), c.ssm_k_heads, c.ssm_v_heads,
        qst_ > 0 ? qst_ : c.conv_dim());
    const int original = slot_;
    for (int i = 0; i < b.count; ++i) {
        const auto &lane = b.lanes[i];
        use_slot(lane.slot);
        if (c.ple_layer >= 0) ple_commit(b.tokens.data() + lane.first, keep[i], lane.first);
        n_past_ += keep[i];
    }
    use_slot(original);
    static const int hit = fprintf(stderr, "Qwen4 packed GDN commit hit (%d slots)\n", b.count);
    (void)hit;
    verify_pending_ = {};
    return true;
}
