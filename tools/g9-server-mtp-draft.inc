// Included in Engine. 1 packs the MTP layer, 2 also checks every final
// residual against the serial calls. Only used by G9_MTP_BUDGET.
bool prepare_draft_batch(const std::vector<int> &active, const Proposals &result, int d,
                         const bool *more, int *index, int &count) {
    static const int mode = getenv("G9_MTP_DRAFT_BATCH") ? atoi(getenv("G9_MTP_DRAFT_BATCH")) : 0;
    if (mode != 1 && mode != 2) return false;
    auto &m = *m_;
    Qwen35::DraftLane lanes[VerifyBatch::max_slots];
    int n = 0;
    for (int i = 0; i < (int)active.size(); ++i) {
        if (!more[i]) continue;
        Slot &s = S_[active[i]];
        const int np = d ? 1 : (int)s.pt.size();
        const float *h = d ? m.hcat() + i*m.h_width() : s.ph;
        lanes[n] = {active[i], i, np, d ? d : 1-np, h, d ? &result[i].drafts[d-1] : s.pt.data()};
        index[n++] = i;
    }
    if (n < 2 || !m.mtp_draft_batch(lanes, n, mode == 2)) return false;
    count = n;
    return true;
}
