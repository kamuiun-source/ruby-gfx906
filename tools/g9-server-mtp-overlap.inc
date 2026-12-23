// Included in Engine. lend() stashes all hidden rows and moves the borrowed
// state to a separate instance. Until collect(), neither the packed lanes
// nor the model's restore slot may point there. Don't inspect the reader's
// mutable prompt or pending pairs, even if it has already finished on GPU.
bool budget_reader_ok(const std::vector<int> &active) const {
    if (rd_slot_ < 0) return true;
    if (!verify_budget_overlap() || !rd_ || !m_->card_shared || m_->slot() == rd_slot_) return false;
    for (int s : active) if (s == rd_slot_) return false;
    return true;
}

bool budget_overlap_logged_ = false;
void report_budget_overlap(const VerifyBatch &batch) {
    if (rd_slot_ < 0 || budget_overlap_logged_) return;
    budget_overlap_logged_ = true;
    fprintf(stderr, "g9-server: G9_MTP_BUDGET_OVERLAP=1 first packed commit, %d writers, %d rows, reader slot %d\n",
            batch.count, batch.rows, rd_slot_);
}
