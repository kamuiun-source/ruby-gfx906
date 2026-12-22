// A normal checkpoint assumes the attention prefix is still in the slot.
// An intervening request can overwrite every row, including QSA index keys.
std::vector<StateRegion> Qwen35::image_prefix_regions(int n) {
    if (!c_.qwen4 || split_ || comm_ || kvh_ || mtp_on_ || park_.size() != 1 || n <= 0 || n >= o_.n_ctx) return {};
    auto regions = state_regions();
    const size_t bytes = size_t(n) * c_.n_head_kv * kv_rb_;
    for (int il = 0; il < c_.n_layer; ++il) {
        if (c_.is_recr[il]) continue;
        if (bytes > kv_k_[il].n || bytes > kv_v_[il].n) return {};
        regions.push_back({kv_k_[il].p, bytes});
        regions.push_back({kv_v_[il].p, bytes});
        if (idx_on_) {
            const size_t row = size_t(c_.idx_dim) * 2;
            regions.push_back({ik_[il].p, row * n});
            const int pools = n / c_.idx_pool;
            if (pools) regions.push_back({ip_[il].p, row * pools});
        }
    }
    return regions;
}

void Qwen35::resume_image_prefix(const int32_t * tokens, int n) {
    set_n_past(n);
    set_pos_off(0);
    restore_checkpoint_prefix(tokens, n);
    // The position table is allocated lazily on the first image.
    q4_record_pool_positions(0, n);
}
