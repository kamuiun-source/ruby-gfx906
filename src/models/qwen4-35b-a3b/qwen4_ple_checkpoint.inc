// Save a canonical PLE convolution half so restoring a device checkpoint
// doesn't also need to save the host ping-pong selector.
void Qwen35::prepare_checkpoint() {
    if (!pconv_.p || pcp_ == 0) return;
    const size_t bytes = pconv_.n / 2;
    G9_CK(hipMemcpyAsync(pconv_.p, pconv_.as<uint8_t>() + bytes, bytes, hipMemcpyDeviceToDevice, st_));
    pcp_ = 0;
}

// Recreate PLE's history from the checkpoint prefix. The server uses a
// negative cache ID for each image row, while PLE hashes the model's image ID.
void Qwen35::restore_checkpoint_prefix(const int32_t * tokens, int n) {
    if (!pconv_.p) return;
    pcp_ = 0;
    const int history = (int) ptok_.size();
    for (int i = 0; i < history; ++i) {
        const int p = n - history + i;
        ptok_[i] = p < 0 ? -1 : (tokens[p] < 0 ? c_.ple_img : tokens[p]);
    }
}
