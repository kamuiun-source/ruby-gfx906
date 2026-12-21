// Sample exactly once from the target for each reached prefix. A matching
// proposal lets us use the following row. Never advance RNG on discarded rows.
static void dflash_sample_rows(Qwen35 & target, Sampler & sampler, Qwen4DFlash2::Verification & block) {
    const int k = sampler.topk_needed();
    const int vocab = target.n_vocab();
    const int rows = block.count + 1;
    std::vector<int32_t> ids(rows * k);
    std::vector<float> values(k ? rows * k : vocab);
    if (k) {
        target.topk_rows(target.logits_n(0), vocab, rows, k, ids.data(), values.data());
    }
    for (int i = 0; i < rows; ++i) {
        if (k) {
            block.next = sampler.sample_topk(ids.data() + i*k, values.data() + i*k, k);
        } else {
            // top_k disabled, >64 or G9_NO_TOPK: keep the entire distribution.
            G9_CK(hipMemcpyAsync(values.data(), target.logits_n(i), vocab * sizeof(float),
                                 hipMemcpyDeviceToHost, target.stream()));
            G9_CK(hipStreamSynchronize(target.stream()));
            block.next = sampler.sample(values.data());
        }
        sampler.accept(block.next);
        if (i == block.count || block.next != block.drafts[i]) break;
        ++block.accepted;
    }
}
