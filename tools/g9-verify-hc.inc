// Hold token IDs, chunk sizes and commit positions fixed across HC modes.
// Compare every FP32 logit (including its sign bit) before sampling.
static int verify_hc(Qwen35 &m, std::fstream &file, bool write) {
    std::vector<float> row(m.n_vocab()), ref(row.size());
    int rows = 0, bad = 0;
    auto compare = [&](const float *ptr, int size, const char *stage, int width) {
        const size_t bytes = size * sizeof(float);
        G9_CK(hipMemcpyAsync(row.data(), ptr, bytes, hipMemcpyDeviceToHost, m.stream()));
        G9_CK(hipStreamSynchronize(m.stream()));
        for (int i = 0; i < size; ++i)
            if (!std::isfinite(row[i])) throw std::runtime_error("non-finite HC logit");
        if (write) file.write(reinterpret_cast<const char *>(row.data()), bytes);
        else {
            file.read(reinterpret_cast<char *>(ref.data()), bytes);
            if (!file) throw std::runtime_error("short HC reference");
            if (std::memcmp(row.data(), ref.data(), bytes) && !bad++)
                std::fprintf(stderr,"first HC mismatch stage=%s width=%d row=%d\n",stage,width,rows);
        }
        ++rows;
    };
    m.use_slot(0);
    m.reset();
    std::vector<int32_t> ids(512);
    for (int i = 0; i < int(ids.size()); ++i) ids[i] = 500 + (i * 709 + 71) % 30000;
    int pos = 129;
    compare(m.prefill(ids.data(), pos, true), m.n_vocab(), "prefill", pos);
    const float *hidden = m.hpend();
    int pairs = 1;
    for (int step = 0; step < 30; ++step) {
        const int n = 1 + step % 5;
        const auto *draft = m.mtp(hidden, &ids[pos - pairs + 1], pairs, pos - pairs + 1, true);
        compare(draft, m.mtp_nlog(), "MTP", pairs);
        m.forward_n(&ids[pos], n);
        for (int i = 0; i < n; ++i) compare(m.logits_n(i), m.n_vocab(), "verify", n);
        pairs = step % 2 ? n : std::max(1, n-1);
        m.commit(pairs);
        hidden = m.h_n(0);
        pos += pairs;
    }
    if (write && !file.flush()) throw std::runtime_error("HC reference write failed");
    if (!write && file.peek() != EOF) throw std::runtime_error("extra HC reference data");
    std::printf("HC rows=%d vocab=%d mismatched_rows=%d\n", rows, int(m.n_vocab()), bad);
    return bad != 0;
}
