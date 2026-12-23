// Compare the very same lanes, first as two independent old-style batches
// (each <= 8 rows), then in a single wide pass. Independent commits seed
// the next step so a stale recurrent state also affects later comparisons.
static int verify_wide(Qwen35 &m, std::array<int,4> past, std::fstream &file,
                       int limit, bool write, bool pairs = false) {
    // Reuse a saved reference split into pairs to test the new pair path
    // directly, including unequal widths and partial commits.
    const bool split = write || pairs;
    const int vocab = m.n_vocab();
    std::vector<float> got(vocab), ref(vocab);
    int rows = 0, bad = 0;
    double error = 0;
    for (int step = 0; step < 32; ++step) {
        const int total = step < 24 ? 8 + step % (limit - 7) : limit;
        const int group = split ? 2 : 4;
        for (int start = 0; start < 4; start += group) {
            VerifyBatch batch(split ? 8 : limit);
            int keep[4]{};
            for (int i = start; i < start + group; ++i) {
                const int s = (step + 3*i) % 4;
                const int pos = (i + step/3) % 4;
                const int depth = 1 + (step % 2 ? std::clamp(total - 8 - 2*pos, 0, 2)
                                                : (total - 8)/4 + (pos < total % 4));
                const int32_t y = 1000 + step*31 + s*1021;
                const int32_t drafts[] = {y+51,y+103,y+155};
                batch.add(s, y, drafts, depth);
                past[s] += keep[i-start] = 1 + (step/2 + i) % (depth+1);
            }
            m.forward_verify(batch);
            G9_CK(hipStreamSynchronize(m.stream()));
            const size_t bytes = got.size()*sizeof(float);
            for (int r=0; r<batch.rows; ++r, ++rows) {
                G9_CK(hipMemcpy(got.data(),m.logits_n(r),bytes,hipMemcpyDeviceToHost));
                if (write) file.write(reinterpret_cast<const char *>(got.data()),bytes);
                else file.read(reinterpret_cast<char *>(ref.data()),bytes);
                if (!file) throw std::runtime_error("wide reference I/O");
                if (!write && std::memcmp(got.data(),ref.data(),bytes)) {
                    if (bad++ == 0) std::fprintf(stderr,"first mismatch step=%d row=%d width=%d\n",step,r,total);
                }
                for (int k=0;k<vocab;++k) {
                    if (!std::isfinite(got[k])) throw std::runtime_error("nonfinite wide logit");
                    if (!write) error=std::max(error,std::abs(double(got[k])-ref[k]));
                }
            }
            m.commit_verify(keep);
            for (int s=0;s<4;++s) {
                m.use_slot(s);
                if (m.n_past()!=past[s]) throw std::runtime_error("wrong committed length");
            }
        }
    }
    G9_CK(hipStreamSynchronize(m.stream()));
    if (write ? !file.flush() : file.peek()!=EOF) throw std::runtime_error("reference file length");
    std::printf("limit=%d split=%d rows=%d vocab=%d mismatched_rows=%d max_abs=%.9g\n",limit,split,rows,vocab,bad,error);
    return bad != 0;
}
