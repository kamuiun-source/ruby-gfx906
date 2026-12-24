// Deterministic packed verify/commit regression and short target timing test.
// Run once with stock flags and --write FILE. Repeat with --check FILE.
#include "device.h"
#include "qwen35.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace g9;
#include "g9-verify-wide.inc"
#include "g9-verify-hc.inc"

int main(int argc, char **argv) try {
    const bool shared = argc >= 4 && !std::strcmp(argv[3], "--check-shared");
    if ((argc != 5 && argc != 6) || (!shared && std::strcmp(argv[3], "--write") && std::strcmp(argv[3], "--check"))) {
        std::fprintf(stderr, "usage: g9-verify8 MODEL MTP --write|--check|--check-shared FILE [12|16|pairs|hc]\n");
        return 2;
    }
    const bool write = !std::strcmp(argv[3], "--write");
    std::fstream file(argv[4], std::ios::binary | (write ? std::ios::out | std::ios::trunc : std::ios::in));
    if (!file) throw std::runtime_error("cannot open reference file");
    GGUFFile f;
    f.open(argv[1]);
    const ModelConfig mc = load_config(f);
    if (!mc.qwen.qwen4) throw std::runtime_error("requires Qwen4");
    QwenOptions o;
    o.n_ctx = 24576;
    o.n_slots = 4;
    o.kv_q8 = o.load_mtp = true;
    o.mtp_path = argv[2];
    Qwen35 m(f, mc.qwen, o);
    if (argc == 6 && !std::strcmp(argv[5], "hc")) return verify_hc(m, file, write);
    if (!m.enable_verify_batch()) throw std::runtime_error("packed verification unavailable");
    std::array<int, 4> past{};
    for (int slot = 0; slot < 4; ++slot) {
        m.use_slot(slot);
        m.reset();
        past[slot] = 64 + slot * 3;
        std::vector<int32_t> prompt(past[slot]);
        for (int i = 0; i < past[slot]; ++i) prompt[i] = 500 + (i * 709 + slot * 71) % 30000;
        m.prefill(prompt.data(), past[slot], true);
    }
    // Exercise concurrent-safe dispatch with fixed inputs. The actual reader
    // runs only in the companion continuous server benchmark.
    m.card_shared = shared;
    if (argc == 6) {
        if (!write && !std::strcmp(argv[5], "pairs")) {
            if (!verify_budget_pair()) throw std::runtime_error("pair check requires G9_MTP_BUDGET_PAIR=1 and G9_MTP_BUDGET=1");
            return verify_wide(m,past,file,16,false,true);
        }
        const int limit = !std::strcmp(argv[5],"12") ? 12 : !std::strcmp(argv[5],"16") ? 16 : 0;
        if (!limit || (!write && verify_budget_rows()!=limit)) throw std::runtime_error("invalid wide test budget");
        return verify_wide(m,past,file,limit,write);
    }
    const auto st = m.stream();
    const size_t vocab = m.n_vocab();
    std::vector<float> result(vocab), ref(vocab);
    std::vector<double> times;
    int rows = 0, bad = 0;
    double max_err = 0;
    G9_CK(hipStreamSynchronize(st));
    for (int step = 0; step < 80; ++step) {
        // Include 3 writers with 6/7/8 rows, then 4 writers with 8.
        const int lanes = step < 16 && step % 4 != 3 ? 3 : 4;
        VerifyBatch batch;
        int keep[4]{};
        for (int i = 0; i < lanes; ++i) {
            const int s = (step + i * 3) % 4;
            const int depth = 1 + (lanes == 3 && i < step % 4);
            const int32_t y = 1000 + (step * 31 + s * 1021) % 8000;
            const int32_t drafts[] = {y + 51, y + 103};
            batch.add(s, y, drafts, depth);
            keep[i] = 1 + (step / 2 + i) % (depth + 1);
            past[s] += keep[i];
        }
        const auto t0 = std::chrono::steady_clock::now();
        m.forward_verify(batch);
        if (step < 24) {
            G9_CK(hipStreamSynchronize(st));
            for (int row = 0; row < batch.rows; ++row) {
                const size_t bytes = vocab * sizeof(float);
                G9_CK(hipMemcpy(result.data(), m.logits_n(row), bytes, hipMemcpyDeviceToHost));
                if (write) file.write(reinterpret_cast<const char *>(result.data()), bytes);
                else file.read(reinterpret_cast<char *>(ref.data()), bytes);
                if (!file) throw std::runtime_error("reference I/O failed");
                bool differs = false;
                for (size_t k = 0; k < vocab; ++k) {
                    if (!std::isfinite(result[k])) throw std::runtime_error("non-finite logit");
                    if (!write && std::memcmp(&result[k], &ref[k], sizeof(float))) {
                        differs = true;
                        max_err = std::max(max_err, std::abs(double(result[k]) - ref[k]));
                    }
                }
                if (differs && !bad++) std::fprintf(stderr, "first mismatch step=%d row=%d\n", step, row);
                ++rows;
            }
        }
        m.commit_verify(keep);
        G9_CK(hipStreamSynchronize(st));
        if (step >= 32) times.push_back(std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count());
        for (int s = 0; s < 4; ++s) {
            m.use_slot(s);
            if (m.n_past() != past[s]) throw std::runtime_error("incorrect commit length");
        }
    }
    if (!write && file.peek() != EOF) throw std::runtime_error("extra reference data");
    if (write && !file.flush()) throw std::runtime_error("reference flush failed");
    std::sort(times.begin(), times.end());
    std::printf("mode=%s rows=%d vocab=%zu mismatched_rows=%d max_abs=%.9g median_ms=%.4f\n",
                argv[3], rows, vocab, bad, max_err, (times[23]+times[24])*0.5);
    return bad != 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
