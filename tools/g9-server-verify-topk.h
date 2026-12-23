#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "verify_batch.h"

// Target top-k for a single packed verification. All lanes must request the
// same K. Sampling, constraints and per-token logprobs stay in settle().
class VerifyTopK {
    static constexpr int max_k = 64;
    static constexpr int transfer = 512; // Qwen35::topk_enqueue pinned capacity
    std::array<int32_t, g9::VerifyBatch::max_rows * max_k> ids_;
    std::array<float, g9::VerifyBatch::max_rows * max_k> vals_;
    int k_ = 0, rows_ = 0;

    static int mode() {
        static const int enabled = [] {
            const char *v = std::getenv("G9_MTP_TOPK_BATCH");
            if (v && !std::strcmp(v, "1")) return 1;
            if (v && !std::strcmp(v, "2")) return 2; // debug: compare each lane
            return 0;
        }();
        return enabled;
    }

    template<class Model>
    void check(Model &model, const g9::VerifyBatch &batch) const {
        std::array<int32_t, (g9::VerifyBatch::max_drafts + 1) * max_k> ids;
        std::array<float, (g9::VerifyBatch::max_drafts + 1) * max_k> vals;
        for (int i = 0; i < batch.count; ++i) {
            const auto &l = batch.lanes[i];
            model.topk_rows(model.logits_n(l.first), model.n_vocab(), l.width, k_, ids.data(), vals.data());
            const int n = l.width * k_, at = l.first * k_;
            if (std::memcmp(ids.data(), ids_.data() + at, n * sizeof(int32_t)) ||
                std::memcmp(vals.data(), vals_.data() + at, n * sizeof(float))) {
                std::fprintf(stderr, "MTP top-k mismatch: slot=%d rows=%d first=%d width=%d K=%d\n",
                             l.slot, rows_, l.first, l.width, k_);
                throw std::runtime_error("MTP packed top-k differs from lane top-k");
            }
        }
    }

public:
    template<class Model, class Slots>
    const VerifyTopK *prepare(Model &model, const g9::VerifyBatch &batch, const Slots &slots) {
        if (!mode() || batch.count < 2 || batch.rows < 1 || batch.rows > g9::VerifyBatch::max_rows)
            return nullptr;
        for (int i = 0; i < batch.count; ++i) {
            const auto &s = slots[batch.lanes[i].slot];
            const int k = s.mode == 1 ? 1 : s.smp->topk_needed();
            if (k < 1 || k > max_k || (i && k != k_)) return nullptr;
            k_ = k;
        }
        // At K=20, even 16 rows fit in one transfer and stream sync.
        // Larger K can cross a lane boundary when split into two transfers.
        rows_ = batch.rows;
        const int step = transfer / k_;
        for (int first = 0; first < rows_; first += step) {
            model.topk_rows(model.logits_n(first), model.n_vocab(), std::min(step, rows_ - first),
                            k_, ids_.data() + first * k_, vals_.data() + first * k_);
        }
        if (mode() == 2) check(model, batch);
        static const int logged = std::fprintf(stderr,
            "g9-server: MTP packed top-k hit (%d lanes, %d rows, K=%d, %d transfers%s)\n",
            batch.count, rows_, k_, (rows_ + step - 1) / step, mode() == 2 ? ", bitwise check on" : "");
        (void)logged;
        return this;
    }

    bool copy(int first, int count, int k, int32_t *ids, float *vals) const {
        if (k != k_ || first < 0 || first + count > rows_) return false;
        std::copy_n(ids_.data() + first * k, count * k, ids);
        std::copy_n(vals_.data() + first * k, count * k, vals);
        return true;
    }
};
