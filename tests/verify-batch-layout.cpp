// Host-only contract between proposer, ragged verifier and independent commits.
#include "verify_batch.h"
#include <algorithm>
#include <array>
#include <cassert>

int main() {
    using g9::VerifyBatch;
    using Counts = std::array<int, VerifyBatch::max_slots>;
    auto rejects = [](auto f) {
        try { f(); } catch (const std::invalid_argument &) { return true; }
        return false;
    };
    for (int budget : {8, 12, 16}) {
    int cases = 0, overflow = 0;
    for (int n = 2; n <= 4; ++n) for (int reverse : {0,1}) {
        // Each lane has 2+3+4 combinations of proposal and committed length.
        int limit = 1;
        for (int i=0; i<n; ++i) limit *= 9;
        for (int code=0; code<limit; ++code) {
            VerifyBatch b(budget);
            Counts keep{}, depth{};
            int remaining = code, rows = 0;
            for (int i=0; i<n; ++i) {
                int s = reverse ? n-1-i : i;
                const int option = remaining % 9;
                remaining /= 9;
                depth[s] = option < 2 ? 1 : option < 5 ? 2 : 3;
                keep[i] = 1 + option - (option < 2 ? 0 : option < 5 ? 2 : 5);
                const int32_t drafts[] = {100*s+1,100*s+2,100*s+3};
                if (rows+depth[s]+1 > budget) {
                    assert(rejects([&]{ b.add(s, 100*s, drafts, depth[s]); }));
                    assert(b.count == i && b.rows == rows);
                    ++overflow;
                    break;
                }
                b.add(s, 100*s, drafts, depth[s]);
                auto l = b.lanes[i];
                assert(l.first == rows && l.slot == s && l.width == depth[s]+1);
                for (int j = 0; j < l.width; ++j, ++rows) {
                    assert(b.slots[rows] == s && b.offsets[rows] == j);
                    assert(b.tokens[rows] == 100*s+j);
                }
            }
            if (b.count < n) continue;
            assert(b.rows == rows && b.count == n);
            b.check_commits(keep.data());
            for (int i = 0; i < n; ++i) for (int bad : {0,b.lanes[i].width+1}) {
                Counts invalid = keep;
                invalid[i] = bad;
                assert(rejects([&]{ b.check_commits(invalid.data()); }));
            }
            const int32_t t[] = {1,2,3};
            assert(rejects([&]{ b.add(0, 0, t, 1); }));
            if (n==4) assert(rejects([&]{ b.add(4, 0, t, 1); }));
            ++cases;
        }
    }
    assert(cases + overflow == 14742 && (overflow > 0) == (budget < 16));
    }
    assert(rejects([] { VerifyBatch invalid(9); }));
    VerifyBatch b;
    const int32_t t[] = {1};
    assert(rejects([&]{ b.add(-1, 0, t, 1); }));
    assert(rejects([&]{ b.add(4, 0, t, 1); }));
    assert(rejects([&]{ b.add(0, 0, t, 0); }));
    assert(rejects([&]{ b.add(0, 0, nullptr, 1); }));
}
