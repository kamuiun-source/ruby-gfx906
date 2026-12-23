#pragma once
// Count every proposed token that reached verification, including rejected
// tails. Keep the variable-width path separate from the single/pair tail.
struct VerifyStats {
    int proposed = 0, accepted = 0, packed = 0, kept = 0, rounds = 0, peak = 0, overlap = 0;
    void record(int depth, int matched, int rows, bool reader = false) {
        proposed += depth;
        accepted += matched;
        if (rows) {
            packed += depth;
            kept += matched;
            ++rounds;
            if (reader) ++overlap;
            if (rows > peak) peak = rows;
        }
    }
    template<class Json> void append(Json &t) const {
        if (!proposed) return;
        t["mtp_proposed"] = proposed;
        t["mtp_accepted"] = accepted;
        t["mtp_packed_proposed"] = packed;
        t["mtp_packed_accepted"] = kept;
        t["mtp_packed_cycles"] = rounds;
        t["mtp_packed_reader_cycles"] = overlap;
        t["mtp_packed_peak_rows"] = peak;
    }
};
