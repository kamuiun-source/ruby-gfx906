#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g9 {
// Opt in to variable-width verification for two eligible writers. The
// regular scheduler still handles single writers and mixed requests.
inline bool verify_budget_pair() {
    static const bool on = [] {
        const char *enabled = std::getenv("G9_MTP_BUDGET");
        const char *pair = std::getenv("G9_MTP_BUDGET_PAIR");
        return enabled && std::atoi(enabled) == 1 && pair && !std::strcmp(pair, "1");
    }();
    return on;
}
inline int verify_budget_min_writers() { return verify_budget_pair() ? 2 : 3; }

// Startup opt-in, off by default. The server also requires a separate
// G9_OVERLAP reader. Never use this for an in-chunk yield on the same model.
inline bool verify_budget_overlap() {
    static const bool on = [] {
        const char *budget = std::getenv("G9_MTP_BUDGET");
        const char *flag = std::getenv("G9_MTP_BUDGET_OVERLAP");
        return budget && std::atoi(budget) == 1 && flag && !std::strcmp(flag, "1");
    }();
    return on;
}

// Independent of the number of plain-decode slots and single-sequence depth.
inline int verify_budget_rows() {
    static const int rows = [] {
        const char *enabled = std::getenv("G9_MTP_BUDGET");
        if (!enabled || std::atoi(enabled) != 1) return 8;
        const char *value = std::getenv("G9_MTP_BUDGET_ROWS");
        if (!value || !std::strcmp(value, "8")) return 8;
        if (!std::strcmp(value, "12")) return 12;
        if (!std::strcmp(value, "16")) return 16;
        throw std::invalid_argument("G9_MTP_BUDGET_ROWS must be 8, 12 or 16");
    }();
    return rows;
}

// One target row is always reserved per writer. Do not let the scheduling
// priority of one confident writer exceed the lane's draft storage.
inline bool can_extend_draft(int want, int allocated, int capacity) {
    return allocated < capacity && allocated < want;
}
}
