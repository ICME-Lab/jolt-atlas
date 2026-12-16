// Distinct raw addresses inside each dense interval and in the exceptional tail.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <vector>
extern "C" void support(const int64_t *g, size_t n, int64_t *out) {
    constexpr int k = 23;
    std::vector<uint8_t> used(1 << k);
    std::unordered_set<int64_t> tail;
    int64_t peak = 0, total = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t x = g[i];
        peak = std::max(peak, std::abs(x));
        const auto j = static_cast<uint64_t>(x + (1 << (k - 1)));
        if (j < used.size()) {
            total += 1 - used[j];
            used[j] = 1;
        } else {
            tail.insert(x);
        }
    }
    out[0] = peak;
    out[1] = total + tail.size();
    int64_t inside = 0;
    int a = 0;
    for (int bits = 17; bits <= k; ++bits) {
        const int lim = 7 << (bits - 4);
        for (; a < lim; ++a) {
            inside += used[used.size()/2+a] + used[used.size()/2-1-a];
        }
        out[bits - 15] = out[1] - inside;
    }
}
