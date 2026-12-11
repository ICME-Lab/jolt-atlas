#pragma once

#include <cstddef>
#include <cmath>

namespace qwen_cuda {

struct AttentionWindow {
    unsigned recent{};
    size_t offset{};
    static constexpr unsigned sinks = 32;

    __host__ __device__ unsigned live(unsigned row) const {
        return recent && row + 1 > recent + sinks ? recent + sinks : row + 1;
    }

    __host__ __device__ size_t pairs(unsigned rows) const {
        const unsigned missing = recent && rows > recent + sinks ? rows - recent - sinks : 0;
        return (size_t(rows) * (rows + 1) - size_t(missing) * (missing + 1)) / 2;
    }

    __host__ __device__ unsigned key(unsigned row, unsigned rank) const {
        return recent && rank >= sinks && row + 1 > recent + sinks
            ? row + 1 - recent + rank - sinks : rank;
    }

    __host__ __device__ unsigned rank(unsigned row, unsigned key) const {
        if (key > row) return unsigned(-1);
        if (!recent || key < sinks || row + 1 <= recent + sinks) return key;
        const unsigned start = row + 1 - recent;
        return key >= start ? key - start + sinks : unsigned(-1);
    }
};

__device__ inline unsigned window_row(AttentionWindow window, size_t index) {
    if (window.recent) {
        const unsigned cap = window.recent + AttentionWindow::sinks;
        const size_t first = window.pairs(cap);
        if (index >= first) return cap + unsigned((index - first) / cap);
    }
    unsigned row = unsigned((sqrt(8.0 * double(index) + 1.0) - 1.0) / 2.0);
    if (window.pairs(row) > index) --row;
    if (window.pairs(row + 1) <= index) ++row;
    return row;
}

__device__ inline unsigned window_head(const AttentionWindow* windows, unsigned n, size_t index) {
    unsigned first = 0, last = n;
    while (first + 1 < last) {
        const unsigned mid = first + (last - first) / 2;
        if (index < windows[mid].offset) last = mid;
        else first = mid;
    }
    return first;
}

} // namespace qwen_cuda
