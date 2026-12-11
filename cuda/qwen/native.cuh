#pragma once

#include "forward.cuh"

#include <array>
#include <istream>
#include <vector>

namespace qwen_cuda {

struct NativeDigits {
    ForwardDigits forward;
    std::vector<AttentionRow> attention;
    std::vector<AttentionWindow> windows;
    size_t score_rows{};
    std::array<size_t, 4> banks{};
    size_t rows{};
    unsigned exponent_chunks{};
    size_t derived_group{}, digit_group{};
    std::vector<Digits> derived;
    std::vector<unsigned> derived_source;
    std::vector<size_t> derived_length;
    std::vector<SelectorWrite> writes;
};

// Parse the host layout emitted by qwen3-layer --cuda-selector-layout.
// Device memory holds one key byte per v16 selector row, in commitment order.
// Pass a null key pointer to obtain the required allocation size.
bool read_native_digits(std::istream& input, ForwardShape shape, uint8_t* keys, size_t capacity,
                        NativeDigits& result);

} // namespace qwen_cuda
