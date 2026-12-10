#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include "round_math.cuh"

namespace akita_cuda { struct Duplex; }

namespace qwen_cuda {

struct Column {
    const uint64_t* base{};
    const Ext* extension{};
    Ext constant{};
    const int32_t* integers{};
    const uint8_t* keys{};
    // Native key columns represent one lane polynomial when lanes is given,
    // or the numeric key when it is null. Implicit padding is public.
    const Ext* lanes{};
    size_t live{SIZE_MAX};
    Ext padding{};
    size_t stride{1};

    AKITA_HD bool varying() const {
        return base || extension || integers || keys || live != SIZE_MAX;
    }

    AKITA_HD Ext at(size_t index) const {
        if (index >= live) return padding;
        index *= stride;
        if (extension) return extension[index];
        if (base) return {base[index], 0};
        if (integers) {
            const int64_t value = integers[index];
            return {value < 0 ? akita_cuda::modulus - uint64_t(-value) : uint64_t(value), 0};
        }
        if (keys) {
            const uint8_t value = keys[index];
            return value < 16 ? (lanes ? lanes[value] : Ext{value, 0}) : padding;
        }
        return constant;
    }
};

struct Term {
    Ext coefficient;
    unsigned left, right;
};

// All pointed-to data is device-resident. Round scalars change while
// replaying the proof, and the geometry stays fixed within one graph node.
struct RoundInput {
    const Column* columns;
    const Term* terms;
    const Ext* low_eq;
    const Ext* high_eq;
    const Ext* eq_zero;
    const Ext* eq_one;
    const Ext* claim;
    size_t low_count;
    size_t high_count;
    size_t units; // adjacent pairs sharing both equality weights
    unsigned term_count;
};

struct RoundOutput {
    RoundSamples* samples;
    akita_cuda::Duplex* transcript{};
    uint8_t* proof{}; // 32 bytes for degree two or 48 for degree three
    Ext* challenge{};
    Ext* next_claim{};
    unsigned* success{}; // preinitialized to one and cleared on codec failure
    bool cubic{};
};

size_t round_scratch(const RoundInput& input);
cudaError_t record_round(const RoundInput& input, RoundSums* scratch,
                         RoundOutput output, cudaStream_t stream);
cudaError_t record_fold(Column column, const Ext* challenge, size_t pairs,
                        Ext* output, cudaStream_t stream);

} // namespace qwen_cuda
